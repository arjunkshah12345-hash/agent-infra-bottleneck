"""Illusion-guest front-end: light path via interpreter; heavy via backend.

LocalContainerBackend is TEST-ONLY — not a production isolation boundary.
Uses bwrap when available, otherwise a subprocess in a throwaway directory copy.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .cas import WorkspaceCAS
from .classify import Eligibility, classify, classify_editor_op
from .interp import LightPathReject, RunResult, interpret, run_editor, run_pipeline
from .classify import EditorOp


@dataclass
class ExecResult:
    stdout: bytes
    stderr: bytes
    exit_code: int
    via: str  # "light" | "vm"
    elapsed_ms: float
    materialize_ms: float = 0.0


@dataclass
class Counters:
    light_hits: int = 0
    vm_activations: int = 0
    materialize_ms_total: float = 0.0
    light_ms_total: float = 0.0
    vm_ms_total: float = 0.0


class SandboxBackend(ABC):
    """Pluggable heavy-path backend."""

    @abstractmethod
    def run(
        self,
        cas: WorkspaceCAS,
        command: str,
        *,
        cwd: str,
        env: Dict[str, str],
        timeout_s: float = 60.0,
    ) -> Tuple[RunResult, float]:
        """Materialize, run, ingest. Returns (result, materialize_ms)."""


def _have_bwrap() -> bool:
    return shutil.which("bwrap") is not None


class LocalContainerBackend(SandboxBackend):
    """TEST-ONLY backend: throwaway dir + optional bwrap.

    NOT a production isolation boundary. Symlink escapes and host mounts
    are not fully mediated. Marked clearly for prototype use.
    """

    def __init__(self, *, use_bwrap: Optional[bool] = None, keep_failed: bool = False):
        self.use_bwrap = _have_bwrap() if use_bwrap is None else use_bwrap
        self.keep_failed = keep_failed
        self.test_only = True  # explicit marker

    def run(
        self,
        cas: WorkspaceCAS,
        command: str,
        *,
        cwd: str,
        env: Dict[str, str],
        timeout_s: float = 60.0,
    ) -> Tuple[RunResult, float]:
        before = dict(cas.resolved())
        t0 = time.perf_counter()
        tmp = tempfile.mkdtemp(prefix="lightpath-vm-")
        ws = Path(tmp) / "workspace"
        try:
            cas.materialize(ws)
            mat_ms = (time.perf_counter() - t0) * 1000.0
            work_cwd = ws / cwd if cwd else ws
            if not work_cwd.is_dir():
                work_cwd = ws
            run_env = os.environ.copy()
            run_env.update(env)
            run_env["PWD"] = str(work_cwd)
            if self.use_bwrap:
                # Bind workspace only; still NOT production-grade.
                argv = [
                    "bwrap",
                    "--die-with-parent",
                    "--ro-bind", "/usr", "/usr",
                    "--ro-bind", "/bin", "/bin",
                    "--ro-bind", "/lib", "/lib",
                    "--ro-bind-try", "/lib64", "/lib64",
                    "--ro-bind-try", "/etc", "/etc",
                    "--tmpfs", "/tmp",
                    "--bind", str(ws), "/workspace",
                    "--chdir", f"/workspace/{cwd}" if cwd else "/workspace",
                    "--",
                    "/bin/bash",
                    "-c",
                    command,
                ]
                # Fall back if bwrap fails to start (missing binds on macOS)
                try:
                    proc = subprocess.run(
                        argv,
                        capture_output=True,
                        env=run_env,
                        timeout=timeout_s,
                    )
                except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
                    proc = subprocess.run(
                        ["/bin/bash", "-c", command],
                        capture_output=True,
                        cwd=str(work_cwd),
                        env=run_env,
                        timeout=timeout_s,
                    )
            else:
                proc = subprocess.run(
                    ["/bin/bash", "-c", command],
                    capture_output=True,
                    cwd=str(work_cwd),
                    env=run_env,
                    timeout=timeout_s,
                )
            result = RunResult(proc.stdout, proc.stderr, int(proc.returncode))
            # Ingest file changes back into overlay
            cas.ingest_host_diff(ws, before)
            return result, mat_ms
        finally:
            if not self.keep_failed:
                shutil.rmtree(tmp, ignore_errors=True)


class Session:
    """Persistent cwd/env illusion guest over a WorkspaceCAS tip."""

    def __init__(
        self,
        cas: WorkspaceCAS,
        *,
        backend: Optional[SandboxBackend] = None,
        cwd: str = "",
        env: Optional[Dict[str, str]] = None,
    ):
        self.cas = cas
        self.backend = backend or LocalContainerBackend()
        self.cwd = cwd
        self.env = dict(env or {})
        self.counters = Counters()

    def exec(self, command: str, *, timeout_s: float = 60.0) -> ExecResult:
        elig = classify(command)
        t0 = time.perf_counter()
        if elig.eligible and elig.pipeline is not None:
            try:
                result, new_cwd = run_pipeline(self.cas, elig.pipeline, cwd=self.cwd)
                self.cwd = new_cwd
                elapsed = (time.perf_counter() - t0) * 1000.0
                self.counters.light_hits += 1
                self.counters.light_ms_total += elapsed
                return ExecResult(
                    result.stdout, result.stderr, result.exit_code, "light", elapsed
                )
            except LightPathReject:
                # Runtime fail-closed (huge file, unproven editor dir view, …)
                # → promote to heavy path; never return a possibly-wrong answer.
                pass
        # Heavy path
        self.counters.vm_activations += 1
        result, mat_ms = self.backend.run(
            self.cas, command, cwd=self.cwd, env=self.env, timeout_s=timeout_s
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        self.counters.materialize_ms_total += mat_ms
        self.counters.vm_ms_total += elapsed
        # Best-effort cwd sync for `cd` in heavy commands is NOT done
        # (guest cwd is ephemeral). Agent should use light `cd && ...` or
        # absolute paths.
        return ExecResult(
            result.stdout,
            result.stderr,
            result.exit_code,
            "vm",
            elapsed,
            materialize_ms=mat_ms,
        )

    def editor(
        self,
        action: str,
        path: str,
        **kwargs,
    ) -> ExecResult:
        elig = classify_editor_op(action, path, **kwargs)
        t0 = time.perf_counter()
        if not elig.eligible or elig.pipeline is None:
            # Should not happen for structured ops; treat as error
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ExecResult(
                b"",
                f"ineligible editor op: {elig.reason}\n".encode(),
                1,
                "light",
                elapsed,
            )
        op = elig.pipeline.commands[0]
        assert isinstance(op, EditorOp)
        try:
            result = run_editor(self.cas, op)
        except LightPathReject as e:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ExecResult(
                b"",
                f"ineligible editor op: {e.reason}\n".encode(),
                1,
                "vm",
                elapsed,
            )
        elapsed = (time.perf_counter() - t0) * 1000.0
        self.counters.light_hits += 1
        self.counters.light_ms_total += elapsed
        return ExecResult(
            result.stdout, result.stderr, result.exit_code, "light", elapsed
        )

    def snapshot(self) -> str:
        return self.cas.snapshot()
