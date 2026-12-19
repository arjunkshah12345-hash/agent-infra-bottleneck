"""Content-addressed workspace: base image index + copy-on-write overlay.

Diff export follows the same idea as agentvm-research p6 checkpoints:
a gzipped tar of changed/new paths, plus a gzipped JSON trailer of dir
mtimes, with a parallel deleted-path list for apply-on-fresh-VM.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import tarfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, Iterator, List, Optional, Tuple, Union

from .surface import DEFAULT_SURFACE, SurfaceContract

BlobHash = str
SnapshotId = str


@dataclass(frozen=True)
class FileMeta:
    """Metadata for one path in the workspace index (CoFS-canonical)."""

    blob_hash: Optional[BlobHash]  # None for directories / whiteouts
    mode: int
    size: int
    mtime_ns: int
    symlink_target: Optional[str] = None
    is_dir: bool = False
    deleted: bool = False  # overlay whiteout
    uid: int = 1000
    gid: int = 1000
    nlink: int = 1
    # st_blocks (512-byte units); 0 = derive from size for ls total
    blocks: int = 0

    def fingerprint(self) -> Tuple:
        return (
            self.blob_hash,
            self.mode,
            self.size,
            self.mtime_ns,
            self.symlink_target,
            self.is_dir,
            self.deleted,
            self.uid,
            self.gid,
            self.nlink,
            self.blocks,
        )


@dataclass
class BlobStore:
    """sha256 → bytes store (in-memory; optionally spill to disk)."""

    _blobs: Dict[BlobHash, bytes] = field(default_factory=dict)
    root: Optional[Path] = None

    def put(self, data: bytes) -> BlobHash:
        h = hashlib.sha256(data).hexdigest()
        if h not in self._blobs:
            self._blobs[h] = data
            if self.root is not None:
                p = self.root / h[:2] / h
                p.parent.mkdir(parents=True, exist_ok=True)
                if not p.exists():
                    p.write_bytes(data)
        return h

    def get(self, h: BlobHash) -> bytes:
        if h in self._blobs:
            return self._blobs[h]
        if self.root is not None:
            p = self.root / h[:2] / h
            if p.exists():
                data = p.read_bytes()
                self._blobs[h] = data
                return data
        raise KeyError(f"blob not found: {h}")

    def has(self, h: BlobHash) -> bool:
        if h in self._blobs:
            return True
        if self.root is not None:
            return (self.root / h[:2] / h).exists()
        return False


def _norm_path(path: str) -> str:
    """Normalize to workspace-relative POSIX path without leading slash."""
    p = PurePosixPath(path)
    parts: List[str] = []
    for part in p.parts:
        if part in ("", "/"):
            continue
        if part == ".":
            continue
        if part == "..":
            if not parts:
                raise ValueError(f"path escapes workspace: {path!r}")
            parts.pop()
            continue
        parts.append(part)
    return "/".join(parts)


@dataclass
class WorkspaceCAS:
    """Base image index + CoW overlay of edits/deletes + CoFS dir order."""

    blobs: BlobStore = field(default_factory=BlobStore)
    base: Dict[str, FileMeta] = field(default_factory=dict)
    overlay: Dict[str, FileMeta] = field(default_factory=dict)
    snapshots: Dict[SnapshotId, Dict[str, FileMeta]] = field(default_factory=dict)
    root_name: str = "workspace"
    # CoFS: canonical readdir order per directory path ("" = workspace root).
    # Overlay of order maps: overlay_dir_order wins when key present.
    base_dir_order: Dict[str, List[str]] = field(default_factory=dict)
    overlay_dir_order: Dict[str, List[str]] = field(default_factory=dict)
    # When True (default), ingest assigns C-locale sorted order as canonical
    # so materialize_cofs can recreate it via creation-order filesystems.
    # When False, capture host readdir order as-is (only useful if guest FS
    # will preserve that same physical order).
    canonicalize_order_on_ingest: bool = True
    default_uid: int = 1000
    default_gid: int = 1000
    surface: SurfaceContract = field(default_factory=lambda: DEFAULT_SURFACE)
    # Tip-root and parent lstat captured at calibrate (for ls -la `.` / `..`).
    root_meta: Optional[FileMeta] = None
    parent_meta: Optional[FileMeta] = None

    # --- indexing ---------------------------------------------------------

    def ingest_tree(self, host_root: Union[str, Path], *, as_base: bool = True) -> int:
        """Index a host directory into base (or overlay). Returns entry count."""
        host_root = Path(host_root).resolve()
        count = 0
        target = self.base if as_base else self.overlay
        order_target = self.base_dir_order if as_base else self.overlay_dir_order
        for dirpath, dirnames, filenames in os.walk(host_root, followlinks=False):
            rel_dir = os.path.relpath(dirpath, host_root)
            if rel_dir == ".":
                rel_dir = ""
            npath_dir = _norm_path(rel_dir.replace(os.sep, "/")) if rel_dir else ""
            # record directories (except root)
            if rel_dir:
                npath = npath_dir
                st = os.lstat(dirpath)
                if not os.path.islink(dirpath):
                    target[npath] = FileMeta(
                        blob_hash=None,
                        mode=st.st_mode & 0o7777,
                        size=int(st.st_size),
                        mtime_ns=st.st_mtime_ns,
                        is_dir=True,
                        uid=self.default_uid,
                        gid=self.default_gid,
                        nlink=int(st.st_nlink),
                    )
                    count += 1
            # Capture / assign canonical child order for this directory.
            # os.walk's dirnames+filenames is not the raw readdir order; use
            # os.listdir for host order, then optionally C-sort.
            try:
                host_children = [
                    n for n in os.listdir(dirpath) if n not in (".", "..")
                ]
            except OSError:
                host_children = list(dirnames) + list(filenames)
            if self.canonicalize_order_on_ingest:
                # C locale byte-wise sort (matches LC_ALL=C sorted(ls) names;
                # for find/grep -r we still *store* this as the CAS readdir order
                # that materialization will recreate via creation order).
                ordered = sorted(host_children)
            else:
                ordered = host_children
            order_target[npath_dir] = ordered

            for name in filenames:
                full = Path(dirpath) / name
                rel = full.relative_to(host_root).as_posix()
                npath = _norm_path(rel)
                target[npath] = self._meta_from_host(full)
                count += 1
            # symlink directories appear in dirnames but are not walked into
            for name in list(dirnames):
                full = Path(dirpath) / name
                if full.is_symlink():
                    rel = full.relative_to(host_root).as_posix()
                    npath = _norm_path(rel)
                    target[npath] = self._meta_from_host(full)
                    count += 1
                    dirnames.remove(name)
            # Keep walk order stable / predictable
            dirnames.sort()
        self.recompute_nlinks()
        return count

    def _meta_from_host(self, full: Path) -> FileMeta:
        st = os.lstat(full)
        mode = st.st_mode & 0o7777
        if os.path.islink(full):
            target = os.readlink(full)
            data = target.encode("utf-8", errors="surrogateescape")
            h = self.blobs.put(data)
            return FileMeta(
                blob_hash=h,
                mode=mode,
                size=len(data),
                mtime_ns=st.st_mtime_ns,
                symlink_target=target,
                uid=self.default_uid,
                gid=self.default_gid,
                nlink=1,
            )
        if full.is_dir():
            return FileMeta(
                blob_hash=None,
                mode=mode,
                size=int(st.st_size),
                mtime_ns=st.st_mtime_ns,
                is_dir=True,
                uid=self.default_uid,
                gid=self.default_gid,
                nlink=int(st.st_nlink),
            )
        data = full.read_bytes()
        h = self.blobs.put(data)
        return FileMeta(
            blob_hash=h,
            mode=mode,
            size=len(data),
            mtime_ns=st.st_mtime_ns,
            uid=self.default_uid,
            gid=self.default_gid,
            nlink=1,
        )

    # --- resolved view ----------------------------------------------------

    def resolved(self) -> Dict[str, FileMeta]:
        """Merge base + overlay (overlay wins; whiteouts remove)."""
        out = dict(self.base)
        for path, meta in self.overlay.items():
            if meta.deleted:
                out.pop(path, None)
            else:
                out[path] = meta
        return out

    def get_meta(self, path: str) -> Optional[FileMeta]:
        npath = _norm_path(path) if path not in ("", ".") else ""
        if npath == "":
            # synthetic root
            return FileMeta(
                blob_hash=None, mode=0o755, size=0, mtime_ns=0, is_dir=True
            )
        if npath in self.overlay:
            m = self.overlay[npath]
            return None if m.deleted else m
        return self.base.get(npath)

    def read_bytes(self, path: str, *, _max_symlink_depth: int = 40) -> bytes:
        """Read file bytes, following symlinks iteratively (no recursion).

        Symlink cycles and deep chains raise OSError with a GNU-like
        ``Too many levels of symbolic links`` message — never RecursionError.
        Absolute symlink targets outside the tip raise PermissionError.
        """
        cur = path
        visited: set = set()
        for _ in range(_max_symlink_depth):
            meta = self.get_meta(cur)
            if meta is None:
                raise FileNotFoundError(cur)
            if meta.is_dir:
                raise IsADirectoryError(cur)
            if meta.symlink_target is None:
                if meta.blob_hash is None:
                    raise FileNotFoundError(cur)
                return self.blobs.get(meta.blob_hash)
            # symlink — resolve one hop
            ncur = _norm_path(cur) if cur not in ("", ".") else ""
            if ncur in visited:
                raise OSError(f"Too many levels of symbolic links: {path}")
            visited.add(ncur)
            target = meta.symlink_target
            if target.startswith("/"):
                # Only /workspace/... is in-tip; anything else is escape.
                if target == "/workspace" or target.startswith("/workspace/"):
                    cur = _norm_path(target[len("/workspace") :].lstrip("/"))
                    continue
                raise PermissionError(f"symlink escape: {path} -> {target}")
            parent = str(PurePosixPath(ncur).parent)
            joined = (
                target
                if parent in ("", ".")
                else str(PurePosixPath(parent) / target)
            )
            try:
                cur = _norm_path(joined)
            except ValueError as e:
                raise PermissionError(f"symlink escape: {path} -> {target}") from e
        raise OSError(f"Too many levels of symbolic links: {path}")

    def dir_order_resolved(self) -> Dict[str, List[str]]:
        """Merge base + overlay directory order maps."""
        out = {k: list(v) for k, v in self.base_dir_order.items()}
        for k, v in self.overlay_dir_order.items():
            out[k] = list(v)
        return out

    def get_dir_order(self, path: str = "") -> List[str]:
        npath = _norm_path(path) if path not in ("", ".") else ""
        orders = self.dir_order_resolved()
        if npath in orders:
            # Filter to names that still exist in the resolved view
            existing = set(self._child_names_from_index(npath))
            return [n for n in orders[npath] if n in existing]
        # Fallback: C-locale sorted discovery from index
        return sorted(self._child_names_from_index(npath))

    def _child_names_from_index(self, npath: str) -> List[str]:
        prefix = npath + "/" if npath else ""
        names: set[str] = set()
        for p in self.resolved():
            if prefix:
                if not p.startswith(prefix):
                    continue
                rest = p[len(prefix) :]
            else:
                rest = p
            if not rest:
                continue
            names.add(rest.split("/", 1)[0])
        return list(names)

    def listdir(self, path: str = "") -> List[str]:
        """Return child basenames in CoFS canonical readdir order."""
        npath = _norm_path(path) if path not in ("", ".") else ""
        meta = self.get_meta(npath) if npath else FileMeta(
            None, 0o755, 0, 0, is_dir=True
        )
        if meta is None:
            raise FileNotFoundError(path or ".")
        if not meta.is_dir and meta.symlink_target is None:
            raise NotADirectoryError(path or ".")
        return self.get_dir_order(npath)

    def listdir_sorted(self, path: str = "") -> List[str]:
        """C-locale sorted names (GNU ls default collation under LC_ALL=C)."""
        return sorted(self.listdir(path))

    def recompute_nlinks(self) -> None:
        """Set nlink from structure: files/symlinks=1; dirs=2+#subdir children."""
        view = self.resolved()
        # Count immediate subdirectories per parent
        subdirs: Dict[str, int] = {}
        for p, m in view.items():
            if not m.is_dir:
                continue
            parent = str(PurePosixPath(p).parent)
            if parent == ".":
                parent = ""
            subdirs[parent] = subdirs.get(parent, 0) + 1

        def with_nlink(path: str, meta: FileMeta) -> FileMeta:
            if meta.deleted:
                return meta
            if meta.is_dir:
                n = 2 + subdirs.get(path, 0)
            else:
                n = 1
            if meta.nlink == n:
                return meta
            return FileMeta(
                blob_hash=meta.blob_hash,
                mode=meta.mode,
                size=meta.size,
                mtime_ns=meta.mtime_ns,
                symlink_target=meta.symlink_target,
                is_dir=meta.is_dir,
                deleted=meta.deleted,
                uid=meta.uid,
                gid=meta.gid,
                nlink=n,
            )

        for path in list(self.base.keys()):
            m = self.base[path]
            if path in self.overlay:
                continue
            nm = with_nlink(path, m)
            if nm is not m:
                self.base[path] = nm
        for path, m in list(self.overlay.items()):
            if m.deleted:
                continue
            self.overlay[path] = with_nlink(path, m)

    def _dir_order_add(self, parent: str, name: str) -> None:
        """Append name to parent's overlay dir order if not already present."""
        if parent in self.overlay_dir_order:
            cur = list(self.overlay_dir_order[parent])
        elif parent in self.base_dir_order:
            cur = list(self.base_dir_order[parent])
        else:
            # Existing siblings excluding the new name (which may already be indexed)
            cur = sorted(
                n for n in self._child_names_from_index(parent) if n != name
            )
        if name not in cur:
            cur.append(name)
        self.overlay_dir_order[parent] = cur

    def _dir_order_remove(self, parent: str, name: str) -> None:
        if parent in self.overlay_dir_order:
            cur = list(self.overlay_dir_order[parent])
        elif parent in self.base_dir_order:
            cur = list(self.base_dir_order[parent])
        else:
            cur = list(self.get_dir_order(parent))
        self.overlay_dir_order[parent] = [n for n in cur if n != name]

    def exists(self, path: str) -> bool:
        try:
            return self.get_meta(path) is not None
        except ValueError:
            return False

    def is_dir(self, path: str) -> bool:
        m = self.get_meta(path)
        return bool(m and m.is_dir)

    def is_file(self, path: str) -> bool:
        m = self.get_meta(path)
        return bool(m and not m.is_dir and m.symlink_target is None)

    def is_symlink(self, path: str) -> bool:
        m = self.get_meta(path)
        return bool(m and m.symlink_target is not None)

    # --- mutations (overlay) ----------------------------------------------

    def write_file(
        self,
        path: str,
        data: bytes,
        *,
        mode: int = 0o644,
        mtime_ns: Optional[int] = None,
        uid: Optional[int] = None,
        gid: Optional[int] = None,
    ) -> None:
        npath = _norm_path(path)
        parent = str(PurePosixPath(npath).parent)
        if parent == ".":
            parent = ""
        existed = self.get_meta(npath) is not None
        self._ensure_parent_dirs(npath)
        h = self.blobs.put(data)
        self.overlay[npath] = FileMeta(
            blob_hash=h,
            mode=mode,
            size=len(data),
            mtime_ns=mtime_ns if mtime_ns is not None else time.time_ns(),
            uid=uid if uid is not None else self.default_uid,
            gid=gid if gid is not None else self.default_gid,
            nlink=1,
        )
        if not existed:
            self._dir_order_add(parent, PurePosixPath(npath).name)
        if parent not in self.overlay_dir_order and parent not in self.base_dir_order:
            self.overlay_dir_order[parent] = self.get_dir_order(parent)

    def mkdir(self, path: str, *, mode: int = 0o755, exist_ok: bool = False) -> None:
        npath = _norm_path(path)
        existing = self.get_meta(npath)
        if existing is not None:
            if exist_ok and existing.is_dir:
                return
            raise FileExistsError(path)
        parent = str(PurePosixPath(npath).parent)
        if parent == ".":
            parent = ""
        self._ensure_parent_dirs(npath)
        self.overlay[npath] = FileMeta(
            blob_hash=None,
            mode=mode,
            size=0,
            mtime_ns=time.time_ns(),
            is_dir=True,
            uid=self.default_uid,
            gid=self.default_gid,
            nlink=2,
        )
        self._dir_order_add(parent, PurePosixPath(npath).name)
        if npath not in self.overlay_dir_order:
            self.overlay_dir_order[npath] = []
        self.recompute_nlinks()

    def unlink(self, path: str) -> None:
        npath = _norm_path(path)
        if self.get_meta(npath) is None:
            raise FileNotFoundError(path)
        parent = str(PurePosixPath(npath).parent)
        if parent == ".":
            parent = ""
        name = PurePosixPath(npath).name
        self.overlay[npath] = FileMeta(
            blob_hash=None,
            mode=0,
            size=0,
            mtime_ns=time.time_ns(),
            deleted=True,
        )
        self._dir_order_remove(parent, name)
        # If it was a directory, drop its order map
        if npath in self.overlay_dir_order:
            del self.overlay_dir_order[npath]
        self.recompute_nlinks()

    def rename(self, src: str, dst: str) -> None:
        """Rename/move within the tip; models delete+create order under dst parent."""
        nsrc = _norm_path(src)
        ndst = _norm_path(dst)
        meta = self.get_meta(nsrc)
        if meta is None:
            raise FileNotFoundError(src)
        if self.get_meta(ndst) is not None:
            raise FileExistsError(dst)
        # copy bytes for files
        if meta.is_dir:
            # Move directory entry + all descendants
            view = self.resolved()
            prefix = nsrc + "/"
            to_move = [(nsrc, meta)] + [
                (p, m) for p, m in view.items() if p.startswith(prefix)
            ]
            for p, m in to_move:
                newp = ndst + p[len(nsrc) :] if p != nsrc else ndst
                self.overlay[newp] = m
                self.overlay[p] = FileMeta(
                    None, 0, 0, time.time_ns(), deleted=True
                )
            # dir orders
            src_parent = str(PurePosixPath(nsrc).parent)
            if src_parent == ".":
                src_parent = ""
            dst_parent = str(PurePosixPath(ndst).parent)
            if dst_parent == ".":
                dst_parent = ""
            self._dir_order_remove(src_parent, PurePosixPath(nsrc).name)
            self._dir_order_add(dst_parent, PurePosixPath(ndst).name)
            # remap order keys
            orders = self.dir_order_resolved()
            for key, names in list(orders.items()):
                if key == nsrc or key.startswith(nsrc + "/"):
                    newk = ndst + key[len(nsrc) :] if key != nsrc else ndst
                    self.overlay_dir_order[newk] = list(names)
                    self.overlay_dir_order[key] = []  # cleared; whiteout-ish
        else:
            data = (
                self.blobs.get(meta.blob_hash)
                if meta.blob_hash and meta.symlink_target is None
                else None
            )
            src_parent = str(PurePosixPath(nsrc).parent)
            if src_parent == ".":
                src_parent = ""
            dst_parent = str(PurePosixPath(ndst).parent)
            if dst_parent == ".":
                dst_parent = ""
            self.unlink(nsrc)
            if meta.symlink_target is not None:
                self.symlink(meta.symlink_target, ndst)
            else:
                assert data is not None
                self.write_file(
                    ndst,
                    data,
                    mode=meta.mode,
                    mtime_ns=meta.mtime_ns,
                    uid=meta.uid,
                    gid=meta.gid,
                )
        self.recompute_nlinks()

    def symlink(self, target: str, path: str) -> None:
        npath = _norm_path(path)
        parent = str(PurePosixPath(npath).parent)
        if parent == ".":
            parent = ""
        existed = self.get_meta(npath) is not None
        self._ensure_parent_dirs(npath)
        data = target.encode("utf-8", errors="surrogateescape")
        h = self.blobs.put(data)
        self.overlay[npath] = FileMeta(
            blob_hash=h,
            mode=0o777,
            size=len(data),
            mtime_ns=time.time_ns(),
            symlink_target=target,
            uid=self.default_uid,
            gid=self.default_gid,
            nlink=1,
        )
        if not existed:
            self._dir_order_add(parent, PurePosixPath(npath).name)

    def _ensure_parent_dirs(self, npath: str) -> None:
        parts = npath.split("/")
        for i in range(1, len(parts)):
            parent = "/".join(parts[:i])
            m = self.get_meta(parent)
            if m is None:
                self.overlay[parent] = FileMeta(
                    blob_hash=None,
                    mode=0o755,
                    size=0,
                    mtime_ns=time.time_ns(),
                    is_dir=True,
                    uid=self.default_uid,
                    gid=self.default_gid,
                    nlink=2,
                )
                gp = "/".join(parts[: i - 1]) if i > 1 else ""
                self._dir_order_add(gp, parts[i - 1])
                if parent not in self.overlay_dir_order:
                    self.overlay_dir_order[parent] = []
            elif not m.is_dir:
                raise NotADirectoryError(parent)

    # --- snapshots --------------------------------------------------------

    def snapshot(self, label: Optional[str] = None) -> SnapshotId:
        sid = label or uuid.uuid4().hex
        # freeze merged view + keep overlay separately for delta export
        self.snapshots[sid] = {
            "__overlay__": None,  # type: ignore[dict-item]
        }
        # store deep copy of overlay keyed under sid+overlay in parallel dict
        self.snapshots[sid] = dict(self.overlay)
        return sid

    def overlay_since(self, snap: Optional[SnapshotId] = None) -> Dict[str, FileMeta]:
        """Return overlay entries changed since snapshot (or full overlay)."""
        if snap is None:
            return dict(self.overlay)
        base_overlay = self.snapshots.get(snap, {})
        out: Dict[str, FileMeta] = {}
        for k, v in self.overlay.items():
            if base_overlay.get(k) != v:
                out[k] = v
        for k in base_overlay:
            if k not in self.overlay:
                # was reverted — treat as whiteout relative to that snap
                out[k] = FileMeta(
                    None, 0, 0, time.time_ns(), deleted=True
                )
        return out

    # --- materialize / export ---------------------------------------------

    def materialize(self, dest: Union[str, Path], *, paths: Optional[Iterable[str]] = None) -> None:
        """Write resolved workspace (or subset) to a host directory.

        Prefer ``materialize_cofs`` when readdir order must match the CAS.
        """
        self.materialize_cofs(dest, paths=paths, calibrate=False)

    def materialize_cofs(
        self,
        dest: Union[str, Path],
        *,
        paths: Optional[Iterable[str]] = None,
        calibrate: bool = True,
        set_mtime: bool = True,
    ) -> Dict[str, float]:
        """Materialize so creation order equals CAS ``dir_order``.

        On tmpfs / ext4-without-dir_index, readdir follows creation order.
        Creates each directory's children in canonical order. Optionally
        calibrates directory size/nlink from the host lstat back into the CAS
        tip (see notes/ic3_cofs_design.md).

        Returns timing stats: ``{"seconds": float, "entries": int}``.
        """
        t0 = time.perf_counter()
        dest = Path(dest)
        if dest.exists():
            # Incremental: wipe and rebuild for order fidelity (safe default).
            # Callers that need true incremental should re-materialize one dir.
            import shutil

            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)

        view = self.resolved()
        if paths is not None:
            wanted = {_norm_path(p) for p in paths}
            allowed = {
                p
                for p in view
                if p in wanted or any(p.startswith(w + "/") for w in wanted)
            }
        else:
            allowed = set(view.keys())

        entries = 0

        def materialize_dir(dir_path: str) -> None:
            nonlocal entries
            host_dir = dest if not dir_path else dest / dir_path
            host_dir.mkdir(parents=True, exist_ok=True)
            meta = view.get(dir_path) if dir_path else None
            if meta is not None and meta.is_dir:
                try:
                    os.chmod(host_dir, meta.mode)
                except OSError:
                    pass
                if set_mtime:
                    try:
                        os.utime(host_dir, ns=(meta.mtime_ns, meta.mtime_ns))
                    except OSError:
                        pass
            for name in self.get_dir_order(dir_path):
                child = f"{dir_path}/{name}" if dir_path else name
                if child not in allowed and dir_path not in (None, ""):
                    # still allow if any descendant wanted — for full tree allowed=all
                    if child not in allowed:
                        # check prefix membership
                        if not any(a == child or a.startswith(child + "/") for a in allowed):
                            continue
                cm = view.get(child)
                if cm is None:
                    continue
                entries += 1
                if cm.is_dir:
                    materialize_dir(child)
                else:
                    full = dest / child
                    full.parent.mkdir(parents=True, exist_ok=True)
                    if cm.symlink_target is not None:
                        if full.exists() or full.is_symlink():
                            full.unlink()
                        os.symlink(cm.symlink_target, full)
                    else:
                        assert cm.blob_hash is not None
                        full.write_bytes(self.blobs.get(cm.blob_hash))
                        try:
                            os.chmod(full, cm.mode)
                        except OSError:
                            pass
                        if set_mtime:
                            try:
                                os.utime(full, ns=(cm.mtime_ns, cm.mtime_ns))
                            except OSError:
                                pass

        materialize_dir("")
        # Ensure empty dirs that have no children still exist (already via mkdir)
        for path, meta in view.items():
            if path not in allowed:
                continue
            if meta.is_dir:
                (dest / path).mkdir(parents=True, exist_ok=True)

        if calibrate:
            self.calibrate_from_host(dest)

        return {"seconds": time.perf_counter() - t0, "entries": entries}

    def calibrate_from_host(self, host_root: Union[str, Path]) -> int:
        """Fold host lstat size/nlink/mtime for dirs (and nlink) into overlay.

        Used after materialize so CAS tip ≡ observable FS for directory
        fields that cannot be set via utime/chmod alone.
        """
        host_root = Path(host_root).resolve()
        n = 0
        try:
            st = os.lstat(host_root)
            self.root_meta = FileMeta(
                blob_hash=None,
                mode=st.st_mode & 0o7777,
                size=int(st.st_size),
                mtime_ns=st.st_mtime_ns,
                is_dir=True,
                uid=int(st.st_uid),
                gid=int(st.st_gid),
                nlink=int(st.st_nlink),
                blocks=int(getattr(st, "st_blocks", 0)),
            )
            pst = os.lstat(host_root.parent)
            self.parent_meta = FileMeta(
                blob_hash=None,
                mode=pst.st_mode & 0o7777,
                size=int(pst.st_size),
                mtime_ns=pst.st_mtime_ns,
                is_dir=True,
                uid=int(pst.st_uid),
                gid=int(pst.st_gid),
                nlink=int(pst.st_nlink),
                blocks=int(getattr(pst, "st_blocks", 0)),
            )
        except OSError:
            pass
        view = self.resolved()
        for path, meta in list(view.items()):
            full = host_root / path if path else host_root
            try:
                st = os.lstat(full)
            except OSError:
                continue
            new_size = int(st.st_size) if meta.is_dir else meta.size
            new_nlink = int(st.st_nlink)
            new_mtime = st.st_mtime_ns if meta.is_dir else meta.mtime_ns
            if (
                new_size == meta.size
                and new_nlink == meta.nlink
                and new_mtime == meta.mtime_ns
            ):
                continue
            self.overlay[path] = FileMeta(
                blob_hash=meta.blob_hash,
                mode=meta.mode,
                size=new_size if meta.is_dir else meta.size,
                mtime_ns=new_mtime if meta.is_dir else meta.mtime_ns,
                symlink_target=meta.symlink_target,
                is_dir=meta.is_dir,
                deleted=False,
                uid=int(st.st_uid),
                gid=int(st.st_gid),
                nlink=new_nlink,
                blocks=int(getattr(st, "st_blocks", 0)),
            )
            n += 1
        # Always refresh blocks/uid even when size matched
        for path, meta in list(self.resolved().items()):
            full = host_root / path if path else host_root
            try:
                st = os.lstat(full)
            except OSError:
                continue
            blocks = int(getattr(st, "st_blocks", 0))
            if (
                meta.blocks == blocks
                and meta.uid == int(st.st_uid)
                and meta.gid == int(st.st_gid)
            ):
                continue
            if path in self.overlay and not self.overlay[path].deleted:
                m = self.overlay[path]
            else:
                m = meta
            self.overlay[path] = FileMeta(
                blob_hash=m.blob_hash,
                mode=int(st.st_mode) & 0o7777,
                size=int(st.st_size) if m.symlink_target is not None or m.is_dir else m.size,
                mtime_ns=st.st_mtime_ns,
                symlink_target=m.symlink_target,
                is_dir=m.is_dir,
                deleted=False,
                uid=int(st.st_uid),
                gid=int(st.st_gid),
                nlink=int(st.st_nlink),
                blocks=blocks,
            )
            n += 1
        # Also capture actual readdir order after materialize (should match).
        for dirpath, dirnames, filenames in os.walk(host_root, followlinks=False):
            rel = os.path.relpath(dirpath, host_root)
            npath = "" if rel == "." else _norm_path(rel.replace(os.sep, "/"))
            try:
                names = [x for x in os.listdir(dirpath) if x not in (".", "..")]
            except OSError:
                continue
            # Store as overlay order so emulator matches guest exactly.
            self.overlay_dir_order[npath] = names
            dirnames.sort()
        return n

    def verify_surface(self, host_root: Union[str, Path]) -> List[str]:
        """Return list of mismatch descriptions vs host tree (empty if OK)."""
        host_root = Path(host_root).resolve()
        problems: List[str] = []
        view = self.resolved()
        for path, meta in view.items():
            full = host_root / path if path else host_root
            try:
                st = os.lstat(full)
            except OSError as e:
                problems.append(f"missing {path}: {e}")
                continue
            if meta.is_dir:
                if not stat_is_dir(st):
                    problems.append(f"not dir: {path}")
                    continue
                try:
                    names = [x for x in os.listdir(full) if x not in (".", "..")]
                except OSError as e:
                    problems.append(f"readdir {path}: {e}")
                    continue
                expect = self.get_dir_order(path)
                if names != expect:
                    problems.append(
                        f"order {path}: host={names[:20]!r} cas={expect[:20]!r}"
                    )
            else:
                if meta.size != st.st_size and meta.symlink_target is None:
                    problems.append(
                        f"size {path}: host={st.st_size} cas={meta.size}"
                    )
        return problems

    def walk_files_cofs(self) -> Iterator[Tuple[str, FileMeta]]:
        """Yield files in GNU grep -r order: DFS, readdir order per directory.

        For each directory, entries are visited in CAS ``dir_order``; directories
        are recursed immediately before the next sibling (same as GNU).
        """

        def walk(d: str) -> Iterator[Tuple[str, FileMeta]]:
            try:
                kids = self.get_dir_order(d)
            except (FileNotFoundError, NotADirectoryError):
                return
            for name in kids:  # forward order — do NOT reverse
                child = f"{d}/{name}" if d else name
                meta = self.get_meta(child)
                if meta is None:
                    continue
                if meta.is_dir:
                    yield from walk(child)
                elif meta.symlink_target is None:
                    yield child, meta

        yield from walk("")

    def export_overlay_tar_gz(
        self,
        *,
        since: Optional[SnapshotId] = None,
        arc_prefix: str = "",
    ) -> Tuple[bytes, List[str]]:
        """Export overlay as tar.gz + deleted list (p6-style).

        Returns (blob, deleted_paths) where blob is gzipped tar of new/changed
        files concatenated with a gzipped JSON trailer of directory mtimes.
        """
        overlay = self.overlay_since(since)
        buf = io.BytesIO()
        n = 0
        dirmt: Dict[str, int] = {}
        deleted: List[str] = []
        with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
            for path, meta in sorted(overlay.items()):
                arc = f"{arc_prefix}{path}" if not arc_prefix else f"{arc_prefix.rstrip('/')}/{path}"
                if meta.deleted:
                    deleted.append("/" + path if not path.startswith("/") else path)
                    continue
                if meta.is_dir:
                    dirmt["/" + path if not path.startswith("/") else path] = meta.mtime_ns
                    info = tarfile.TarInfo(name=arc)
                    info.type = tarfile.DIRTYPE
                    info.mode = meta.mode
                    info.mtime = meta.mtime_ns // 10**9
                    tf.addfile(info)
                    n += 1
                    continue
                if meta.symlink_target is not None:
                    info = tarfile.TarInfo(name=arc)
                    info.type = tarfile.SYMTYPE
                    info.linkname = meta.symlink_target
                    info.mode = meta.mode
                    info.mtime = meta.mtime_ns // 10**9
                    tf.addfile(info)
                    n += 1
                    continue
                data = self.blobs.get(meta.blob_hash) if meta.blob_hash else b""
                info = tarfile.TarInfo(name=arc)
                info.size = len(data)
                info.mode = meta.mode
                info.mtime = meta.mtime_ns // 10**9
                tf.addfile(info, io.BytesIO(data))
                n += 1
        trailer = gzip.compress(json.dumps(dirmt).encode())
        return buf.getvalue() + trailer, deleted

    def ingest_host_diff(self, host_root: Union[str, Path], before: Dict[str, FileMeta]) -> int:
        """After a backend run, fold host tree changes into the overlay.

        `before` should be the resolved() view that was materialized.
        Returns number of overlay mutations applied.
        """
        host_root = Path(host_root).resolve()
        after: Dict[str, FileMeta] = {}
        # rebuild index of host tree into temp map using blob store
        tmp = WorkspaceCAS(blobs=self.blobs)
        tmp.ingest_tree(host_root, as_base=True)
        after = tmp.base
        mutations = 0
        # deletions
        for path in before:
            if path not in after:
                self.overlay[path] = FileMeta(
                    None, 0, 0, time.time_ns(), deleted=True
                )
                mutations += 1
        # adds / changes
        for path, meta in after.items():
            prev = before.get(path)
            if prev is None or prev.fingerprint() != meta.fingerprint():
                self.overlay[path] = meta
                mutations += 1
        return mutations

    def walk_files(self) -> Iterator[Tuple[str, FileMeta]]:
        """Yield files in CoFS walk order (preferred) for recursive tools."""
        yield from self.walk_files_cofs()


def stat_is_dir(st: os.stat_result) -> bool:
    import stat as statmod

    return statmod.S_ISDIR(st.st_mode)
