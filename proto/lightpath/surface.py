"""CAS-defined observable filesystem surface (CoFS) contract.

The guest environment and materialization target must make readdir order and
lstat metadata equal to what the CAS records. See notes/ic3_cofs_design.md.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional


# Fixed epoch used when ingest wants a stable default mtime (tests / synth).
COFS_EPOCH_NS = 1_700_000_000_000_000_000  # 2023-11-14 22:13:20 UTC


@dataclass(frozen=True)
class SurfaceContract:
    """Guest-visible invariants for CoFS materialization + ls formatting."""

    lc_all: str = "C"
    lang: str = "C"
    tz: str = "UTC"
    # uid/gid → login/group name as seen by GNU ls -l
    user_names: Mapping[int, str] = field(default_factory=lambda: {1000: "user"})
    group_names: Mapping[int, str] = field(default_factory=lambda: {1000: "user"})
    default_uid: int = 1000
    default_gid: int = 1000
    # How materialization realizes readdir order on a real FS.
    # tmpfs_creation: create children in CAS order on tmpfs/ext4-linear.
    # calibrate_meta: after materialize, fold dir st_size/nlink back into CAS.
    backend: str = "tmpfs_creation"
    calibrate_dir_meta: bool = True

    def env(self) -> Dict[str, str]:
        return {
            "LC_ALL": self.lc_all,
            "LANG": self.lang,
            "TZ": self.tz,
        }

    def user_name(self, uid: int) -> str:
        return self.user_names.get(uid, str(uid))

    def group_name(self, gid: int) -> str:
        return self.group_names.get(gid, str(gid))


DEFAULT_SURFACE = SurfaceContract()


_MODE_TYPE = {
    # file types for ls mode string (leading char)
    "file": "-",
    "dir": "d",
    "lnk": "l",
}


def mode_string(mode: int, *, is_dir: bool = False, is_lnk: bool = False) -> str:
    """GNU ls-style permission string (e.g. '-rw-r--r--')."""
    if is_lnk:
        lead = "l"
    elif is_dir:
        lead = "d"
    else:
        lead = "-"
    perms = mode & 0o777
    chars = []
    for shift in (6, 3, 0):
        tri = (perms >> shift) & 0o7
        chars.append("r" if tri & 4 else "-")
        chars.append("w" if tri & 2 else "-")
        chars.append("x" if tri & 1 else "-")
    # ignore setuid/setgid/sticky letters for the narrow contract
    return lead + "".join(chars)


_C_MONTHS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


def format_ls_time(mtime_ns: int, *, now_ns: Optional[int] = None) -> str:
    """GNU ls time column under TZ=UTC / LC_ALL=C.

    Recent (< 6 months from `now`): 'Mon DD HH:MM'
    Older or future:                'Mon DD  YYYY'
    """
    secs = mtime_ns // 10**9
    tm = time.gmtime(secs)
    mon = _C_MONTHS[tm.tm_mon - 1]
    day = tm.tm_mday
    year = tm.tm_year
    hhmm = f"{tm.tm_hour:02d}:{tm.tm_min:02d}"
    if now_ns is None:
        now_ns = time.time_ns()
    # GNU coreutils: use recent format if within ~6 months past and not future
    six_months = 365 * 24 * 3600 // 2
    age = (now_ns // 10**9) - secs
    if 0 <= age < six_months:
        return f"{mon} {day:2d} {hhmm}"
    return f"{mon} {day:2d}  {year}"


def surface_from_host_identity() -> SurfaceContract:
    """Build a contract whose ls names match the current process uid/gid."""
    import pwd
    import grp

    uid = os.getuid() if hasattr(os, "getuid") else 1000
    gid = os.getgid() if hasattr(os, "getgid") else 1000
    try:
        uname = pwd.getpwuid(uid).pw_name
    except Exception:
        uname = str(uid)
    try:
        gname = grp.getgrgid(gid).gr_name
    except Exception:
        gname = str(gid)
    return SurfaceContract(
        user_names={uid: uname, 1000: uname},
        group_names={gid: gname, 1000: gname},
        default_uid=uid,
        default_gid=gid,
    )


def format_ls_long_line(
    *,
    mode: int,
    is_dir: bool,
    is_lnk: bool,
    nlink: int,
    uid: int,
    gid: int,
    size: int,
    mtime_ns: int,
    name: str,
    link_target: Optional[str] = None,
    contract: SurfaceContract = DEFAULT_SURFACE,
    now_ns: Optional[int] = None,
    size_width: int = 1,
    nlink_width: int = 1,
    user_width: int = 1,
    group_width: int = 1,
) -> str:
    """One GNU `ls -l` line (no trailing newline)."""
    mstr = mode_string(mode, is_dir=is_dir, is_lnk=is_lnk)
    user = contract.user_name(uid)
    group = contract.group_name(gid)
    tcol = format_ls_time(mtime_ns, now_ns=now_ns)
    display = name
    if is_lnk and link_target is not None:
        display = f"{name} -> {link_target}"
    return (
        f"{mstr} {nlink:{nlink_width}d} {user:<{user_width}} {group:<{group_width}} "
        f"{size:{size_width}d} {tcol} {display}"
    )
