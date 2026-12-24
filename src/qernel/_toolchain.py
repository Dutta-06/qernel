from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path


def cache_dir() -> Path:
    if os.environ.get("QERNEL_CACHE_DIR"):
        return Path(os.environ["QERNEL_CACHE_DIR"])
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "qernel"

def cpu_key() -> str:
    parts = [platform.machine(), platform.system()]
    try:  
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith(("model name", "flags", "Features")):
                    parts.append(line.strip())
                    if len(parts) > 6:
                        break
    except OSError:
        parts.append(platform.processor())
    return "|".join(parts)

def compiler() -> str | None:
    return shutil.which(os.environ.get("CC", "") or "cc") or shutil.which("gcc") or shutil.which("clang")

def compiler_id(cc: str) -> str:
    try:
        return subprocess.run([cc, "--version"], capture_output=True, text=True, timeout=20, check=False).stdout.splitlines()[0]
    except Exception:  # noqa: BLE001
        return cc

def run(cc: str, args: list[str], timeout: int = 300) -> str | None:
    try:
        r = subprocess.run([cc, *args], capture_output=True, text=True, timeout=timeout, check=False)
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip().splitlines()
        return msg[-1] if msg else "compile failed"
    return None


def dlopen(path: Path) -> ctypes.CDLL:
    had = "OMP_WAIT_POLICY" in os.environ
    if not had:
        os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    try:
        return ctypes.CDLL(str(path))
    finally:
        if not had:
            os.environ.pop("OMP_WAIT_POLICY", None)
class Cache:
    def __init__(self, cc: str, prefix: str, sources: Sequence[Path], suffix: str = ".so"):
        self.dir = cache_dir()
        self.dir.mkdir(parents=True, exist_ok=True)
        self._base = hashlib.sha256(b"\0".join(Path(p).read_bytes() for p in sources))
        self._base.update(b"\0" + compiler_id(cc).encode() + b"\0" + cpu_key().encode())
        self._prefix, self._suffix = prefix, suffix

    def path(self, flags: list[str], libs: Sequence[str] = ()) -> Path:
        h = self._base.copy()
        h.update(b"\0" + " ".join(flags).encode() + b"\0" + " ".join(libs).encode())
        return self.dir / f"{self._prefix}-{h.hexdigest()[:20]}{self._suffix}"

    def find(self, flag_sets: Sequence[list[str]], lib_sets: Sequence[Sequence[str]] = ((),)) -> tuple[Path, str] | None:
        for flags in flag_sets:
            for libs in lib_sets:
                if (out := self.path(flags, libs)).exists():
                    return out, " ".join([*flags, *libs])
        return None

    def publish(self, built: Path, flags: list[str], libs: Sequence[str] = ()) -> tuple[Path, str]:
        out = self.path(flags, libs)
        os.replace(built, out)
        return out, " ".join([*flags, *libs])

def build_linked(
    cc: str,
    cache: Cache,
    flag_sets: Sequence[list[str]],
    lib_sets: Sequence[Sequence[str]],
    jobs: Sequence[tuple[Path, list[str]]],
    link: str = "-shared",
) -> tuple[Path | None, str]:
    if (hit := cache.find(flag_sets, lib_sets)) is not None: 
        return hit
    last = "compile failed"
    for flags in flag_sets:
        with tempfile.TemporaryDirectory(dir=cache.dir) as tmp:
            objs, err = [], None
            for src, extra in jobs:
                obj = Path(tmp) / (src.stem + ".o")
                err = run(cc, [*flags, *extra, "-w", "-c", str(src), "-o", str(obj)])
                if err:
                    break
                objs.append(str(obj))
            if err:
                last = err
                continue
            built = Path(tmp) / "built"
            for libs in lib_sets:
                err = run(cc, [*flags, link, *objs, "-o", str(built), *libs, "-lm"])
                if err is None:
                    return cache.publish(built, flags, libs)
                last = err
            return None, f"no BLAS/LAPACK library links ({last})"
    return None, last

_guard_lock = threading.Lock()
_guard: tuple[int, int] | None = None  

def share_blas_guard(lib: ctypes.CDLL, prefix: str) -> None:
    global _guard
    enter, leave, share = (getattr(lib, f"{prefix}_blas_{name}", None) for name in ("enter", "leave", "share"))
    if enter is None or leave is None or share is None:
        return
    addr = tuple(ctypes.cast(f, ctypes.c_void_p).value for f in (enter, leave))
    with _guard_lock:
        if _guard is None:
            _guard = addr
        elif _guard != addr:  
            share(ctypes.c_void_p(_guard[0]), ctypes.c_void_p(_guard[1]))
