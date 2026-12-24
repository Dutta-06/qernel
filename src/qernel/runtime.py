from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import mmap
import os
import select
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import _toolchain as tc
from . import core

PROTO_VERSION = 2
MAGIC = 0x32545251
MAX_PAYLOAD = 64 << 10
MAX_STREAMS, MAX_WEIGHT, MAX_OUTSTANDING, CONTROL_RESERVE = 16, 8, 32, 32

(OP_HELLO, OP_PING, OP_STATUS, OP_MAP, OP_SAMPLER_NEW, OP_LOOKUP, OP_FREE, OP_QUERY, OP_EXACT, OP_CHECK_EVAL, OP_SHUTDOWN, OP_STREAM_NEW,
 OP_STREAM_FREE, OP_CANCEL) = range(1, 15)
_CONTROL_OPS = frozenset({OP_STREAM_NEW, OP_STREAM_FREE, OP_CANCEL})
E_BUSY, E_CANCELLED, E_DEADLINE, E_STREAM = -10, -14, -15, -16
F_FD = 1
OBJ_MATRIX, OBJ_BUFFER, OBJ_SAMPLER = 1, 2, 3
_OBJ_TYPES = {OBJ_MATRIX: "matrix", OBJ_BUFFER: "buffer", OBJ_SAMPLER: "sampler"}
Q_FUSED, Q_PROFILE, Q_STREAM = 1, 2, 4
STAGES = core.STAGES

_STATUS_NAMES = {
    -1: "I/O error", -2: "protocol error", -3: "bad argument", -4: "not found", -5: "name already taken", -6: "server out of memory",
    -7: "over a server limit", -8: "file or descriptor cannot be mapped as asked", -9: "core failure", -10: "busy",
    -11: "operation not supported", -12: "protocol version mismatch", -13: "connection closed", -14: "cancelled", -15: "deadline passed",
    -16: "no such stream",
}

_REQ_HDR = struct.Struct("<IHHIIII")
_REP_HDR = struct.Struct("<IHHIIii")
_HELLO_REQ = struct.Struct("<II")
_HELLO_REP = struct.Struct("<6I2Q2I")
_MAP_REQ = struct.Struct("<IIqqqqII")
_MAP_REP = struct.Struct("<QQqqqII")
_SAMPLER_REQ = struct.Struct("<QqqII")
_SAMPLER_REP = struct.Struct("<QddQqqqqQ")
_LOOKUP_REQ = struct.Struct("<II")
_LOOKUP_REP = struct.Struct("<QIIqqqQqqd")
_FREE_REQ = struct.Struct("<Q")
_QUERY_REQ = struct.Struct("<QQqqqqiidiIQdddd")
_QUERY_REP = struct.Struct("<QQ6diiqiidqqQ8d")
_EXACT_REQ = struct.Struct("<QQqd")
_EXACT_REP = struct.Struct("<QQqQ")
_CHECK_REQ = struct.Struct("<6diiqii4dq")
_CHECK_REP = struct.Struct("<iidq")
_OBJ_INFO = struct.Struct("<QIIqqQII64s")
_STATUS_REQ = struct.Struct("<II")
_STATUS_REP = struct.Struct("<6I16QII")
_STREAM_REQ = struct.Struct("<II")
_STREAM_REP = struct.Struct("<II")
_STREAM_FREE_REQ = struct.Struct("<II")
_CANCEL_REQ = struct.Struct("<II")
_CANCEL_REP = struct.Struct("<II")
_LAYOUT = {_REQ_HDR: 24, _REP_HDR: 24, _HELLO_REQ: 8, _HELLO_REP: 48, _MAP_REQ: 48, _MAP_REP: 48, _SAMPLER_REQ: 32, _SAMPLER_REP: 72,
           _LOOKUP_REQ: 8, _LOOKUP_REP: 72, _FREE_REQ: 8, _QUERY_REQ: 112, _QUERY_REP: 184, _EXACT_REQ: 32, _EXACT_REP: 32,
           _CHECK_REQ: 112, _CHECK_REP: 24, _OBJ_INFO: 112, _STATUS_REQ: 8, _STATUS_REP: 160, _STREAM_REQ: 8, _STREAM_REP: 8, _STREAM_FREE_REQ: 8, _CANCEL_REQ: 8, _CANCEL_REP: 8}
for _s, _n in _LAYOUT.items():
    if _s.size != _n:
        raise ImportError(f"qernel.runtime: struct {_s.format!r} is {_s.size} bytes, qernel_rt.h says {_n}")


class RuntimeUnavailable(RuntimeError):
    pass


class ServerError(RuntimeError):

    def __init__(self, status: int, message: str, qn_status: int = 0):
        super().__init__(f"{_STATUS_NAMES.get(status, status)}: {message}" if message else str(_STATUS_NAMES.get(status, status)))
        self.status, self.qn_status = status, qn_status


class DeadlineExceeded(ServerError, TimeoutError):
    pass


def socket_path() -> str:
    env = os.environ.get("QERNEL_RUNTIME_SOCKET")
    if env:
        return env
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg and xdg.startswith("/"):
        return f"{xdg}/qernel/runtime.sock"
    return f"/tmp/qernel-{os.geteuid()}/runtime.sock"


_CORE_SRC = Path(core.__file__).with_name("_native") / "core"
_SERVER_SOURCES = (core._KERNELS, core._CORE, _CORE_SRC / "src" / "qrt_server.c", _CORE_SRC / "src" / "qrt_client.c")
_SERVER_HEADERS = (*core._HEADERS, _CORE_SRC / "include" / "qernel_rt.h")
_build_lock = threading.Lock()


def _build_server(cc: str) -> tuple[Path | None, str]:
    inc = f"-I{_CORE_SRC / 'include'}"
    cache = tc.Cache(cc, "qernel-runtime", (*_SERVER_SOURCES, *_SERVER_HEADERS), suffix="")
    jobs = [(src, ["-std=c99", "-DQK_QUERY_PAR=1", inc] if src == core._KERNELS else ["-std=gnu11", inc]) for src in _SERVER_SOURCES]
    return tc.build_linked(cc, cache, core._FLAG_SETS, core._BLAS_LIBS, jobs, link="-pthread")


def server_binary(*, build: bool = True) -> Path:
    env = os.environ.get("QERNEL_RUNTIME_BIN")
    if env:
        if not os.access(env, os.X_OK):
            raise RuntimeUnavailable(f"QERNEL_RUNTIME_BIN={env} is not an executable")
        return Path(env)
    found = shutil.which("qernel-runtime")
    if found:
        return Path(found)
    if sys.platform != "linux":
        raise RuntimeUnavailable("the runtime needs Linux (memfd, SCM_RIGHTS, SO_PEERCRED)")
    cc = tc.compiler()
    if cc is None:
        raise RuntimeUnavailable("no C compiler found to build qernel-runtime (set CC, or put a built qernel-runtime on PATH)")
    with _build_lock:
        path, why = _build_server(cc) if build else (None, "build disabled")
        if path is None:
            raise RuntimeUnavailable(f"cannot build qernel-runtime: {why}")
        return path


@dataclasses.dataclass(frozen=True)
class RemoteCheck:

    spread: float
    spread_se: float
    rel_residual: float
    excess: float
    excess_se: float
    loss_sd: float
    shrink: int
    splits: int
    val_draws: int
    method: str
    trusted: bool
    loss_upper: float
    rows_needed: int
    queue_s: float
    exec_s: float
    stages: dict[str, float] | None = None
    start_s: float = 0.0


@dataclasses.dataclass(frozen=True)
class SamplerInfo:
    id: int
    name: str
    shape: tuple[int, int]
    dtype: str
    fro_sq: float
    block_rows: int
    min_draws: int
    bytes: int
    build_s: float = 0.0


_SEAL_SEAL, _SEAL_SHRINK, _SEAL_GROW, _SEAL_WRITE = 1, 2, 4, 8
_F_ADD_SEALS = 1033


def _sealed_memfd(arr: np.ndarray) -> int:
    import fcntl

    fd = os.memfd_create("qernel-runtime", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        view = memoryview(arr).cast("B")
        done = 0
        while done < len(view):
            done += os.write(fd, view[done:done + (1 << 30)])
        fcntl.fcntl(fd, _F_ADD_SEALS, _SEAL_SHRINK | _SEAL_GROW | _SEAL_WRITE | _SEAL_SEAL)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _memmap_location(a: np.memmap) -> tuple[str, int]:
    mm = getattr(a, "_mmap", None)
    if mm is None or a.filename is None:
        raise ValueError("cannot tell where this memmap lies in its file")
    base = np.frombuffer(mm, dtype=np.uint8).__array_interface__["data"][0]
    start = int(a.offset) - int(a.offset) % mmap.ALLOCATIONGRANULARITY
    return os.path.realpath(a.filename), start + (a.__array_interface__["data"][0] - base)


def _dtype_code(dtype) -> int:
    dt = np.dtype(dtype)
    if dt == np.float32:
        return 0
    if dt == np.float64:
        return 1
    raise ValueError("the runtime reads float32 and float64 matrices")


def _recv_exact(sock: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            raise ConnectionError("the server closed the connection")
        got += r
    return buf


def _name_bytes(name: str | None) -> bytes:
    if name is None:
        return b""
    raw = name.encode()
    if not raw or len(raw) > 63 or any(not (c.isalnum() or c in "._-") or ord(c) > 127 for c in name):
        raise ValueError("a name is 1 to 63 ASCII letters, digits, '.', '_' or '-'")
    return raw


def _deadline_ms(deadline: float | None) -> int:
    if deadline is None or deadline == 0:
        return 0
    if not deadline > 0:
        raise ValueError("a deadline is a positive number of seconds")
    return min(max(1, int(-(-deadline * 1000 // 1))), 0xFFFFFFFF)


def _stream_id(rt: Runtime, stream) -> int:
    if stream is None:
        return 0
    if isinstance(stream, Stream):
        if stream.rt is not rt:
            raise ValueError("this stream belongs to another connection")
        return stream.id
    return int(stream)


def _decode_query(rep, profile: bool) -> tuple[np.ndarray, RemoteCheck]:
    f = _QUERY_REP.unpack_from(rep)
    n = f[15]
    x = np.frombuffer(rep, dtype=np.float64, count=n, offset=_QUERY_REP.size)
    check = RemoteCheck(spread=f[2], spread_se=f[3], rel_residual=f[4], excess=f[5], excess_se=f[6], loss_sd=f[7], shrink=f[8],
                        splits=f[9], val_draws=f[10], method="iterative" if f[11] == 1 else "exact", trusted=bool(f[12]),
                        loss_upper=f[13], rows_needed=f[14], queue_s=f[0] * 1e-6, exec_s=f[1] * 1e-6,
                        stages=dict(zip(STAGES, f[17:25], strict=True)) if profile else None, start_s=f[16] * 1e-6)
    return x, check


def _server_error(status: int, qn_status: int, body) -> ServerError:
    cls = DeadlineExceeded if status == E_DEADLINE else ServerError
    return cls(status, bytes(body).decode(errors="replace"), qn_status)


def _no_cleanup() -> None:
    pass


def _in_event_loop() -> bool:
    aio = sys.modules.get("asyncio")
    if aio is None:
        return False
    try:
        aio.get_running_loop()
    except RuntimeError:
        return False
    return True


class Request(concurrent.futures.Future):

    def __init__(self, rt: Runtime, op: int, decode: Callable | None):
        super().__init__()
        self.rt, self.op, self.seq, self._decode, self._sem = rt, op, 0, decode, None

    def cancel_nowait(self) -> Request | None:
        if self.done():
            return None
        return self.rt._submit(OP_CANCEL, _CANCEL_REQ.pack(self.seq, 0), decode=lambda body: bool(_CANCEL_REP.unpack(body)[0]))

    def cancel(self) -> bool:
        if self.done():
            return self.cancelled()
        if threading.current_thread() is self.rt._reader:
            raise RuntimeError("cancel() waits for the server and cannot run on the reader thread (a done-callback): use cancel_nowait()")
        answer = self.cancel_nowait()
        if answer is None or _in_event_loop():
            return self.cancelled()
        answer.result()
        return self.cancelled()

    def _server_cancelled(self) -> None:
        if concurrent.futures.Future.cancel(self):
            self.set_running_or_notify_cancel()

    def _finish(self, status: int, qn_status: int, body: bytearray) -> None:
        if self.done():
            return
        if status == 0:
            try:
                value = self._decode(body) if self._decode is not None else body
            except Exception as e:  # noqa: BLE001
                self.set_exception(e)
            else:
                self.set_result(value)
        elif status == E_CANCELLED:
            self._server_cancelled()
        else:
            self.set_exception(_server_error(status, qn_status, body))


class Stream:

    def __init__(self, rt: Runtime, sid: int, weight: int):
        self.rt, self.id, self.weight = rt, sid, weight
        self._inflight: set[Request] = set()
        self._ilock = threading.Lock()
        self._freed = False

    def _track(self, req: Request) -> None:
        with self._ilock:
            self._inflight.add(req)
        req.add_done_callback(self._untrack)

    def _untrack(self, req: Request) -> None:
        with self._ilock:
            self._inflight.discard(req)

    def _snapshot(self) -> list[Request]:
        with self._ilock:
            return list(self._inflight)

    def synchronize(self, timeout: float | None = None) -> None:
        pending = self._snapshot()
        if pending:
            _done, not_done = concurrent.futures.wait(pending, timeout=timeout)
            if not_done:
                raise TimeoutError(f"{len(not_done)} requests on stream {self.id} are still waiting")
        self.rt.ping(stream=self)

    def free(self) -> None:
        if self._freed:
            return
        concurrent.futures.wait(self._snapshot())
        self.rt._call(OP_STREAM_FREE, _STREAM_FREE_REQ.pack(self.id, 0))
        self._freed = True

    def __enter__(self) -> Stream:  # noqa: PYI034
        return self

    def __exit__(self, *exc) -> None:
        with contextlib.suppress(OSError, ServerError):
            self.free()

    def __repr__(self) -> str:
        return f"Stream(id={self.id}, weight={self.weight})"


class _Remote:

    __slots__ = ("_freed", "id", "name", "rt")

    def __init__(self, rt: Runtime, oid: int, name: str | None):
        self.rt, self.id, self.name, self._freed = rt, oid, name, False

    def free(self) -> None:
        if not self._freed:
            self.rt._call(OP_FREE, _FREE_REQ.pack(self.id))
            self._freed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        with contextlib.suppress(OSError, ServerError):
            self.free()


class RemoteMatrix(_Remote):

    __slots__ = ("dtype", "from_file", "lda", "nbytes", "shape")

    def __init__(self, rt, oid, name, shape, lda, dtype, nbytes, from_file):
        super().__init__(rt, oid, name)
        self.shape, self.lda, self.dtype, self.nbytes, self.from_file = shape, lda, dtype, nbytes, from_file

    def exact(self, b, k: int, ridge: float = 0.0) -> np.ndarray:
        buf, done = self.rt._target(b, self.shape[0])
        try:
            rep = self.rt._call(OP_EXACT, _EXACT_REQ.pack(self.id, buf, int(k), float(ridge)))
        finally:
            done()
        return np.frombuffer(rep, dtype=np.float64, offset=_EXACT_REP.size).copy()

    def __repr__(self) -> str:
        return f"RemoteMatrix(id={self.id}, name={self.name!r}, shape={self.shape}, dtype={np.dtype(self.dtype).name})"


class RemoteBuffer(_Remote):

    __slots__ = ("length",)

    def __init__(self, rt, oid, name, length):
        super().__init__(rt, oid, name)
        self.length = length

    def __repr__(self) -> str:
        return f"RemoteBuffer(id={self.id}, name={self.name!r}, length={self.length})"


class RemoteSampler(_Remote):

    __slots__ = ("info", "matrix")

    def __init__(self, rt, info: SamplerInfo, matrix: RemoteMatrix | None = None):
        super().__init__(rt, info.id, info.name or None)
        self.info, self.matrix = info, matrix

    @property
    def shape(self) -> tuple[int, int]:
        return self.info.shape

    @property
    def fro_sq(self) -> float:
        return self.info.fro_sq

    def _prepare(self, b, k, rows, seed, ridge, solve_rows, val_rows, shrink, splits, method, fused, profile, tol, z, loss_tol, margin):
        meth = {"auto": 0, "exact": 1, "iterative": 2}[method]
        buf, done = self.rt._target(b, self.shape[0])
        flags = (Q_FUSED if fused else 0) | (Q_PROFILE if profile else 0) | (Q_STREAM if seed is None else 0)
        req = _QUERY_REQ.pack(self.id, buf, int(k), int(rows), int(solve_rows), int(val_rows), int(shrink), int(splits), float(ridge), meth,
                              flags, 0 if seed is None else int(seed) & 0xFFFFFFFFFFFFFFFF, tol, z, -1.0 if loss_tol is None else loss_tol, margin)
        return req, done

    def query(self, b, k: int, rows: int, *, seed: int | None = None, ridge: float = 0.0, solve_rows: int = 0, val_rows: int = 0,
              shrink: int = 0, splits: int = 0, method: str = "auto", fused: bool = True, profile: bool = False, tol: float = 0.01,
              z: float = 2.0, loss_tol: float | None = 0.03, margin: float = 1.25, stream: Stream | int | None = None,
              deadline: float | None = None) -> tuple[np.ndarray, RemoteCheck]:
        req, done = self._prepare(b, k, rows, seed, ridge, solve_rows, val_rows, shrink, splits, method, fused, profile, tol, z, loss_tol, margin)
        try:
            rep = self.rt._call(OP_QUERY, req, stream=_stream_id(self.rt, stream), deadline_ms=_deadline_ms(deadline))
        finally:
            done()
        return _decode_query(rep, profile)

    def query_async(self, b, k: int, rows: int, *, seed: int | None = None, ridge: float = 0.0, solve_rows: int = 0, val_rows: int = 0,
                    shrink: int = 0, splits: int = 0, method: str = "auto", fused: bool = True, profile: bool = False, tol: float = 0.01,
                    z: float = 2.0, loss_tol: float | None = 0.03, margin: float = 1.25, stream: Stream | int | None = None,
                    deadline: float | None = None) -> Request:
        req, done = self._prepare(b, k, rows, seed, ridge, solve_rows, val_rows, shrink, splits, method, fused, profile, tol, z, loss_tol, margin)
        try:
            fut = self.rt._submit(OP_QUERY, req, stream=stream, deadline_ms=_deadline_ms(deadline), decode=lambda body: _decode_query(body, profile))
        except BaseException:
            done()
            raise
        fut.add_done_callback(lambda _f: done())
        return fut

    solve = query

    def verdict(self, check: RemoteCheck, *, rows: int, tol: float = 0.01, z: float = 2.0, loss_tol: float | None = 0.03,
                margin: float = 1.25) -> tuple[bool, float, int]:
        return self.rt.check_eval(check, rows=rows, tol=tol, z=z, loss_tol=loss_tol, margin=margin)

    def __repr__(self) -> str:
        return f"RemoteSampler(id={self.id}, name={self.name!r}, shape={self.shape}, block_rows={self.info.block_rows})"


class Runtime:

    def __init__(self, path: str | os.PathLike | None = None, *, timeout: float | None = None):
        self.path = str(path) if path is not None else socket_path()
        self._lock = threading.Lock()
        self._plock = threading.Lock()
        self._wlock = threading.Lock()
        self._seq = 0
        self._timeout = timeout
        self._pending: dict[int, Request] = {}
        self._reader: threading.Thread | None = None
        self._slots = threading.BoundedSemaphore(MAX_OUTSTANDING)
        self._ctl_slots = threading.BoundedSemaphore(CONTROL_RESERVE)
        self._garbage: list[int] = []
        self._sock: socket.socket | None = None
        self._buffers: dict[tuple, RemoteBuffer] = {}
        self.server_pid: int | None = None
        self._proc: subprocess.Popen | None = None
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(timeout)
            s.connect(self.path)
            cred = struct.unpack("3i", s.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
            if cred[1] != os.geteuid():
                raise RuntimeUnavailable(f"the server at {self.path} belongs to another user (uid {cred[1]})")
        except OSError as e:
            s.close()
            raise RuntimeUnavailable(f"no qernel-runtime at {self.path}: {e}") from e
        except BaseException:
            s.close()
            raise
        self._sock = s
        try:
            rep = self._call(OP_HELLO, _HELLO_REQ.pack(PROTO_VERSION, os.getpid()))
        except ConnectionError as e:
            self.close()
            raise RuntimeUnavailable(f"the server at {self.path} closed the connection at the protocol-{PROTO_VERSION} hello ({e}): it is probably an "
                                     "older qernel-runtime; stop it (kill its process) and start a new one") from e
        except BaseException:
            self.close()
            raise
        h = _HELLO_REP.unpack(rep)
        self.info = {"proto": h[0], "qernel_version": h[1], "pid": h[2], "uid": h[3], "threads": h[4], "max_clients": h[5],
                     "max_bytes": h[6], "max_query_bytes": h[7], "max_streams": h[8], "max_outstanding": h[9]}


    @classmethod
    def start(cls, path: str | os.PathLike | None = None, *, threads: int = 0, max_bytes: int | None = None,
              max_query_bytes: int | None = None, max_clients: int | None = None, idle_exit: float | None = None,
              wait: float = 30.0, timeout: float | None = None) -> Runtime:
        path = str(path) if path is not None else socket_path()
        with contextlib.suppress(RuntimeUnavailable):
            return cls(path, timeout=timeout)
        exe = server_binary()
        cmd = [str(exe), "--socket", path, "--quiet"]
        if threads:
            cmd += ["--threads", str(int(threads))]
        if max_bytes is not None:
            cmd += ["--max-bytes", str(int(max_bytes))]
        if max_query_bytes is not None:
            cmd += ["--max-query-bytes", str(int(max_query_bytes))]
        if max_clients is not None:
            cmd += ["--max-clients", str(int(max_clients))]
        if idle_exit is not None:
            cmd += ["--idle-exit", str(float(idle_exit))]
        Path(path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        log_path = Path(path + ".log")
        log = log_path.open("ab")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, start_new_session=True, close_fds=True)
        log.close()
        try:
            deadline = time.monotonic() + wait
            line = b""
            while time.monotonic() < deadline and not line.endswith(b"\n"):
                r, _, _ = select.select([proc.stdout], [], [], 0.1)
                if r:
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    if not chunk:
                        break
                    line += chunk
                elif proc.poll() is not None:
                    break
            if not line.startswith(b"listening"):
                proc.poll()
                with contextlib.suppress(RuntimeUnavailable):
                    return cls(path, timeout=timeout)
                msg = log_path.read_text(errors="replace").strip().splitlines()[-1:] if log_path.exists() else []
                raise RuntimeUnavailable(f"qernel-runtime did not start (exit code {proc.returncode}): {' '.join(msg)}")
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise
        finally:
            proc.stdout.close()
        rt = cls(path, timeout=timeout)
        rt.server_pid, rt._proc = proc.pid, proc
        return rt

    def close(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        reader = self._reader
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=10)
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        self._fail_all(ConnectionError("the connection is closed"))
        if self._proc is not None:
            self._proc.poll()
            self._proc = None

    def shutdown(self) -> None:
        try:
            self._call(OP_SHUTDOWN, b"")
        finally:
            proc, self._proc = self._proc, None
            self.close()
            if proc is not None:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def __enter__(self) -> Runtime:  # noqa: PYI034
        return self

    def __exit__(self, *exc) -> None:
        self.close()


    def _call(self, op: int, payload: bytes, fd: int | None = None, *, stream: int = 0, deadline_ms: int = 0) -> bytearray:
        if len(payload) > MAX_PAYLOAD:
            raise ValueError("request too long")
        if threading.current_thread() is self._reader:
            raise RuntimeError("a done-callback runs on the thread that reads the server's answers, so it cannot wait for the server: hand "
                               "the work to another thread")
        with self._lock:
            if self._reader is None:
                if self._sock is None:
                    raise ConnectionError("the connection is closed")
                seq = self._next_seq()
                msg = _REQ_HDR.pack(MAGIC, op, F_FD if fd is not None else 0, len(payload), seq, stream, deadline_ms) + payload
                try:
                    if fd is None:
                        self._sock.sendall(msg)
                    else:
                        socket.send_fds(self._sock, [msg], [fd])
                    hdr = _recv_exact(self._sock, _REP_HDR.size)
                    magic, rop, _flags, ln, rseq, status, qn_status = _REP_HDR.unpack(hdr)
                    if magic != MAGIC or rop != op or rseq != seq or ln > (1 << 30):
                        raise ConnectionError("the reply does not match the request")
                    body = _recv_exact(self._sock, ln)
                except OSError:
                    self.close()
                    raise
                if status != 0:
                    raise _server_error(status, qn_status, body)
                return body
        fut = self._submit(op, payload, fd, stream=stream, deadline_ms=deadline_ms)
        try:
            return fut.result(self._timeout)
        except concurrent.futures.TimeoutError as e:
            raise TimeoutError(f"no answer from the server within {self._timeout} s (the request stays queued there)") from e


    def _next_seq(self) -> int:
        with self._plock:
            self._seq = self._seq % 0xFFFFFFFF + 1
            return self._seq

    def _start_reader(self) -> None:
        if self._reader is not None:
            return
        with self._lock:
            if self._reader is not None:
                return
            sock = self._sock
            if sock is None:
                raise ConnectionError("the connection is closed")
            sock.settimeout(None)
            t = threading.Thread(target=self._read_loop, args=(sock,), name="qernel-runtime-reader", daemon=True)
            self._reader = t
            t.start()

    def _read_loop(self, sock: socket.socket) -> None:
        err: Exception = ConnectionError("the connection is closed")
        try:
            while True:
                magic, rop, _flags, ln, rseq, status, qn_status = _REP_HDR.unpack(_recv_exact(sock, _REP_HDR.size))
                if magic != MAGIC or ln > (1 << 30):
                    raise ConnectionError("a reply that is not of this protocol")
                body = _recv_exact(sock, ln)
                with self._plock:
                    req = self._pending.pop(rseq, None)
                if req is None or req.op != rop:
                    raise ConnectionError("a reply to a request that was not sent")
                sem, req._sem = req._sem, None
                if sem is not None:
                    sem.release()
                req._finish(status, qn_status, body)
        except (OSError, struct.error) as e:
            err = ConnectionError(f"the connection to the server was lost: {e}")
        finally:
            self._fail_all(err)
            self.close()

    def _fail_all(self, exc: Exception) -> None:
        with self._plock:
            reqs = list(self._pending.values())
            self._pending.clear()
        for r in reqs:
            sem, r._sem = r._sem, None
            if sem is not None:
                sem.release()
            with contextlib.suppress(concurrent.futures.InvalidStateError):
                r.set_exception(exc)

    def _flush_garbage(self) -> None:
        while self._garbage:
            try:
                oid = self._garbage.pop()
            except IndexError:
                return
            with contextlib.suppress(Exception):
                self._submit(OP_FREE, _FREE_REQ.pack(oid))

    def _submit(self, op: int, payload: bytes, fd: int | None = None, *, stream: Stream | int | None = None, deadline_ms: int = 0,
                decode: Callable | None = None) -> Request:
        if len(payload) > MAX_PAYLOAD:
            raise ValueError("request too long")
        sid = _stream_id(self, stream)
        on_reader = threading.current_thread() is self._reader
        if not on_reader:
            self._flush_garbage()
        self._start_reader()
        sem = self._ctl_slots if op in _CONTROL_OPS else self._slots
        if on_reader:
            if not sem.acquire(blocking=False):
                raise RuntimeError("a done-callback cannot wait for a free request slot")
        else:
            while not sem.acquire(timeout=0.25):
                if self._sock is None:
                    raise ConnectionError("the connection is closed")
        req = Request(self, op, decode)
        try:
            with self._wlock:
                sock = self._sock
                if sock is None:
                    raise ConnectionError("the connection is closed")
                req.seq = self._next_seq()
                with self._plock:
                    self._pending[req.seq] = req
                req._sem = sem
                msg = _REQ_HDR.pack(MAGIC, op, F_FD if fd is not None else 0, len(payload), req.seq, sid, deadline_ms) + payload
                try:
                    if fd is None:
                        sock.sendall(msg)
                    else:
                        socket.send_fds(sock, [msg], [fd])
                except BaseException:
                    with self._plock:
                        self._pending.pop(req.seq, None)
                    raise
        except BaseException:
            sem.release()
            raise
        if isinstance(stream, Stream):
            stream._track(req)
        return req

    def stream(self, weight: int = 1) -> Stream:
        weight = int(weight)
        if not 1 <= weight <= MAX_WEIGHT:
            raise ValueError(f"a stream's weight is 1 to {MAX_WEIGHT}")
        rep = self._call(OP_STREAM_NEW, _STREAM_REQ.pack(weight, 0))
        return Stream(self, _STREAM_REP.unpack(rep)[0], weight)


    def ping(self, stream: Stream | int | None = None) -> float:
        t = time.perf_counter()
        self._call(OP_PING, b"", stream=_stream_id(self, stream))
        return time.perf_counter() - t

    def status(self, max_list: int = 256) -> dict:
        rep = self._call(OP_STATUS, _STATUS_REQ.pack(max_list, 0))
        f = _STATUS_REP.unpack_from(rep)
        objs = []
        for i in range(f[22]):
            o = _OBJ_INFO.unpack_from(rep, _STATUS_REP.size + i * _OBJ_INFO.size)
            objs.append({"id": o[0], "type": _OBJ_TYPES.get(o[1], o[1]), "dtype": "float32" if o[2] == 0 else "float64",
                         "m": o[3], "n": o[4], "bytes": o[5], "refs": o[6], "named": bool(o[7] & 1), "from_file": bool(o[7] & 2),
                         "name": o[8].split(b"\0", 1)[0].decode()})
        return {"proto": f[0], "qernel_version": f[1], "pid": f[2], "uid": f[3], "threads": f[4], "max_clients": f[5], "uptime_s": f[6] * 1e-6,
                "queries": f[7], "builds": f[8], "exacts": f[9], "clients_now": f[10], "clients_total": f[11], "objects": f[12], "bytes_owned": f[13],
                "bytes_mapped": f[14], "max_bytes": f[15], "busy_s": f[16] * 1e-6, "max_query_bytes": f[17], "jobs_cancelled": f[18],
                "jobs_expired": f[19], "jobs_discarded": f[20], "streams_now": f[21], "list": objs, "truncated": bool(f[23])}

    def _map(self, kind: int, dtype_code: int, m: int, n: int, lda: int, offset: int, name: str | None, path: str | None, fd: int | None):
        nm = _name_bytes(name)
        pb = path.encode() if path is not None else b""
        rep = self._call(OP_MAP, _MAP_REQ.pack(kind, dtype_code, m, n, lda, offset, len(nm), len(pb)) + nm + pb, fd)
        return _MAP_REP.unpack(rep)

    def map_matrix(self, source, *, shape: tuple[int, int] | None = None, dtype=None, name: str | None = None, offset: int = 0,
                   lda: int | None = None) -> RemoteMatrix:
        fd, path = None, None
        try:
            if isinstance(source, np.memmap) and source.filename is not None:
                if source.ndim != 2 or source.strides[1] != source.itemsize or source.strides[0] % source.itemsize:
                    raise ValueError("need a 2-D matrix with a contiguous last axis")
                shape, dtype, lda = source.shape, source.dtype, source.strides[0] // source.itemsize
                path, offset = _memmap_location(source)
            elif isinstance(source, np.ndarray):
                if source.ndim != 2:
                    raise ValueError("need a 2-D matrix")
                _dtype_code(source.dtype)
                a = np.ascontiguousarray(source)
                shape, dtype, lda, offset = a.shape, a.dtype, a.shape[1], 0
                fd = _sealed_memfd(a)
            else:
                path = os.fspath(source)
                if shape is None or dtype is None:
                    raise ValueError("a path needs shape= and dtype=")
            m, n = int(shape[0]), int(shape[1])
            r = self._map(OBJ_MATRIX, _dtype_code(dtype), m, n, int(lda if lda is not None else n), int(offset), name,
                          None if fd is not None else path, fd)
            return RemoteMatrix(self, r[0], name, (r[2], r[3]), r[4], np.dtype(np.float32 if r[5] == 0 else np.float64), r[1], bool(r[6]))
        finally:
            if fd is not None:
                os.close(fd)

    def map_buffer(self, source, *, length: int | None = None, name: str | None = None, offset: int = 0) -> RemoteBuffer:
        fd, path = None, None
        try:
            if isinstance(source, np.memmap) and source.filename is not None:
                if source.ndim != 1 or source.dtype != np.float64 or not source.flags.c_contiguous:
                    raise ValueError("need a contiguous 1-D float64 memmap")
                length = source.shape[0]
                path, offset = _memmap_location(source)
            elif isinstance(source, np.ndarray):
                a = np.ascontiguousarray(source, dtype=np.float64)
                if a.ndim != 1:
                    raise ValueError("need a 1-D vector")
                length, offset = a.shape[0], 0
                fd = _sealed_memfd(a)
            else:
                path = os.fspath(source)
                if length is None:
                    raise ValueError("a path needs length=")
            r = self._map(OBJ_BUFFER, 1, int(length), 1, 1, int(offset), name, None if fd is not None else path, fd)
            return RemoteBuffer(self, r[0], name, r[2])
        finally:
            if fd is not None:
                os.close(fd)

    put = map_buffer

    def sampler(self, matrix: RemoteMatrix, *, name: str | None = None, block_rows: int | str = "auto", min_draws: int = 64) -> RemoteSampler:
        br = -1 if block_rows == "auto" else int(block_rows)
        nm = _name_bytes(name)
        rep = self._call(OP_SAMPLER_NEW, _SAMPLER_REQ.pack(matrix.id, br, int(min_draws), len(nm), 0) + nm)
        r = _SAMPLER_REP.unpack(rep)
        info = SamplerInfo(id=r[0], name=name or "", shape=(r[6], r[7]), dtype=np.dtype(matrix.dtype).name, fro_sq=r[1], block_rows=r[4], min_draws=r[5],
                           bytes=r[3], build_s=r[2])
        return RemoteSampler(self, info, matrix)

    def lookup(self, name: str):
        nm = _name_bytes(name)
        r = _LOOKUP_REP.unpack(self._call(OP_LOOKUP, _LOOKUP_REQ.pack(len(nm), 0) + nm))
        oid, typ, dt, m, n, lda, nbytes, block, mind, fro = r
        dtype = np.dtype(np.float32 if dt == 0 else np.float64)
        if typ == OBJ_SAMPLER:
            return RemoteSampler(self, SamplerInfo(oid, name, (m, n), dtype.name, fro, block, mind, nbytes))
        if typ == OBJ_BUFFER:
            return RemoteBuffer(self, oid, name, m)
        return RemoteMatrix(self, oid, name, (m, n), lda, dtype, nbytes, True)

    def check_eval(self, check: RemoteCheck, *, rows: int, tol: float = 0.01, z: float = 2.0, loss_tol: float | None = 0.03,
                   margin: float = 1.25) -> tuple[bool, float, int]:
        req = _CHECK_REQ.pack(check.spread, check.spread_se, check.rel_residual, check.excess, check.excess_se, check.loss_sd, check.shrink, check.splits,
                              check.val_draws, 1 if check.method == "iterative" else 0, 0, tol, z, -1.0 if loss_tol is None else loss_tol, margin, int(rows))
        r = _CHECK_REP.unpack(self._call(OP_CHECK_EVAL, req))
        return bool(r[0]), r[2], r[3]


    def _target(self, b, m: int):
        if isinstance(b, RemoteBuffer):
            if b.length != m:
                raise ValueError(f"the target has {b.length} entries, the matrix {m} rows")
            return b.id, _no_cleanup
        if isinstance(b, np.memmap) and b.filename is not None and b.dtype == np.float64 and b.ndim == 1 and b.flags.c_contiguous:
            key = (*_memmap_location(b), b.shape[0])
            buf = self._buffers.get(key) or self._buffers.setdefault(key, self.map_buffer(b))
            if buf.length != m:
                raise ValueError(f"the target has {buf.length} entries, the matrix {m} rows")
            return buf.id, _no_cleanup
        if isinstance(b, (str, os.PathLike)):
            key = (os.path.realpath(os.fspath(b)), 0, m)
            buf = self._buffers.get(key) or self._buffers.setdefault(key, self.map_buffer(os.fspath(b), length=m))
            return buf.id, _no_cleanup
        arr = np.asarray(b)
        if arr.ndim != 1 or arr.shape[0] != m:
            raise ValueError(f"the target must be a vector of {m} entries")
        buf = self.map_buffer(arr)

        def cleanup() -> None:
            if threading.current_thread() is self._reader:
                self._garbage.append(buf.id)
                return
            with contextlib.suppress(Exception):
                buf.free()

        return buf.id, cleanup


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m qernel.runtime")
    ap.add_argument("command", choices=["serve", "stop", "status", "binary"])
    ap.add_argument("--socket", default=None)
    args, rest = ap.parse_known_args(argv)
    if args.command == "binary":
        print(server_binary())
        return 0
    if args.command == "serve":
        exe = server_binary()
        os.execv(str(exe), [str(exe), "--socket", args.socket or socket_path(), *rest])
    try:
        rt = Runtime(args.socket)
    except RuntimeUnavailable as e:
        print(e, file=sys.stderr)
        return 1
    with rt:
        if args.command == "stop":
            rt.shutdown()
            print("stopped")
            return 0
        st = rt.status()
        for k, v in st.items():
            if k != "list":
                print(f"{k:>16}: {v}")
        for o in st["list"]:
            print(f"  #{o['id']:<4} {o['type']:<8} {o['name'] or '(unnamed)':<16} {o['m']} x {o['n']} {o['dtype']}  {o['bytes'] / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
