"""Metamorphic-relation interface shared by the nine baselines and the LLM candidates.

An MR is one Python module defining

    NAME: str
    def transform(s0: np.ndarray, rng: np.random.Generator) -> np.ndarray
        # follow-up initial state (4,) from the source initial state s0 (4,)
    def score(src: Trace, fu: Trace) -> float
        # the relation is violated iff score > tau (tau is learned by threshold training)

and optionally FIXED_TAU (a number) to skip threshold training. Trace has states (T+1, 4),
actions (T,), rewards (T,) and length T (see vec_env.Trace).

Baseline MRs are trusted and loaded in-process (load_mr). LLM candidates go through
SandboxedMR: a static check (only numpy and math may be imported, no file/OS/eval access)
and a worker subprocess with a per-call timeout, so a hanging or crashing candidate is
reported as a failure instead of taking the harness down.
"""

import ast
import importlib.util
import multiprocessing as mp
import os
import traceback

import numpy as np

from vec_env import Trace

ALLOWED_IMPORTS = {"numpy", "math"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
                   "getattr", "setattr", "delattr", "breakpoint", "exit", "quit"}
# numpy functions, methods and submodules that read or write files or reach outside numpy. Blocked
# as attribute names and as `from numpy import ...` names, whatever object they are taken from.
FORBIDDEN_ATTRS = {"load", "loadtxt", "genfromtxt", "recfromtxt", "recfromcsv", "fromfile", "fromregex",
                   "save", "savez", "savez_compressed", "savetxt", "tofile", "dump", "dumps", "memmap",
                   "open_memmap", "DataSource", "lib", "ctypeslib", "ctypes", "rec", "testing", "distutils",
                   "f2py", "info", "source", "show_config", "who"}


class MRError(Exception):
    """The MR module is invalid or one of its functions failed."""


def check_source(code: str) -> None:
    """Static checks for untrusted MR code. Raises MRError with the reason."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise MRError(f"syntax: {e}") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [f"{node.module or ''}.{a.name}" for a in node.names]
        else:
            mods = []
        for m in mods:
            parts = m.split(".")
            if parts[0] not in ALLOWED_IMPORTS:
                raise MRError(f"forbidden import: {parts[0]}")
            bad = [p for p in parts[1:] if p in FORBIDDEN_ATTRS or p.startswith("__")]
            if bad:
                raise MRError(f"forbidden import: {m}")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise MRError(f"forbidden name: {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in FORBIDDEN_ATTRS):
            raise MRError(f"forbidden attribute: {node.attr}")
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    missing = {"transform", "score"} - defined
    if missing:
        raise MRError(f"missing function: {sorted(missing)[0]}")


def load_mr(path: str):
    """Import an MR module in-process (for trusted baseline MRs)."""
    spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("transform", "score"):
        if not callable(getattr(module, name, None)):
            raise MRError(f"missing function: {name}")
    return module


def apply_transform(mr, inits: np.ndarray, seeds) -> np.ndarray:
    out = np.empty_like(inits, dtype=np.float64)
    for i, (s0, seed) in enumerate(zip(inits, seeds)):
        s = np.asarray(mr.transform(np.array(s0, dtype=np.float64), np.random.default_rng(seed)), dtype=np.float64)
        if s.shape != (4,) or not np.all(np.isfinite(s)):
            raise MRError(f"transform returned invalid state {s!r}")
        out[i] = s
    return out


def apply_score(mr, src_traces: list[Trace], fu_traces: list[Trace]) -> np.ndarray:
    out = np.empty(len(src_traces))
    for i, (a, b) in enumerate(zip(src_traces, fu_traces)):
        v = float(mr.score(a, b))
        if not np.isfinite(v):
            raise MRError(f"score returned {v}")
        out[i] = v
    return out


def _worker(path, conn):
    try:
        mr = load_mr(path)
        conn.send(("ok", getattr(mr, "NAME", os.path.basename(path)), getattr(mr, "FIXED_TAU", None)))
    except BaseException:  # pylint: disable=broad-except
        conn.send(("err", traceback.format_exc(limit=3)))
        return
    while True:
        msg = conn.recv()
        if msg[0] == "stop":
            return
        try:
            fn = apply_transform if msg[0] == "transform" else apply_score
            conn.send(("ok", fn(mr, *msg[1:])))
        except BaseException:  # pylint: disable=broad-except
            conn.send(("err", traceback.format_exc(limit=3)))


class SandboxedMR:
    """Runs an untrusted MR module in a worker process. Same transform/score batch API as an
    in-process module via apply_transform/apply_score; every call has a timeout.

    `key` is the MR's unique identifier in every result dict (scores, errors, thresholds); pass the
    candidate id. NAME comes from the module and is only descriptive (it may be missing or clash).
    Use as a context manager, or call close(), so the worker process never outlives its use.

    Each call may take `timeout` seconds plus `timeout_per_item` per state or pair in the batch, so
    the limit catches hangs without failing a slow but correct relation on large batches. A worker
    that died or was killed after a timeout turns every later call into an MRError."""

    def __init__(self, path: str, timeout: float = 120.0, load_timeout: float = 60.0, key: str | None = None,
                 timeout_per_item: float = 0.1):
        with open(path, encoding="utf-8") as f:
            check_source(f.read())
        self.timeout = timeout
        self.timeout_per_item = timeout_per_item
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker, args=(path, child), daemon=True)
        self._proc.start()
        status, *rest = self._recv(load_timeout)
        if status != "ok":
            self.close()
            raise MRError(f"load: {rest[0]}")
        self.NAME, self.FIXED_TAU = rest
        self.key = key or path

    def _recv(self, timeout):
        try:
            ready = self._conn.poll(timeout)
            if ready:
                return self._conn.recv()
        except (EOFError, OSError) as e:  # the worker died (crash, killed)
            self.close()
            raise MRError(f"worker process died: {type(e).__name__}") from e
        self.close()
        raise MRError(f"timeout after {timeout:.0f}s")

    def _call(self, n_items, *msg):
        if not self._proc.is_alive():
            raise MRError("worker process is not running (closed, crashed or timed out earlier)")
        try:
            self._conn.send(msg)
        except (BrokenPipeError, OSError) as e:
            self.close()
            raise MRError(f"worker process died: {type(e).__name__}") from e
        status, result = self._recv(self.call_timeout(n_items))
        if status != "ok":
            raise MRError(result)
        return result

    def call_timeout(self, n_items: int) -> float:
        return self.timeout + self.timeout_per_item * n_items

    def transform_batch(self, inits, seeds):
        return self._call(len(inits), "transform", inits, seeds)

    def score_batch(self, src_traces, fu_traces):
        return self._call(len(src_traces), "score", src_traces, fu_traces)

    def close(self):
        """Stop the worker process. Safe to call more than once."""
        proc = getattr(self, "_proc", None)  # absent if __init__ failed before starting it
        if proc is None:
            return
        if proc.is_alive():
            try:
                self._conn.send(("stop",))
            except (BrokenPipeError, OSError):
                pass
            proc.join(1)
            if proc.is_alive():
                proc.kill()
        proc.join(1)  # reap it, so it doesn't linger as a zombie child

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


class TrustedMR:
    """In-process wrapper with the same batch API as SandboxedMR. `key` defaults to NAME, which is
    unique among the nine baselines; give an explicit key for anything else."""

    def __init__(self, path: str, key: str | None = None):
        self.path = path
        self._mr = load_mr(path)
        self.NAME = getattr(self._mr, "NAME", os.path.basename(path))
        self.FIXED_TAU = getattr(self._mr, "FIXED_TAU", None)
        self.key = key or self.NAME

    def transform_batch(self, inits, seeds):
        return apply_transform(self._mr, inits, seeds)

    def score_batch(self, src_traces, fu_traces):
        return apply_score(self._mr, src_traces, fu_traces)

    def close(self):
        pass
