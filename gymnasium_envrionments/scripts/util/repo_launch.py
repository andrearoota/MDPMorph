"""Run the CLI entry points from the repo root, which the train loops' ./Metamorphic/... paths need."""

import contextlib
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


@contextlib.contextmanager
def cwd(path):
    """Run a block with `path` as the working directory, then restore the previous one.
    (contextlib.chdir needs Python 3.11; the project uses 3.10.)"""
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def absolute_data_path(args: list[str]) -> list[str]:
    """Copy of `args` with --data_path made absolute relative to the launch directory, so it still
    points to the same place after changing to the repo root."""
    args = list(args)
    for i, arg in enumerate(args):
        if arg == "--data_path" and i + 1 < len(args):
            args[i + 1] = os.path.abspath(args[i + 1])
        elif arg.startswith("--data_path="):
            args[i] = "--data_path=" + os.path.abspath(arg.split("=", 1)[1])
    return args
