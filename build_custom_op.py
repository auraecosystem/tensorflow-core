#!/usr/bin/env python3
"""Build the ZeroOut TensorFlow custom operation for the active Python environment."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import tensorflow as tf


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "zero_out_op.cc"
OUTPUT = ROOT / "zero_out.so"


def main() -> int:
    if not SOURCE.is_file():
        raise SystemExit(f"Missing C++ source: {SOURCE}")

    compiler = shlex.split(os.environ.get("CXX", "c++"))
    command = [
        *compiler,
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-O2",
        str(SOURCE),
        "-o",
        str(OUTPUT),
        *tf.sysconfig.get_compile_flags(),
        *tf.sysconfig.get_link_flags(),
    ]

    print("Building TensorFlow custom op:")
    print(shlex.join(command))
    subprocess.run(command, cwd=ROOT, check=True)
    print(f"Built: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
