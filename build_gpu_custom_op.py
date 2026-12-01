#!/usr/bin/env python3
"""Build ZeroOut with its CPU and CUDA GPU kernels.

Requires a CUDA-enabled TensorFlow installation and NVIDIA's nvcc compiler.
The produced shared object is zero_out_gpu.so.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import tensorflow as tf


ROOT = Path(__file__).resolve().parent
CPU_SOURCE = ROOT / "zero_out_op.cc"
GPU_SOURCE = ROOT / "zero_out_op_gpu.cu.cc"
OUTPUT = ROOT / "zero_out_gpu.so"


def run(command: list[str]) -> None:
    print("+", shlex.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    for source in (CPU_SOURCE, GPU_SOURCE):
        if not source.is_file():
            raise SystemExit(f"Missing source file: {source}")

    nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
    if not nvcc:
        raise SystemExit(
            "nvcc was not found. Install the NVIDIA CUDA Toolkit and ensure "
            "nvcc is on PATH, or set NVCC to its executable path."
        )

    cxx = shlex.split(os.environ.get("CXX", "c++"))
    nvcc_command = shlex.split(nvcc)
    compile_flags = tf.sysconfig.get_compile_flags()
    link_flags = tf.sysconfig.get_link_flags()
    cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    cuda_lib_dirs = [cuda_home / "lib64"]
    pip_cuda_lib = Path(tf.__file__).resolve().parent.parent / "nvidia" / "cuda_runtime" / "lib"
    if pip_cuda_lib.is_dir():
        cuda_lib_dirs.append(pip_cuda_lib)
    cuda_link_flags = [
        flag
        for lib_dir in cuda_lib_dirs
        if lib_dir.is_dir()
        for flag in (f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}")
    ]

    cpu_object = ROOT / "zero_out_op_cpu.o"
    gpu_object = ROOT / "zero_out_op_gpu.o"

    run(
        [
            *cxx,
            "-std=c++17",
            "-fPIC",
            "-c",
            str(CPU_SOURCE),
            "-o",
            str(cpu_object),
            *compile_flags,
        ]
    )

    run(
        [
            *nvcc_command,
            "-std=c++17",
            "-DGOOGLE_CUDA=1",
            "-x",
            "cu",
            "-Xcompiler",
            "-fPIC",
            "-c",
            str(GPU_SOURCE),
            "-o",
            str(gpu_object),
            *compile_flags,
        ]
    )

    run(
        [
            *cxx,
            "-shared",
            str(cpu_object),
            str(gpu_object),
            "-o",
            str(OUTPUT),
            *link_flags,
            *cuda_link_flags,
            "-lcudart",
        ]
    )

    print(f"Built CUDA custom op: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
