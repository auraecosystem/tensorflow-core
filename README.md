# tensorflow-core

Experimental TensorFlow custom-operation and kernel work maintained by **Seriki walter Yakub**.

This repository is a collection of TensorFlow C++ custom-op experiments. It is not a fork or a complete reimplementation of the TensorFlow framework. The reproducible **ZeroOut** operation has a CPU implementation and an opt-in CUDA GPU implementation. CPU support is covered by the default CI workflow; GPU execution requires a CUDA-capable runner.

## ZeroOut CPU custom operation

ZeroOut accepts an `int32` tensor and returns a tensor with the same shape. It preserves the first element in flattened row-major order and sets every remaining element to zero.

For example:

```python
[[1, 2],
 [3, 4]]
```

returns:

```python
[[1, 0],
 [0, 0]]
```

Empty tensors are supported. A scalar is treated as a one-element tensor.

### Requirements

- Linux with a C++ compiler (GCC or Clang)
- Python 3.11
- TensorFlow CPU 2.16.1 (the version pinned for CI)
- Python packages listed in `requirements-dev.txt`

### Build and test

From the repository root:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python build_custom_op.py
python -m pytest -q
```

The build script obtains the compiler and linker flags from the TensorFlow installation active in the current Python environment. It writes `zero_out.so` in the repository root; this generated binary is intentionally ignored by Git.

### Use the operation

After building:

```python
import tensorflow as tf

zero_out = tf.load_op_library("./zero_out.so")
result = zero_out.zero_out(tf.constant([[1, 2], [3, 4]], dtype=tf.int32))
print(result.numpy())
```

## Repository layout

- `zero_out_op.cc` — canonical CPU op registration, shape inference, and kernel.
- `build_custom_op.py` — builds the shared library against the active TensorFlow installation.
- `tests/test_zero_out.py` — pytest coverage for vectors, matrices, empty tensors, scalars, shape, and dtype.
- `.github/workflows/zero-out-cpu.yml` — CI build and test workflow.
- `zero_out_op_gpu.cu.cc` — CUDA kernel and `DEVICE_GPU` registration for ZeroOut.
- `build_gpu_custom_op.py` — builds the CPU and CUDA kernels into `zero_out_gpu.so`.
- `tests/test_zero_out_gpu.py` — GPU placement and correctness tests.
- `requirements-gpu.txt` — CUDA-enabled TensorFlow test dependencies.
- `.github/workflows/zero-out-gpu.yml` — manually dispatched GPU validation workflow; requires a self-hosted runner labeled `gpu` and `cuda`.
- `Kernel/`, `Opkernel/`, `core/`, and `tensorflow/` — earlier kernel and framework experiments.

## Experimental source status

The historical GPU examples, MLIR/Bazel snippets, Objective-C++ builder, and alternate ZeroOut implementations are retained as experiments. They are not part of the supported CPU or CUDA ZeroOut builds. In particular, the file named `attri.proto` currently contains a TensorFlow `REGISTER_OP` example rather than a Protocol Buffers schema; it is retained unchanged pending a separate decision about its intended role.

### Build and test the CUDA implementation

Requirements: Linux, Python 3.11, a CUDA-enabled TensorFlow 2.16.1 installation, NVIDIA CUDA Toolkit with `nvcc`, a compatible NVIDIA driver, and a CUDA-capable GPU for execution tests. The GPU dependency file installs the CUDA-enabled `tensorflow` distribution; do not install `tensorflow-cpu` into the same environment.

```sh
python -m pip install -r requirements-gpu.txt
nvcc --version
python build_gpu_custom_op.py
REQUIRE_GPU=1 python -m pytest -q tests/test_zero_out_gpu.py
```

The build creates `zero_out_gpu.so`, which contains both CPU and GPU registrations. The CUDA kernel launches only for non-empty tensors; empty tensors return an allocated output with the same shape without launching a zero-sized grid. The GPU test asserts that the result is actually placed on a GPU, preventing silent CPU fallback from passing.

The GPU workflow is manually dispatched and uses a self-hosted runner labeled `self-hosted`, `linux`, `x64`, `gpu`, and `cuda`. The default CI continues to validate the CPU build independently. Until the GPU workflow has completed successfully on a compatible runner, CUDA execution should be treated as implemented but not yet hardware-validated.

## License

No repository-wide license is currently declared. Do not assume that the experimental files are licensed for redistribution until their provenance and licensing are reviewed.
