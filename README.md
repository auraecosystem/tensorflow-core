# tensorflow-core

Experimental TensorFlow Core API, custom-operation, and kernel work maintained by **Seriki walter Yakub**.

This repository explores TensorFlow's low-level Core APIs as a foundation for custom operations, device kernels, and extensible computation workflows. It is **not** a fork or a complete reimplementation of the TensorFlow framework. TensorFlow remains the execution/runtime dependency; this repository contains its own examples, extensions, build tooling, tests, and architectural notes.

The reproducible **ZeroOut** operation is the current reference implementation. It has a CPU kernel and a separately built CUDA GPU kernel. CPU support is covered by the default CI workflow. GPU execution requires a compatible CUDA toolchain and GPU runner.

## TensorFlow Core API architecture

The repository's intended organization follows the responsibilities exposed by the low-level Core APIs:

| Layer | Responsibility | Current repository status |
| --- | --- | --- |
| Tensor and data model | Tensor shapes, dtypes, buffers, variables, and tensor collections | Uses TensorFlow's native types; no replacement data model |
| Operation interface | Operation registration, inputs, outputs, attributes, and shape inference | Implemented for the `ZeroOut` reference op |
| Kernel execution | CPU implementations and device-specific execution | CPU and CUDA implementations exist for `ZeroOut` |
| Numerical and functional APIs | Tensor math, linear algebra, random operations, graph functions, and automatic differentiation | Native APIs demonstrated in a repository-owned training example |
| Runtime and distribution | Device placement, execution streams, and distributed execution | CUDA stream integration is present in the GPU op; distributed execution is not implemented here |
| Build, validation, and tooling | Reproducible builds, correctness tests, and CI | CPU build/test workflow exists; GPU validation is opt-in |

The distinction matters: APIs such as `tf.Tensor`, `tf.Variable`, `tf.TensorArray`, `tf.math`, `tf.linalg`, `tf.function`, `tf.GradientTape`, DTensor, and SavedModel are capabilities of TensorFlow. Their presence in the architecture map does not mean this repository reimplements them.

## Executable Core API example

`examples/core_api_linear_regression.py` demonstrates how the native Core APIs compose in a small training workflow: tensors and linear algebra for model computation, `tf.Variable` for trainable state, `tf.GradientTape` for differentiation, `tf.function` for graph execution, and stateless random operations for reproducible data generation. It is an educational reference, not a replacement for Keras or TensorFlow's training APIs.

Run the example and its focused tests after installing `requirements-dev.txt`:

```sh
python examples/core_api_linear_regression.py
python -m pytest -q tests/test_core_api_linear_regression.py
```

Read the repository's [Core API architecture guide](docs/core-api-architecture.md) for the component map, current implementation boundaries, and staged development plan.

## ZeroOut reference operation

ZeroOut accepts an `int32` tensor and returns a tensor with the same shape. It preserves the first element in flattened row-major order and sets every remaining element to zero.

Input:

```python
[[1, 2],
 [3, 4]]
```

Output:

```python
[[1, 0],
 [0, 0]]
```

Empty tensors are supported. A scalar is treated as a one-element tensor.

### CPU build and test

Requirements: Linux, Python 3.11, a C++ compiler (GCC or Clang), TensorFlow CPU 2.16.1, and the packages in `requirements-dev.txt`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python build_custom_op.py
python -m pytest -q
```

The build script obtains compiler and linker flags from the TensorFlow installation active in the Python environment. It writes `zero_out.so` in the repository root; generated binaries are ignored by Git.

### Use the CPU operation

```python
import tensorflow as tf

zero_out = tf.load_op_library("./zero_out.so")
result = zero_out.zero_out(
    tf.constant([[1, 2], [3, 4]], dtype=tf.int32)
)
print(result.numpy())
```

## CUDA GPU build and test

Requirements: Linux, Python 3.11, CUDA-enabled TensorFlow 2.16.1, NVIDIA CUDA Toolkit with `nvcc`, a compatible NVIDIA driver, and a CUDA-capable GPU for execution tests. Do not install `tensorflow-cpu` into the same environment as the CUDA-enabled TensorFlow package.

```sh
python -m pip install -r requirements-gpu.txt
nvcc --version
python build_gpu_custom_op.py
REQUIRE_GPU=1 python -m pytest -q tests/test_zero_out_gpu.py
```

The build creates `zero_out_gpu.so`, containing the CPU and GPU registrations. The GPU test checks result values, shape, dtype, and actual GPU placement so a silent CPU fallback cannot pass. Empty tensors return a correctly shaped output without launching a zero-sized CUDA grid.

The GPU workflow is manually dispatched and requires a trusted self-hosted runner labeled `self-hosted`, `linux`, `x64`, `gpu`, and `cuda`. Until that workflow completes successfully on compatible hardware, CUDA support is implemented in source but is not considered hardware-validated.

## Repository layout

- `zero_out_op.cc` — canonical CPU op registration, shape inference, and kernel.
- `zero_out_op_gpu.cu.cc` — CUDA kernel and `DEVICE_GPU` registration for ZeroOut.
- `build_custom_op.py` / `build_gpu_custom_op.py` — CPU and CUDA shared-library build scripts.
- `examples/` — executable examples using native TensorFlow Core APIs.
- `tests/` — CPU correctness, GPU placement/correctness, and Core API workflow tests.
- `.github/workflows/` — CPU CI and manually dispatched GPU validation.
- `docs/core-api-architecture.md` — architecture map, implementation status, and staged roadmap.
- `site/en/guide/core/index.mdown` — repository-local Core API guide.
- `Kernel/`, `Opkernel/`, `core/`, and `tensorflow/` — retained historical experiments; not part of the supported ZeroOut build.

## Experimental source status

Historical GPU examples, MLIR/Bazel snippets, Objective-C++ builder code, and alternate ZeroOut implementations are retained as experiments. They are not part of the supported CPU or CUDA ZeroOut builds. The file named `attri.proto` currently contains a TensorFlow `REGISTER_OP` example rather than a Protocol Buffers schema; it remains unchanged pending a separate decision about its intended role.

## License

No repository-wide license is currently declared. Do not assume experimental files are licensed for redistribution until their provenance and licensing are reviewed.
