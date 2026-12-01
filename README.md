# tensorflow-core

Experimental TensorFlow custom-operation and kernel work maintained by **Seriki walter Yakub**.

This repository is a collection of TensorFlow C++ custom-op experiments. It is not a fork or a complete reimplementation of the TensorFlow framework. The supported, reproducible entry point currently provided here is the CPU **ZeroOut** custom operation.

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
- `Kernel/`, `Opkernel/`, `core/`, and `tensorflow/` — earlier kernel, GPU, and framework experiments.

## Experimental source status

The historical GPU examples, MLIR/Bazel snippets, Objective-C++ builder, and alternate ZeroOut implementations are retained as experiments. They are not part of the supported CPU build and are not claimed to compile as a complete GPU or TensorFlow framework implementation. In particular, the file named `attri.proto` currently contains a TensorFlow `REGISTER_OP` example rather than a Protocol Buffers schema; it is retained unchanged pending a separate decision about its intended role.

The CI workflow currently verifies only the supported CPU ZeroOut custom operation. GPU support requires a CUDA/ROCm build environment and a separately validated implementation and test suite.

## License

No repository-wide license is currently declared. Do not assume that the experimental files are licensed for redistribution until their provenance and licensing are reviewed.
