# TensorFlow Core API architecture

## 1. Purpose and scope

This repository is an implementation and experimentation workspace for low-level TensorFlow Core APIs, custom operations, and device kernels.

It is not a TensorFlow source mirror, a fork, or a replacement implementation of TensorFlow. It consumes the TensorFlow runtime and development headers available in the active Python environment. Repository-owned code defines experiments and extensions on top of that runtime.

The design goal is to build from small, testable primitives toward reusable computation components while keeping the supported surface explicit.

## 2. Core API domains

| Domain | TensorFlow capability | How this repository treats it |
| --- | --- | --- |
| Data structures | `tf.Tensor`, `tf.Variable`, `tf.TensorArray` | Native runtime abstractions; custom data structures only when an extension requires them |
| Primitive operations | Shape, slicing, concatenation, bitwise operations | Native runtime operations; custom op definitions are maintained locally |
| Numerical computation | `tf.math`, `tf.linalg`, `tf.random` | Native runtime APIs; custom numerical kernels may be added with independent correctness tests |
| Functional execution | `tf.function`, `tf.GradientTape` | Native tracing and differentiation; custom ops must define gradient behavior when differentiability is required |
| Device execution | CPU and GPU kernels, device placement, streams | Local CPU and CUDA ZeroOut kernels provide the first device-specific example |
| Distribution | DTensor and distribution strategies | Not implemented as a repository subsystem |
| Export | SavedModel | Native TensorFlow serialization; no custom export format is currently defined |
| Workflow tooling | Build scripts, tests, CI, diagnostics | Repository-owned tooling and validation |

The table describes the architectural domains and the relationship to the TensorFlow runtime. It does not claim that every listed TensorFlow API is implemented by this repository.

## 3. Repository architecture

### 3.1 Operation contract

An operation defines its public contract:

- operation name;
- input and output tensors;
- supported dtypes and attributes;
- shape-inference behavior;
- documented semantic guarantees.

The canonical `ZeroOut` operation accepts one `int32` tensor and returns a tensor of identical shape. In flattened row-major order, element zero is preserved and every subsequent element is set to zero. Empty tensors and scalars are valid inputs.

### 3.2 Kernel implementations

A kernel implements the operation contract for a device.

- CPU: `zero_out_op.cc`
- CUDA GPU: `zero_out_op_gpu.cu.cc`

The CPU and GPU implementations must remain semantically equivalent. Device-specific optimizations must not change dtype, shape, empty-input behavior, or element ordering.

### 3.3 Runtime integration

TensorFlow owns tensor allocation, operation dispatch, device placement, and runtime scheduling. The local GPU kernel uses the TensorFlow execution context and its CUDA stream; it must not create an independent stream or bypass TensorFlow's allocator.

### 3.4 Build and validation

- `build_custom_op.py` builds the CPU shared library.
- `build_gpu_custom_op.py` builds the CPU and CUDA objects into a GPU-capable shared library.
- `tests/test_zero_out.py` validates CPU semantics.
- `tests/test_zero_out_gpu.py` validates values and confirms actual GPU placement.
- `.github/workflows/zero-out-cpu.yml` is the default automated CPU validation.
- `.github/workflows/zero-out-gpu.yml` is a manual hardware validation workflow.

A GPU test that silently falls back to CPU is not a passing GPU test. The GPU suite therefore checks the resulting device and supports `REQUIRE_GPU=1` for hardware CI.

## 4. Current implementation status

| Capability | Status | Evidence in this repository |
| --- | --- | --- |
| Custom op registration and shape inference | Implemented for ZeroOut | `zero_out_op.cc` |
| CPU kernel | Implemented | `zero_out_op.cc` |
| CUDA GPU kernel | Implemented in source | `zero_out_op_gpu.cu.cc` |
| CPU build and correctness tests | Automated | CPU workflow and `tests/test_zero_out.py` |
| CUDA build and runtime tests | Hardware validation pending until GPU workflow passes | GPU workflow and `tests/test_zero_out_gpu.py` |
| General-purpose tensor/numerical API reimplementation | Out of scope | Use the TensorFlow runtime |
| Distributed execution subsystem | Not implemented | Future decision required |
| Custom SavedModel/export layer | Not implemented | Use native TensorFlow export |

## 5. Design invariants

1. **Runtime compatibility:** use TensorFlow's public C++ extension interfaces and the active runtime's compile/link flags.
2. **Semantic parity:** CPU and GPU kernels implement the same operation contract.
3. **Shape preservation:** outputs retain the input shape unless an operation explicitly documents otherwise.
4. **Safe empty handling:** kernels must not dereference empty buffers or launch invalid zero-sized grids.
5. **Explicit device validation:** GPU tests must prove that execution occurred on a GPU.
6. **No silent capability claims:** source code, successful compilation, and hardware execution are separate validation states.
7. **No framework duplication:** use TensorFlow's native tensor, math, differentiation, distribution, and serialization APIs unless a concrete extension requirement justifies local code.
8. **Experimental isolation:** historical examples remain marked experimental until they have independent builds, tests, and documented ownership.

## 6. Staged development plan

### Stage 1 — Establish the extension foundation

- Keep the CPU ZeroOut implementation as the baseline.
- Maintain operation-contract and edge-case tests.
- Keep the CUDA implementation isolated behind its dedicated build.
- Require CPU CI for every change and GPU hardware CI before claiming validated GPU execution.

### Stage 2 — Organize reusable kernel components

- Define a consistent local layout for operation definitions, kernel implementations, build helpers, and tests.
- Extract shared helpers only when at least two supported operations need them.
- Specify supported dtype, shape, device, and error behavior for every operation.
- Add operation-specific tests before introducing optimizations.

### Stage 3 — Add numerical and tensor extensions selectively

- Identify a concrete operation missing from the required TensorFlow workflow.
- Define its contract and shape inference first.
- Implement a CPU reference kernel.
- Add device kernels only when the operation and hardware test environment justify them.
- Add gradient registration/tests when differentiability is part of the contract.

### Stage 4 — Add workflow and runtime tooling

- Add reproducible build diagnostics and environment checks.
- Separate compile-time, unit-test, device-test, and performance results.
- Add benchmarks only after correctness is established.
- Keep distribution and serialization work as separate proposals with explicit requirements.

## 7. Completion criteria for a new operation

A new operation is ready for supported use only when it has:

- a documented contract and shape function;
- a reference implementation;
- tests for normal, boundary, empty, and invalid inputs as applicable;
- dtype and shape assertions;
- CPU build and test coverage;
- device-specific tests for each claimed accelerator;
- gradient behavior and tests if gradients are promised;
- build and usage instructions;
- an explicit status statement distinguishing implemented, compiled, and hardware-validated behavior.

## 8. Non-goals

This repository does not aim to:

- reproduce the entire TensorFlow framework;
- copy or mirror external TensorFlow source trees;
- reimplement Keras or other high-level APIs without a concrete need;
- claim DTensor, distributed training, or SavedModel extensions that are not present;
- treat illustrative or historical snippets as production kernels.
