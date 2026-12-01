#if GOOGLE_CUDA

#define EIGEN_USE_GPU

#include <algorithm>
#include <cstdint>

#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/util/gpu_kernel_helper.h"

namespace tensorflow {
namespace {

__global__ void ZeroOutGpuKernel(const int32* input, int32* output,
                                 int64_t element_count) {
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(blockDim.x) * gridDim.x;

  for (int64_t index = first; index < element_count; index += stride) {
    output[index] = (index == 0) ? input[0] : 0;
  }
}

class ZeroOutGpuOp final : public OpKernel {
 public:
  explicit ZeroOutGpuOp(OpKernelConstruction* context) : OpKernel(context) {}

  void Compute(OpKernelContext* context) override {
    const Tensor& input = context->input(0);
    Tensor* output = nullptr;
    OP_REQUIRES_OK(context,
                   context->allocate_output(0, input.shape(), &output));

    const int64_t element_count = input.NumElements();
    if (element_count == 0) {
      return;
    }

    constexpr int threads_per_block = 256;
    constexpr int max_blocks = 1024;
    const int blocks = static_cast<int>(std::min<int64_t>(
        (element_count + threads_per_block - 1) / threads_per_block,
        max_blocks));

    auto* stream = context->eigen_device<Eigen::GpuDevice>().stream();
    OP_REQUIRES(context, stream != nullptr,
                errors::Internal("ZeroOut GPU received a null CUDA stream."));

    OP_REQUIRES_OK(
        context,
        GpuLaunchKernel(ZeroOutGpuKernel, blocks, threads_per_block, 0, stream,
                        input.flat<int32>().data(),
                        output->flat<int32>().data(), element_count));
  }
};

REGISTER_KERNEL_BUILDER(Name("ZeroOut").Device(DEVICE_GPU), ZeroOutGpuOp);

}  // namespace
}  // namespace tensorflow

#endif  // GOOGLE_CUDA
