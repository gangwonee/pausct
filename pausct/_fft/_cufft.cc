#include <cuda_runtime_api.h>
#include <cufft.h>
#include <xla/ffi/api/ffi.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace ffi = xla::ffi;

struct Plan {
    cufftHandle handle = 0;
    size_t workspace_bytes = 0;
    int device;
    explicit Plan(int device) : device(device) {}
    ~Plan() {
        if (handle) {
            int previous_device;
            if (cudaGetDevice(&previous_device) == cudaSuccess &&
                cudaSetDevice(device) == cudaSuccess) {
                cufftDestroy(handle);
                cudaSetDevice(previous_device);
            }
        }
    }
};

struct Plans {
    static ffi::TypeId id;
    std::mutex mutex;
    std::map<std::pair<int, cudaStream_t>, std::unique_ptr<Plan>> cache;
};
ffi::TypeId Plans::id;

ffi::ErrorOr<std::unique_ptr<Plans>> create_plans(int64_t rank) {
    return std::make_unique<Plans>();
}

ffi::Error execute_fft(cudaStream_t stream, Plans* plans, ffi::ScratchAllocator& allocator,
                       ffi::AnyBuffer input, ffi::Result<ffi::AnyBuffer> output,
                       int64_t rank, bool inverse) {
    int device;
    auto error = cudaGetDevice(&device);
    if (error != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(error));

    std::lock_guard<std::mutex> lock(plans->mutex);
    auto& plan = plans->cache[{device, stream}];
    if (!plan) {
        auto new_plan = std::make_unique<Plan>(device);
        auto real_shape = inverse ? output->dimensions() : input.dimensions();
        long long fft_shape[3], input_shape[3], output_shape[3];
        long long input_size = 1, output_size = 1;
        for (int axis = 0; axis < rank; ++axis) {
            auto length = real_shape[real_shape.size() - rank + axis];
            fft_shape[axis] = length;
            input_shape[axis] = length;
            output_shape[axis] = length;
            if (axis == rank-1) {
                if (inverse) input_shape[axis] = length/2+1;
                else output_shape[axis] = length/2+1;
            }
            input_size *= input_shape[axis];
            output_size *= output_shape[axis];
        }
        auto status = cufftCreate(&new_plan->handle);
        if (status == CUFFT_SUCCESS) status = cufftSetAutoAllocation(new_plan->handle, 0);
        if (status == CUFFT_SUCCESS)
            status = cufftMakePlanMany64(new_plan->handle, rank, fft_shape,
                                         input_shape, 1, input_size,
                                         output_shape, 1, output_size,
                                         inverse ? CUFFT_C2R : CUFFT_R2C,
                                         input.element_count()/input_size,
                                         &new_plan->workspace_bytes);
        if (status == CUFFT_SUCCESS) status = cufftSetStream(new_plan->handle, stream);
        if (status != CUFFT_SUCCESS)
            return ffi::Error::Internal("cuFFT plan failed: " + std::to_string(status));
        plan = std::move(new_plan);
    }

    auto workspace = allocator.Allocate(plan->workspace_bytes);
    if (!workspace) return ffi::Error::Internal("cuFFT work area allocation failed");
    auto status = cufftSetWorkArea(plan->handle, *workspace);
    if (status != CUFFT_SUCCESS)
        return ffi::Error::Internal("cuFFT work area failed: " + std::to_string(status));
    if (inverse)
        status = cufftExecC2R(plan->handle, static_cast<cufftComplex*>(input.untyped_data()),
                              static_cast<cufftReal*>(output->untyped_data()));
    else
        status = cufftExecR2C(plan->handle, static_cast<cufftReal*>(input.untyped_data()),
                              static_cast<cufftComplex*>(output->untyped_data()));
    if (status != CUFFT_SUCCESS)
        return ffi::Error::Internal("cuFFT execution failed: " + std::to_string(status));
    return ffi::Error::Success();
}

ffi::Error rfft(cudaStream_t stream, Plans* plans, ffi::ScratchAllocator allocator,
                ffi::AnyBuffer input, ffi::Result<ffi::AnyBuffer> output, int64_t rank) {
    return execute_fft(stream, plans, allocator, input, output, rank, false);
}

ffi::Error irfft(cudaStream_t stream, Plans* plans, ffi::ScratchAllocator allocator,
                 ffi::AnyBuffer input, ffi::Result<ffi::AnyBuffer> output,
                 ffi::Result<ffi::AnyBuffer> scratch, int64_t rank) {
    return execute_fft(stream, plans, allocator, input, output, rank, true);
}

extern "C" XLA_FFI_Error* pausct_fft_create(XLA_FFI_CallFrame* frame) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    if (Plans::id.type_id == 0) {
        auto error = ffi::Ffi::RegisterTypeId(frame->api, "pausct_fft_plans", &Plans::id);
        if (error) return error;
    }
    static auto handler = ffi::Ffi::BindInstantiate().Attr<int64_t>("rank").To(create_plans);
    return handler->Call(frame);
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(pausct_rfft, rfft,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Ctx<ffi::State<Plans>>()
        .Ctx<ffi::ScratchAllocator>()
        .Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Attr<int64_t>("rank"));
XLA_FFI_DEFINE_HANDLER_SYMBOL(pausct_irfft, irfft,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Ctx<ffi::State<Plans>>()
        .Ctx<ffi::ScratchAllocator>()
        .Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Attr<int64_t>("rank"));
