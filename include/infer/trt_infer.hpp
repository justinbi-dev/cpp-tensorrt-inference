#pragma once
#include <NvInfer.h>

#include <memory>
#include <opencv2/opencv.hpp>
#include <vector>

#include "infer/inference_result.hpp"
#include "utils/cuda_raii.hpp"

struct TensorInfo {
    std::string name;
    bool is_input;
    std::vector<int64_t> shape;
    nvinfer1::DataType dtype;
    size_t bytes;
};

class TRTInfer {
public:
    TRTInfer(const std::string& path, bool zero_copy_input);
    TRTInfer(const TRTInfer&) = delete;
    TRTInfer& operator=(const TRTInfer&) = delete;
    TRTInfer(TRTInfer&&) = default;
    // would destroy this object's old runtime before its engine and context
    TRTInfer& operator=(TRTInfer&&) = delete;

    // InferenceResult is only valid until the next infer() call
    const InferenceResult& infer();
    const TensorInfo& inputTensorInfo() const;
    const TensorInfo& outputTensorInfo(const std::string& name) const;
    void* pinnedInputBuffer();

private:
    void loadEngine(const std::string& path);
    void allocateBuffers();

    struct TensorBinding {
        TensorInfo info;
        DeviceBuffer device_buffer;
        PinnedHostBuffer pinned_buffer;
        void* device_ptr = nullptr;
    };

    bool zero_copy_input_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    std::vector<TensorBinding> tensors_;
    std::vector<size_t> input_indices_;
    std::vector<size_t> output_indices_;

    InferenceResult output_;
    CudaStream stream_;
    CudaEvent start_, afterH2D_, afterInfer_, afterD2H_;
};