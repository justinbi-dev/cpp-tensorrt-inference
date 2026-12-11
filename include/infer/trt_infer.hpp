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
    TRTInfer(const std::string& path, bool zero_copy_input, bool use_cuda_graph);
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
    void captureGraph();

    struct TensorBinding {
        TensorInfo info;
        DeviceBuffer device_buffer;
        PinnedHostBuffer pinned_buffer;
        void* device_ptr = nullptr;
    };

    bool zero_copy_input_;
    bool use_cuda_graph_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    std::vector<TensorBinding> tensors_;
    std::vector<size_t> input_indices_;
    std::vector<size_t> output_indices_;

    InferenceResult output_;
    // Holds the tensor addresses from capture time, so tensors_ must not be reallocated
    // after captureGraph(). Declared after context_ and tensors_ so it's destroyed first.
    CudaGraphExec graph_exec_;
    CudaStream stream_;
    CudaEvent start_, afterH2D_, afterInfer_, afterD2H_;
};