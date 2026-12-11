#include "infer/trt_infer.hpp"

#include <cuda_runtime_api.h>

#include <fstream>

#include "utils/cuda_check.hpp"

namespace {

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) fprintf(stderr, "[TRT] %s\n", msg);
    }
};
Logger gLogger;

size_t elementSize(nvinfer1::DataType dtype) {
    using nvinfer1::DataType;
    switch (dtype) {
        case DataType::kFLOAT:
            return 4;
        case DataType::kINT64:
            return 8;
        case DataType::kINT32:
            return 4;
        case DataType::kBF16:
            return 2;
        case DataType::kHALF:
            return 2;
        case DataType::kINT8:
            return 1;
        case DataType::kUINT8:
            return 1;
        case DataType::kBOOL:
            return 1;
        case DataType::kFP8:
            return 1;
        case DataType::kINT4:
            break;
    }
    throw std::runtime_error("Unsupported TensorRT data type: " +
                             std::to_string(static_cast<int>(dtype)));
}

std::string nvinferTypeToString(nvinfer1::DataType dtype) {
    using nvinfer1::DataType;
    switch (dtype) {
        case DataType::kFLOAT:
            return "kFLOAT (32-bit Float)";
        case DataType::kINT64:
            return "kINT64 (64-bit Int)";
        case DataType::kINT32:
            return "kINT32 (32-bit Int)";
        case DataType::kBF16:
            return "kBF16 (16-bit Brain Float)";
        case DataType::kHALF:
            return "kHALF (16-bit Float)";
        case DataType::kINT8:
            return "kINT8 (8-bit Quantized Int)";
        case DataType::kUINT8:
            return "kUINT8 (8-bit Unsigned Int)";
        case DataType::kBOOL:
            return "kBOOL (1-byte Boolean)";
        case DataType::kFP8:
            return "kFP8 (8-bit Float)";
        case DataType::kINT4:
            break;
    }
    throw std::runtime_error("Unsupported TensorRT data type: " +
                             std::to_string(static_cast<int>(dtype)));
}
}  // namespace

TRTInfer::TRTInfer(const std::string& path, bool zero_copy_input, bool use_cuda_graph)
    : zero_copy_input_(zero_copy_input),
      use_cuda_graph_(use_cuda_graph),
      stream_(makeStream(cudaStreamNonBlocking)),
      start_(makeEvent()),
      afterH2D_(makeEvent()),
      afterInfer_(makeEvent()),
      afterD2H_(makeEvent()) {
    if (zero_copy_input_) {
        int device = 0, canMap = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&canMap, cudaDevAttrCanMapHostMemory, device));
        if (!canMap)
            throw std::runtime_error("zero_copy_input requires a GPU that can map host memory");
    }
    loadEngine(path);
    allocateBuffers();
    if (use_cuda_graph_) captureGraph();
}
void TRTInfer::loadEngine(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.good()) {
        throw std::runtime_error("Failed to open engine file: " + path);
    }

    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    if (size == 0) {
        throw std::runtime_error("Engine file is empty: " + path);
    }
    file.seekg(0, std::ios::beg);

    std::vector<char> buf(size);
    if (!file.read(buf.data(), size)) {
        throw std::runtime_error("Failed to read engine file: " + path);
    }

    runtime_.reset(nvinfer1::createInferRuntime(gLogger));
    engine_.reset(runtime_->deserializeCudaEngine(buf.data(), size));
    if (!engine_) {
        throw std::runtime_error("Failed to deserialize engine — check TensorRT version match");
    }
    context_.reset(engine_->createExecutionContext());
}
void TRTInfer::allocateBuffers() {
    const int numIO = engine_->getNbIOTensors();
    tensors_.reserve(numIO);

    for (int i = 0; i < numIO; ++i) {
        TensorBinding tensor;
        TensorInfo& info = tensor.info;
        info.name = engine_->getIOTensorName(i);
        info.is_input =
            (engine_->getTensorIOMode(info.name.c_str()) == nvinfer1::TensorIOMode::kINPUT);
        info.dtype = engine_->getTensorDataType(info.name.c_str());
        nvinfer1::Dims dims = engine_->getTensorShape(info.name.c_str());

        size_t num_tensor_elements = 1;

        for (int d = 0; d < dims.nbDims; d++) {
            if (dims.d[d] < 0)
                throw std::runtime_error("Dynamic shape detected in tensor binding in " +
                                         info.name + " at dimension " + std::to_string(d));
            info.shape.push_back(dims.d[d]);
            num_tensor_elements *= dims.d[d];
        }

        info.bytes = num_tensor_elements * elementSize(info.dtype);
        // Zero-copy: the GPU reads the input straight from pinned host memory for the whole of
        // enqueueV3, not just during a copy. The CPU must not write the next frame until this
        // inference has finished. That holds because we synchronize the stream below before
        // returning, and preprocess_ only runs after infer() returns. Overlapping preprocessing
        // with inference would need two input buffers, alternating between frames.
        if (zero_copy_input_ && info.is_input) {
            tensor.pinned_buffer = makeMappedHostBuffer(info.bytes);
            CUDA_CHECK(cudaHostGetDevicePointer(&tensor.device_ptr, tensor.pinned_buffer.get(), 0));
        } else {
            tensor.device_buffer = makeDeviceBuffer(info.bytes);
            tensor.pinned_buffer = makePinnedHostBuffer(info.bytes);
            tensor.device_ptr = tensor.device_buffer.get();
        }

        if (!context_->setTensorAddress(info.name.c_str(), tensor.device_ptr))
            throw std::runtime_error("setTensorAddress failed for tensor " + info.name);

        if (info.is_input) {
            input_indices_.push_back(tensors_.size());
        } else {
            if (info.dtype != nvinfer1::DataType::kFLOAT) {
                throw std::runtime_error(
                    "TRT Infer currently only supports floating point outputs. Tensor " +
                    info.name + " is of type " + nvinferTypeToString(info.dtype));
            }
            output_indices_.push_back(tensors_.size());

            output_.out_host_buffers.emplace(
                info.name, FloatBufferView{static_cast<const float*>(tensor.pinned_buffer.get()),
                                           info.bytes / sizeof(float)});
        }
        tensors_.push_back(std::move(tensor));
    }

    if (input_indices_.size() != 1) {
        throw std::runtime_error(
            "TRTInfer currently only supports a single input tensor; engine has " +
            std::to_string(input_indices_.size()));
    }
}

// Records the engine's kernels once so infer() can replay them with a single launch instead of
// enqueueV3 launching each kernel. Only enqueueV3 is captured; the copies stay outside the graph.
void TRTInfer::captureGraph() {
    // Warm-up: TensorRT does lazy setup on the first enqueue, and that can't be captured
    if (!context_->enqueueV3(stream_.get())) throw std::runtime_error("warm-up enqueue failed");
    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));

    // ThreadLocal: only this thread is barred from unsafe calls (e.g. cudaMalloc) during capture,
    // so another model allocating on another thread can't invalidate it
    CUDA_CHECK(cudaStreamBeginCapture(stream_.get(), cudaStreamCaptureModeThreadLocal));
    bool ok = context_->enqueueV3(stream_.get());
    cudaGraph_t raw = nullptr;
    // Always end capture before throwing, or the stream stays in capture mode
    cudaError_t end_err = cudaStreamEndCapture(stream_.get(), &raw);
    CudaGraph graph{raw};
    if (!ok) throw std::runtime_error("enqueueV3 failed during graph capture");
    CUDA_CHECK(end_err);

    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph.get(), 0));
    graph_exec_.reset(exec);
}

const InferenceResult& TRTInfer::infer() {
    const TensorBinding& in = tensors_[input_indices_[0]];

    CUDA_CHECK(cudaEventRecord(start_.get(), stream_.get()));

    if (!zero_copy_input_) {
        CUDA_CHECK(cudaMemcpyAsync(in.device_ptr, in.pinned_buffer.get(), in.info.bytes,
                                   cudaMemcpyHostToDevice, stream_.get()));
    }
    CUDA_CHECK(cudaEventRecord(afterH2D_.get(), stream_.get()));

    if (use_cuda_graph_) {
        CUDA_CHECK(cudaGraphLaunch(graph_exec_.get(), stream_.get()));
    } else if (!context_->enqueueV3(stream_.get())) {
        throw std::runtime_error("enqueueV3 failed.");
    }

    CUDA_CHECK(cudaEventRecord(afterInfer_.get(), stream_.get()));

    for (size_t idx : output_indices_) {
        const TensorBinding& out = tensors_[idx];
        CUDA_CHECK(cudaMemcpyAsync(out.pinned_buffer.get(), out.device_ptr, out.info.bytes,
                                   cudaMemcpyDeviceToHost, stream_.get()));
    }
    CUDA_CHECK(cudaEventRecord(afterD2H_.get(), stream_.get()));

    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));  // must sync before reading event times

    CUDA_CHECK(cudaEventElapsedTime(&output_.metrics.h2d_ms, start_.get(), afterH2D_.get()));
    CUDA_CHECK(cudaEventElapsedTime(&output_.metrics.infer_ms, afterH2D_.get(), afterInfer_.get()));
    CUDA_CHECK(cudaEventElapsedTime(&output_.metrics.d2h_ms, afterInfer_.get(), afterD2H_.get()));
    CUDA_CHECK(cudaEventElapsedTime(&output_.metrics.total_ms, start_.get(), afterD2H_.get()));

    return output_;
}

const TensorInfo& TRTInfer::inputTensorInfo() const { return tensors_[input_indices_[0]].info; }

const TensorInfo& TRTInfer::outputTensorInfo(const std::string& name) const {
    for (size_t idx : output_indices_) {
        if (tensors_[idx].info.name == name) {
            return tensors_[idx].info;
        }
    }
    throw std::runtime_error("Tensor of name " + name + " not found.");
}

void* TRTInfer::pinnedInputBuffer() { return tensors_[input_indices_[0]].pinned_buffer.get(); }