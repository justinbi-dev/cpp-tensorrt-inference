#pragma once
#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_map>

struct InferenceMetrics {
    float h2d_ms = 0.0f;
    float infer_ms = 0.0f;
    float d2h_ms = 0.0f;
    float total_ms = 0.0f;
};

struct FloatBufferView {
    const float* data = nullptr;
    size_t size = 0;
    const float& operator[](size_t i) const { return data[i]; }
    const float* begin() const { return data; }
    const float* end() const { return data + size; }
};

struct InferenceResult {
    InferenceMetrics metrics;
    std::unordered_map<std::string, FloatBufferView> out_host_buffers;

    FloatBufferView get(const std::string& name) const {
        auto it = out_host_buffers.find(name);
        if (it == out_host_buffers.end())
            throw std::runtime_error("No output tensor named '" + name + "'");
        return it->second;
    }
};