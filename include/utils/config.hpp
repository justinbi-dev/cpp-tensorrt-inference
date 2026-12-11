#pragma once
#include <filesystem>
#include <string>

/// Settings needed to construct a detector model.
struct ModelConfig {
    std::string engine_path;       ///< Absolute path to TensorRT engine file.
    std::string class_map_path;    ///< Absolute path to class map YAML file.
    float conf_threshold = 0.25f;  ///< Detection confidence threshold, [0, 1].
    bool zero_copy_input =
        true;  ///< If true, TensorRT reads the input directly from mapped pinned
               ///< host memory instead of a device copy: no H2D copy and no device
               ///< input buffer, but the first layer's reads go through the host mapping.
    bool use_cuda_graph = true;  ///< If true, the engine's kernels are captured into a CUDA
                                 ///< graph at startup and replayed with one launch per frame.
};

/// Configuration for a single application run, loaded from a YAML file via
/// loadConfig(). Relative paths in the file are resolved against the config file's directory.
struct AppConfig {
    std::string input_source;      ///< Absolute path to input source.
    bool enable_profiling = true;  ///< If true, displays per-stage timing on the command line.
    ModelConfig model;             ///< Model settings, read from the same top-level YAML keys.
};

/// Loads and validates a detector configuration from a YAML file.
///
/// @param path Path to the YAML config file. Relative paths are resolved against the current
/// working directory.
/// @return Populated, validated AppConfig.
/// @throws std::runtime_error if the file is missing, malformed, fails
///         validation, or references a path that doesn't exist on disk.
AppConfig loadConfig(const std::string& path);

/// Resolves `inputPath` against `baseDir` if it is not already absolute,
/// normalizing the result (e.g. collapsing ".."), and verifies it exists.
///
/// @param baseDir Directory to resolve `inputPath` against, if relative.
/// @param inputPath A relative or absolute filesystem path.
/// @return The resolved, absolute path as a string.
/// @throws std::runtime_error if the input path is empty or the resolved path doesn't exist.
std::string resolvePath(const std::filesystem::path& baseDir, const std::string& inputPath);
