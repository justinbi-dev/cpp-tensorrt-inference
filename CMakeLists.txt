cmake_minimum_required(VERSION 3.17)
# No .cu sources yet: add CUDA to LANGUAGES when the preprocessing kernel lands.
project(orin_detector LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenCV REQUIRED)
find_package(CUDAToolkit REQUIRED)

# TensorRT isn't always found via a CMake config on Jetson — point at it directly.
set(TENSORRT_INCLUDE_DIR /usr/include/aarch64-linux-gnu)
set(TENSORRT_LIB_DIR /usr/lib/aarch64-linux-gnu)

add_library(detector_core
    src/infer/trt_infer.cpp
    src/utils/config.cpp
    src/utils/class_names.cpp
    src/models/performance_metrics.cpp
    src/models/rfdetr_model.cpp
)

target_include_directories(detector_core PUBLIC
    include
    ${OpenCV_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIR}
)
target_link_directories(detector_core PUBLIC ${TENSORRT_LIB_DIR})

target_link_libraries(detector_core PUBLIC
    ${OpenCV_LIBS}
    CUDA::cudart
    nvinfer
    yaml-cpp
)

target_compile_options(detector_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

add_executable(orin_detector src/main.cpp)
target_link_libraries(orin_detector PRIVATE detector_core)

add_executable(orin_benchmark benchmark/benchmark.cpp)
target_link_libraries(orin_benchmark PRIVATE detector_core)
