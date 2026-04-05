cmake_minimum_required(VERSION 3.18)
project(HeterogeneousVideoPipeline CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Options for Compilation
option(USE_GPU "Enable CUDA/HIP GPU kernels" OFF)
option(USE_LIBTORCH "Enable deep integration with LibTorch (requires LibTorch)" OFF)

# Find OpenCV
find_package(OpenCV REQUIRED)

include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

# Base C++ Source Files
set(CXX_SOURCES
    src/main.cpp
    src/VideoProcessor.cpp
    src/ImageProcessingCPU.cpp
    src/InferenceEngine.cpp
)

if(USE_GPU)
    enable_language(CUDA)
    find_package(CUDA REQUIRED)
    add_definitions(-DUSE_GPU_KERNELS)
    set(CUDA_SOURCES src/ImageProcessingKernels.cu)
    list(APPEND CXX_SOURCES ${CUDA_SOURCES})
    message(STATUS "Compiling with CUDA/GPU Kernels enabled")
else()
    message(STATUS "GPU kernels disabled (Mac-friendly mode). Using CPU fallback.")
endif()

if(USE_LIBTORCH)
    find_package(Torch REQUIRED)
    add_definitions(-DUSE_LIBTORCH_INFERENCE)
    include_directories(${TORCH_INCLUDE_DIRS})
    message(STATUS "Compiling with LibTorch enabled")
else()
    message(STATUS "LibTorch disabled. Using OpenCV DNN (PyTorch ONNX export) fallback for Mac compatibility.")
endif()

# Executable
add_executable(VideoPipeline ${CXX_SOURCES})

if(USE_GPU)
    set_target_properties(VideoPipeline PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

# Link Libraries
target_link_libraries(VideoPipeline ${OpenCV_LIBS})

if(USE_LIBTORCH)
    target_link_libraries(VideoPipeline ${TORCH_LIBRARIES})
endif()

# Print Summary
message(STATUS "Build target configured: VideoPipeline")
