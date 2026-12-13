cmake_minimum_required(VERSION 3.10)

# Generate compile_commands.json for IDEs such as VSCode.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project(one_infer LANGUAGES CXX CUDA)

find_package(OpenCV COMPONENTS core imgcodecs imgproc)
find_package(OpenVINO)
find_package(CUDAToolkit)
# import tensort
find_path(TENSORRT_INCLUDE_DIR
  NAMES NvInfer.h NvOnnxParser.h
)
find_library(TENSORRT_LIBRARY
  NAMES nvinfer
)
find_library(TENSORRT_ONNX_PARSER_LIBRARY
  NAMES nvonnxparser
)

if (TENSORRT_INCLUDE_DIR AND 
    TENSORRT_LIBRARY AND 
    TENSORRT_ONNX_PARSER_LIBRARY)
  message(STATUS "TensorRT Found.")
endif()

if (CUDAToolkit_FOUND)
  message(STATUS "Cuda Found.")
endif()

if (OpenVINO_FOUND)
  message(STATUS "OpenVINO Found.")
endif()

if (OpenCV_FOUND)
  message(STATUS "OpenCV Found.")
endif()

set(runtime_SRCS
  ${CMAKE_SOURCE_DIR}/runtime/buffer.cc
)
set(runtime_cuda_SRCS
  ${CMAKE_SOURCE_DIR}/runtime/cuda/cuda_buffer.cc
)
set(util_SRCS
  ${CMAKE_SOURCE_DIR}/util/logger.cc
)

set(EXECUTABLE_OUTPUT_PATH ${PROJECT_BINARY_DIR}/bin)
set(LIBRARY_OUTPUT_PATH ${PROJECT_BINARY_DIR}/lib)

add_subdirectory(backend)
add_subdirectory(examples)
