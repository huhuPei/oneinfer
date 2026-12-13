add_library(tensorrt_infer STATIC
  ${runtime_cuda_SRCS}
  ${util_SRCS}
  trt_infersession.cc
)

target_compile_features(tensorrt_infer PUBLIC cxx_std_17)
set_target_properties(tensorrt_infer PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)

# link tensorRT and cuda 
target_include_directories(tensorrt_infer
  PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(tensorrt_infer
  PRIVATE
    CUDA::cudart
  PRIVATE
    ${TENSORRT_LIBRARY}
    ${TENSORRT_ONNX_PARSER_LIBRARY}
)
