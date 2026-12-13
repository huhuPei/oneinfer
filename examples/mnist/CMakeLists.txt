add_executable(mnist_trt
  mnist_process.cc
  trt_main.cc
)

target_compile_features(mnist_trt PRIVATE cxx_std_17)
set_target_properties(mnist_trt PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)

target_include_directories(mnist_trt
  PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(mnist_trt
  PRIVATE
    tensorrt_infer
)
