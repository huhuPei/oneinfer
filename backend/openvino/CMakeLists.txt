add_library(openvino_infer STATIC
  ${util_SRCS}
  ov_infersession.cc
)

target_compile_features(openvino_infer PUBLIC cxx_std_17)
set_target_properties(openvino_infer PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)

# link openvino
target_include_directories(openvino_infer
  PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(openvino_infer
  PRIVATE
    openvino::runtime
)
