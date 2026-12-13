add_executable(resnet50_ov
  resnet_process.cc
  ov_main.cc
)

target_compile_features(resnet50_ov PRIVATE cxx_std_17)
set_target_properties(resnet50_ov PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)

target_include_directories(resnet50_ov
  PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(resnet50_ov
  PRIVATE
    openvino_infer
)
