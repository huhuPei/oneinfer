set(YOLO_INCLUDE_DIRS
  ${CMAKE_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)

add_executable(yolov5_trt 
  yolo_process.cc
  trt_yolov5_main.cc
)

target_compile_features(yolov5_trt PRIVATE cxx_std_17)
set_target_properties(yolov5_trt PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

target_link_libraries(yolov5_trt
  PRIVATE
    tensorrt_infer
    ${OpenCV_LIBS}
)
target_include_directories(yolov5_trt
  PRIVATE
    ${YOLO_INCLUDE_DIRS}
)

include(CTest)
if(BUILD_TESTING)
    add_executable(prepostprocess_test
      yolo_process.cc 
      preprocess_postprocess_test.cc
    )
    target_compile_features(prepostprocess_test PRIVATE cxx_std_17)
    set_target_properties(prepostprocess_test PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_include_directories(prepostprocess_test PRIVATE ${YOLO_INCLUDE_DIRS})   
    target_link_libraries(prepostprocess_test PRIVATE ${OpenCV_LIBS})
    add_test(NAME prepostprocess_test COMMAND prepostprocess_test)
endif()
