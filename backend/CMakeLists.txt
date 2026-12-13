if (TENSORRT_INCLUDE_DIR AND 
    TENSORRT_LIBRARY AND 
    TENSORRT_ONNX_PARSER_LIBRARY)
  if (CUDAToolkit_FOUND)
    add_subdirectory(tensorrt)
  endif()
endif()
