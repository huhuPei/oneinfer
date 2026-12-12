#pragma once

#include <stdexcept>
#include <cuda_runtime_api.h>

#define CUDA_CHECK(op) CudaCheck((op), #op, __FILE__, __LINE__)
#define NULL_CHEKC(ptr) NullCheck((ptr), __FILE__, __LINE__)

inline void CudaCheck(cudaError_t status, const char* op, const char* fname, int line) {    
  if (status != cudaSuccess) {
    char message[512];
    snprintf(message, 512, "%s:%d %s failed due to %s, %s", fname, line, op, 
            cudaGetErrorName(status), cudaGetErrorString(status));
    throw std::runtime_error(message);
  }
}

inline void NullCheck(void* ptr, const char* fname, int line) {
  if (ptr == nullptr) {
    char message[512];
    snprintf(message, 512, "%s:%d nullptr error.", fname, line);
    throw std::runtime_error(message);
  }
}
