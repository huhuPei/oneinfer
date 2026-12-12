#pragma once

#include "runtime/cuda/cuda_util.h"

class CudaStream {
 public:
  CudaStream() {
    CUDA_CHECK(cudaStreamCreate(&stream_));
  }

  ~CudaStream() {
    if (stream_ != nullptr) {
      (void)cudaStreamDestroy(stream_);
    }
  }

  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;

  cudaStream_t Get() const {
    return stream_;
  }

 private:
  cudaStream_t stream_{nullptr};
};

class CudaEvent {
 public:
  CudaEvent() {
    CUDA_CHECK(cudaEventCreateWithFlags(&event_, cudaEventDefault));
  }

  ~CudaEvent() {
    if (event_ != nullptr) {
      (void)cudaEventDestroy(event_);
    }
  }

  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;

  cudaEvent_t Get() const {
    return event_;
  }

 private:
  cudaEvent_t event_{nullptr};
};
