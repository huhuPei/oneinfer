
#pragma once

#include <iostream>
#include <cuda_runtime_api.h>
#include "runtime/buffer.h"
#include "runtime/generic_buffer.h"
#include "runtime/cuda/cuda_util.h"

namespace oneinfer {

namespace {

struct CudaDeviceAllocate {
  void operator()(void** ptr, size_t size) {
    CUDA_CHECK(cudaMalloc(ptr, size));
  }
};

struct CudaDeviceFree {
  void operator()(void* ptr) {
    CUDA_CHECK(cudaFree(ptr));
  }
};

struct CudaHostAllocate {
  void operator()(void** ptr, size_t size) {
    CUDA_CHECK(cudaMallocHost(ptr, size));
  }
};

struct CudaHostFree {
  void operator()(void* ptr) {
    CUDA_CHECK(cudaFreeHost(ptr));
  }
};

struct CudaManagedAllocate {
  void operator()(void** ptr, size_t size) {
    CUDA_CHECK(cudaMallocManaged(ptr, size));
  }
};

using DeviceBuffer     = GenericBuffer<CudaDeviceAllocate, CudaDeviceFree>;
using PinnedHostBuffer = GenericBuffer<CudaHostAllocate, CudaHostFree>;
using ManagedBuffer    = GenericBuffer<CudaManagedAllocate, CudaDeviceFree>;

} // namespace

class CudaStagedBuffer: public Buffer {
 public:
  CudaStagedBuffer(size_t size): size_(size), device_buffer_(size), host_buffer_(size) { }
  ~CudaStagedBuffer() = default;
  virtual char* Data() { return HostData(); }
  virtual char* DevData() { return device_buffer_.Data(); }
  virtual char* HostData() { return host_buffer_.Data(); }
  virtual size_t Size() { return size_; }

 private:
  size_t size_;
  DeviceBuffer device_buffer_;
  PinnedHostBuffer host_buffer_;
};

Buffer* NewCudaBuffer(size_t size) {
  return new CudaStagedBuffer(size);
}

// class CudaManagedBuffer: public Buffer {
  
// };

} // namespace oneinfer
