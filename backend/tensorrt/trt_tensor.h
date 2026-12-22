#pragma once

#include <vector>
#include <string>
#include <memory>
#include "runtime/tensor.h"
#include "runtime/buffer.h"

namespace oneinfer {

class TrtTensor: public Tensor {
 public:
  TrtTensor(const TensorInfo& info): Tensor(info) {
    cuda_buffer_.reset(NewCudaBuffer(info_.byte_count));
  }

  virtual ~TrtTensor() = default;

  virtual char* Data() { return cuda_buffer_->Data(); }

  virtual char* DevData() { return cuda_buffer_->DevData(); }

  virtual bool IsDeviceAccessible() { return cuda_buffer_->DevData() != nullptr; }

  TrtTensor(const TrtTensor&) = delete;
  void operator=(const TrtTensor&) = delete;

 private:
  std::unique_ptr<Buffer> cuda_buffer_;
};

} // namespace oneinfer
