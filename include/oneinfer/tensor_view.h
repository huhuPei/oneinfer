#pragma once

#include <vector>
#include "oneinfer/shape.h"

namespace oneinfer {

class TensorView {
 public:
  TensorView(char* data, size_t size, const Shape& shape, bool on_device)
    : data_(data), size_(size), shape_(shape),  on_device_(on_device){ }
  ~TensorView() = default;
  
  char* Data() const { return data_; }

  template <class T>
  T* Data() const { return reinterpret_cast<T *>(Data()); }

  size_t Size() const { return size_; }
  Shape GetShape() const { return shape_; }
  int GetDim(int index) const { return shape_[index]; }
  bool OnDevice() const { return on_device_; }
 private:
  char* data_;
  size_t size_;
  Shape shape_;
  bool on_device_{false};
};

} // namespace oneinfer
