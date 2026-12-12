#pragma once

#include <vector>
#include <string>
#include <cstdint>
#include <memory>
#include "oneinfer/tensor_view.h"
#include "oneinfer/shape.h"

namespace oneinfer {

struct TensorInfo {
  std::string name{};
  bool is_input{true};
  std::string location{"host"}; // host or device
  Shape shape{};
  std::string data_type{"float32"};
  size_t volume{0};             // nums of elements
  size_t byte_count{0};
};

// Not support access data for the const tensor. If you want read only the tensor's data, 
// you should access it by View() using non-const tensor.
class Tensor {
public:
  Tensor() = default;
  Tensor(const TensorInfo& info): info_(info) { }
  virtual ~Tensor() = default;

  Shape GetShape() const { return info_.shape; }

  size_t Size() const { return info_.volume; }

  size_t ByteCount() const { return info_.byte_count; }

  bool IsInput() const { return info_.is_input; }

  std::string Location() const { return info_.location; } 

  virtual char* Data() = 0;
  virtual char* DevData() = 0;
  virtual bool IsDeviceAccessible() = 0;

  template <class T>
  T * Data() { return reinterpret_cast<T *>(Data()); }

  template <class T>
  T * DevData() { return reinterpret_cast<T *>(DevData()); }

  TensorView View() {
    return {Data(), Size(), GetShape(), false};
  }

  TensorView DevView() {
    return {DevData(), Size(), GetShape(), true};
  }

  Tensor(const Tensor&) = delete;
  void operator=(const Tensor&) = delete;

 protected:
  TensorInfo info_;
};

} // namespace oneinfer
