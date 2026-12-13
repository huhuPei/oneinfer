#include <string>
#include <stdexcept>
#include <cassert>
#include <openvino/openvino.hpp>
#include "runtime/tensor.h"

namespace oneinfer {

namespace {

std::string ToString(ov::element::Type type) {
  switch(type) {
    case ov::element::f32:
      return "float32";
    case ov::element::f16:
      return "float16";
    case ov::element::i32:
      return "int32";
    case ov::element::i16:
      return "int16";
    case ov::element::i8:
      return "int8";
    case ov::element::u8:
      return "uint8";
    case ov::element::boolean:
      return "bool";
    default:
      return "ignore";
  }
}

} // namespace

class OvTensor: public Tensor {
 public:
  OvTensor() = default;

  OvTensor(const std::string& name, bool is_input) {
    Tag(name, is_input);
  }

  OvTensor(ov::Tensor ov_tensor, const std::string& name, bool is_input)
      : raw_ov_tensor_(std::move(ov_tensor)) {
    PackingTensorInfo();
    Tag(name, is_input);
  }
  
  virtual ~OvTensor() = default;

  virtual char* Data() {
    assert(raw_ov_tensor_ && "OpenVINO tensor is not initialized.");
    return static_cast<char*>(raw_ov_tensor_.data());
  }

  virtual char* DevData() {
    return nullptr;
  }

  virtual bool IsDeviceAccessible() {
    return DevData() != nullptr;
  }

  void Tag(const std::string& name,  bool is_input) {
    info_.name = name;
    info_.is_input = is_input;
  }

  void SetOvTensor(ov::Tensor ov_tensor) {
    raw_ov_tensor_ = std::move(ov_tensor);
    PackingTensorInfo();
  }

 private:
  void PackingTensorInfo();

 private:
  ov::Tensor raw_ov_tensor_;
};

void OvTensor::PackingTensorInfo() {
  // ov::Shape elem type is size_t,
  assert(raw_ov_tensor_ && "OpenVINO tensor is not initialized.");
  ov::Shape ov_shape = raw_ov_tensor_.get_shape();
  Shape shape;
  for (size_t dim : ov_shape) {
    assert(dim > 0 && "Only fully static tensor shapes are supported currently.");
    shape.push_back(static_cast<int32_t>(dim));
  }
  info_.shape = std::move(shape);
  info_.location = "host";
  info_.volume = raw_ov_tensor_.get_size();
  info_.byte_count = raw_ov_tensor_.get_byte_size();
  info_.data_type = ToString(raw_ov_tensor_.get_element_type());
}

} // namespace oneinfer
