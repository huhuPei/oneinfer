#pragma once

#include <openvino/openvino.hpp>
#include "oneinfer/infersession.h"
#include "oneinfer/tensor_view.h"

namespace oneinfer {

class Tensor;

class OvInferSession: public InferSession {
 public:
  OvInferSession(const OvAppConfig& config);
  virtual ~OvInferSession();
  virtual void Infer();
  virtual TensorView GetTensorView(const std::string& tensor_name, bool on_device=false);

  OvInferSession(const OvInferSession&) = delete;
  OvInferSession& operator=(const OvInferSession&) = delete;
 
 private:
  void BuildModel();
  void PrepareInferRequest();
  void FetchIOTensors();

 private:
  OvAppConfig config_;
  ov::Core core_;
  ov::CompiledModel compiled_model_;
  ov::InferRequest infer_request_;
  std::vector<std::unique_ptr<Tensor>> tensors_;
  std::map<std::string, int> name_to_index_;
};

} // namespace oneinfer
