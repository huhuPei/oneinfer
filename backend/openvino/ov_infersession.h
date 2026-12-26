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
  virtual void InferAsync();
  virtual void Wait();
  virtual bool IsPending();
  virtual void SetSlot(int slot);
  virtual void Processed();
  virtual TensorView GetTensorView(const std::string& tensor_name, bool on_device=false);

  OvInferSession(const OvInferSession&) = delete;
  OvInferSession& operator=(const OvInferSession&) = delete;
 
 private:
  struct InferBundle {
    int slot;
    ov::InferRequest infer_request_;
    std::vector<std::unique_ptr<Tensor>> tensors_;
    std::map<std::string, int> name_to_index_;

    explicit InferBundle(int s): slot(s) { }
    InferBundle(const InferBundle&) = delete;
    InferBundle& operator=(const InferBundle&) = delete;
    InferBundle(InferBundle&& other);
    InferBundle& operator=(InferBundle&& other);
  };
  
  void BuildModel();
  void PrepareInferBundle();
  void CreateInferRequest(InferBundle& bundle);
  void FetchIOTensors(InferBundle& bundle);

 private:
  OvAppConfig config_;
  ov::Core core_;
  ov::CompiledModel compiled_model_;
  std::vector<InferBundle> slots_;
  std::vector<bool> ready_unprocessed_{false};
  std::vector<bool> in_flight_{false};
  int cur_slot_{0};
};

} // namespace oneinfer
