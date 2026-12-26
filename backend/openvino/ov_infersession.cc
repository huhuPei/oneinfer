#include "ov_infersession.h"

#include <string>
#include <cassert>
#include "ov_tensor.h"

namespace oneinfer {

OvInferSession::OvInferSession(const OvAppConfig& config)
    :config_(config)  { 
  BuildModel();
  PrepareInferBundle();
}

OvInferSession::~OvInferSession() = default;

void OvInferSession::Infer() {
  assert(!in_flight_[cur_slot_] 
         && "Infer task is in flight and cannot start the next.");
  assert(!ready_unprocessed_[cur_slot_]
         && "Output not consumed and cannot start the next.");
  InferBundle& bundle = slots_[cur_slot_];
  in_flight_[cur_slot_] = true;
  bundle.infer_request_.infer();
  in_flight_[cur_slot_] = false;
  ready_unprocessed_[cur_slot_] = true;
}

void OvInferSession::InferAsync() {
  assert(!in_flight_[cur_slot_] 
         && "Infer task is in flight and cannot start the next.");
  assert(!ready_unprocessed_[cur_slot_] 
         && "Output not processed and cannot start the next.");
  in_flight_[cur_slot_] = true;
  InferBundle& bundle = slots_[cur_slot_];
  bundle.infer_request_.start_async();
}

void OvInferSession::Wait() {
  InferBundle& bundle = slots_[cur_slot_];
  bundle.infer_request_.wait();
  assert(!ready_unprocessed_[cur_slot_]
         && "Output not processed and was overwritten by the new.");
  in_flight_[cur_slot_] = false;
  ready_unprocessed_[cur_slot_] = true; 
}

bool OvInferSession::IsPending() {
  assert(!(ready_unprocessed_[cur_slot_] && in_flight_[cur_slot_])  
         && "Output not processed and the new infer task is in flight.");
  return in_flight_[cur_slot_] || ready_unprocessed_[cur_slot_];
}

void OvInferSession::Processed() {
  ready_unprocessed_[cur_slot_] = false;
}

void OvInferSession::SetSlot(int slot) {
  cur_slot_ = slot;
}

// Always return host view
TensorView OvInferSession::GetTensorView(const std::string& tensor_name, bool on_device) {
  assert(on_device == false 
         && "OpenVINO tensor only support access host buffer!");
  InferBundle& bundle = slots_[cur_slot_];
  int index = bundle.name_to_index_[tensor_name];
  return bundle.tensors_[index]->View();
}

void OvInferSession::BuildModel() {
  ov::AnyMap ov_config{};
  if (config_.fp16) {
    ov_config.insert(ov::hint::inference_precision(ov::element::f16));
  }

  std::string& model_path = config_.model_file_path;
  int dot_pos = static_cast<int>(model_path.rfind('.'));
  
  if (model_path.substr(dot_pos + 1) != "xml" &&
      config_.export_ir) {
    std::string ir_file_path = model_path.substr(0, dot_pos + 1) + "xml";
    
    std::shared_ptr<ov::Model> model = core_.read_model(config_.model_file_path);
    ov::save_model(model, ir_file_path, config_.fp16);
    compiled_model_ = std::move(core_.compile_model(model, "CPU", ov_config));
  } else {
    compiled_model_ = std::move(core_.compile_model(model_path, "CPU", ov_config));   
  }
}

void OvInferSession::PrepareInferBundle() {
  for (int i = 0; i < config_.slots_count; ++i) {
    slots_.emplace_back(i);
    CreateInferRequest(slots_[i]);
    FetchIOTensors(slots_[i]);
  }
  in_flight_.resize(config_.slots_count, false);
  ready_unprocessed_.resize(config_.slots_count, false);
}

void OvInferSession::CreateInferRequest(InferBundle& bundle) {
  ov::InferRequest request = compiled_model_.create_infer_request();
  bundle.infer_request_ = std::move(request);
}

void OvInferSession::FetchIOTensors(InferBundle& bundle) {
  auto& tensors_vec = bundle.tensors_;
  auto& infer_request = bundle.infer_request_;
  auto& name_to_index = bundle.name_to_index_;

  auto inputs_vec = compiled_model_.inputs();
  for (int i = 0; i < inputs_vec.size(); ++i) {
    auto& input = inputs_vec[i];    
    ov::Tensor ov_tensor = infer_request.get_input_tensor(i);
    
    OvTensor* tensor = new OvTensor(input.get_any_name(), true);
    tensor->SetOvTensor(std::move(ov_tensor));
    tensors_vec.emplace_back(tensor);
    for (auto name : input.get_names()) {
      name_to_index[name] = i;
    }
  }

  int output_offset = static_cast<int>(tensors_vec.size());
  auto outputs_vec = compiled_model_.outputs();
  for (int j = 0; j < outputs_vec.size(); ++j) {
    auto& output = outputs_vec[j];
    ov::Tensor ov_tensor = infer_request.get_output_tensor(j);

    OvTensor* tensor = new OvTensor(output.get_any_name(), true);
    tensor->SetOvTensor(std::move(ov_tensor));
    tensors_vec.emplace_back(tensor);
    for (auto name : output.get_names()) {
      name_to_index[name] = output_offset + j;
    }
  }
}

OvInferSession::InferBundle::InferBundle(InferBundle&& other) {
  *this = std::move(other);
}

OvInferSession::InferBundle& OvInferSession::InferBundle::operator=(InferBundle&& other) {
  if (this != &other) {
    slot = other.slot;
    infer_request_ = std::move(other.infer_request_);
    tensors_ = std::move(other.tensors_);
    name_to_index_ = std::move(other.name_to_index_);
  }
  return *this;
}

InferSession* NewOvInferSession(const OvAppConfig& config) {
  return new OvInferSession(config);
}

} //oneinfer
