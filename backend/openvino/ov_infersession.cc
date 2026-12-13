#include "ov_infersession.h"

#include <string>
#include <cassert>
#include "ov_tensor.h"

namespace oneinfer {

OvInferSession::OvInferSession(const OvAppConfig& config)
    :config_(config)  { 
  BuildModel();
  PrepareInferRequest();
}

OvInferSession::~OvInferSession() = default;

void OvInferSession::Infer() {
  infer_request_.infer();
}

// Always return host view
TensorView OvInferSession::GetTensorView(const std::string& tensor_name, bool on_device) {
  assert(on_device == false && "OpenVINO tensor only support access host buffer!");
  int index = name_to_index_[tensor_name];
  return tensors_[index]->View();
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

void OvInferSession::PrepareInferRequest() {
  ov::InferRequest request = compiled_model_.create_infer_request();
  infer_request_ = std::move(request);
  FetchIOTensors();
}

void OvInferSession::FetchIOTensors() {
  auto inputs_vector = compiled_model_.inputs();
  for (int i = 0; i < inputs_vector.size(); ++i) {
    auto& input = inputs_vector[i];    
    ov::Tensor ov_tensor = infer_request_.get_input_tensor(i);
    
    OvTensor* tensor = new OvTensor(input.get_any_name(), true);
    tensor->SetOvTensor(std::move(ov_tensor));
    tensors_.emplace_back(tensor);
    for (auto name : input.get_names()) {
      name_to_index_[name] = i;
    }
  }

  int output_offset = static_cast<int>(tensors_.size());
  auto outputs_vector = compiled_model_.outputs();
  for (int j = 0; j < outputs_vector.size(); ++j) {
    auto& output = outputs_vector[j];
    ov::Tensor ov_tensor = infer_request_.get_output_tensor(j);

    OvTensor* tensor = new OvTensor(output.get_any_name(), true);
    tensor->SetOvTensor(std::move(ov_tensor));
    tensors_.emplace_back(tensor);
    for (auto name : output.get_names()) {
      name_to_index_[name] = output_offset + j;
    }
  }
}

InferSession* NewOvInferSession(const OvAppConfig& config) {
  return new OvInferSession(config);
}

} //oneinfer
