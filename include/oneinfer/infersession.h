#pragma once

#include <map>
#include <vector>
#include <string>
#include <cstdint>
#include "oneinfer/shape.h"
#include "oneinfer/tensor_view.h"

namespace oneinfer {

class Logger;

class Builder {
  public:
   Builder() = default;
   virtual ~Builder() = default;
   virtual void Build() = 0;
};

class InferSession {
 public:
  enum Type: int32_t {
    kTensorRT = 0,
    kONNXRuntime = 1,
    kOpenVINO = 2
  };

  InferSession() = default; 
  virtual ~InferSession() = default;
  virtual void Infer() = 0;
  virtual void InferAsync() = 0;
  virtual void Wait() = 0;
  virtual bool IsPending() = 0;
  virtual void Processed() = 0;
  virtual void SetSlot(int slot) = 0;
  virtual TensorView GetTensorView(const std::string& tensor_name, bool on_device=false) = 0;
};

struct AppConfig { 
  size_t slots_count{1};
};

struct TrtAppConfig: public AppConfig {
  std::string model_file_path{"data/mnist/mnist.onnx"};
  std::string engine_file_path{"outputs/engine/mnist.plan"};
  std::string timing_cache_path{};
  Logger* log{nullptr};
  std::map<std::string, Shape> input_shapes{};  // {tensor_name: shape}
  bool build_always{false};
  bool allow_tf32{false};
  size_t workspace_mib{2048u};
  // Unused following
  int warmup_iterations{1};
  int measured_iterations{3};
};

struct OvAppConfig: public AppConfig {
  // Openvino IR、Onnx、PaddlePaddle、TensorFlow、TensorFlow Lite
  std::string model_file_path{"data/resnet50/ResNet50.onnx"};
  bool export_ir{false};
  bool fp16{false};
};

extern Builder* CreateTrtBuilder(const TrtAppConfig& config);

extern InferSession* NewTrtInferSession(const TrtAppConfig& config);
extern InferSession* NewOvInferSession(const OvAppConfig& config);
  
} // namespace oneinfer
