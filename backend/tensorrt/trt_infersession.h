#pragma once

#include <memory>
#include <vector>
#include <map>
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include "oneinfer/infersession.h"
#include "oneinfer/logger.h"
#include "oneinfer/tensor_view.h"
#include "runtime/cuda/cuda_util.h"
#include "runtime/cuda/cuda_type.h"
#include "util/fileop.h"

namespace oneinfer {

class Tensor;

class TrtLogger final : public nvinfer1::ILogger {
 private:
  Logger* log_{nullptr};
  bool own_log_{false};

  Logger::LogLevel ToLogLevel(Severity severity) {
    switch (severity) {
      case Severity::kINTERNAL_ERROR:
        return Logger::kFatal;
      case Severity::kINFO:
        return Logger::kInfo;
      case Severity::kWARNING:
        return Logger::kWarning;
      case Severity::kERROR:
        return Logger::kError;
      case Severity::kVERBOSE:
        return Logger::kDebug;
      default:
        return Logger::kDebug;
    }
  }

  Logger* EnsureLog(Logger* log) {
    if (log == nullptr) {
      log = NewLogger("stdout");
    }
    return log;
  }

 public:
  TrtLogger(Logger* log): log_(EnsureLog(log)), own_log_(log_ != log) { }

  ~TrtLogger() { 
    if (own_log_) {
      delete log_;
    }
  }

  Logger* GetLog() { return log_; }

  void log(Severity severity, const char* message) noexcept override {
    char* head = "[TensorRT]";
    Log(log_, ToLogLevel(severity), "%s %s", head, message);
  }
};

struct TimingCacheResult {
  bool loaded = false;
  bool written = false;
  size_t byte_count = 0;
};

struct TrtBuildResult {
  std::vector<char> serialized_plan;
  TimingCacheResult timing_cache;
};

class TrtBuilder: public Builder {
 public:
  TrtBuilder(const TrtAppConfig& config)
    : config_(config), logger_(config_.log) { }
  
  virtual ~TrtBuilder() = default;

  virtual void Build() {
    std::string& src_path = config_.model_file_path;
    if (src_path.rfind(".onnx") == (src_path.size() - 5) || 
        src_path.rfind(".ONNX") == (src_path.size() - 5)) {
      TrtBuildResult build_result = BuildEngineFromONNX();
      std::vector<char>& bytes = build_result.serialized_plan;
      std::string& dst_path = config_.engine_file_path;
      WriteBinaryFile(dst_path, bytes.data(), bytes.size());
    }
  }

 private:
  TrtBuildResult BuildEngineFromONNX();
  void PrintParserErrors(const nvonnxparser::IParser& parser);
  void SetDynamicInputProfile(nvinfer1::IBuilder&, nvinfer1::IBuilderConfig&, 
                              const nvinfer1::INetworkDefinition&);
  std::unique_ptr<nvinfer1::ITimingCache> CreateTimingCache(nvinfer1::IBuilderConfig&, 
                                                            const std::string&, 
                                                            bool&);
 private:
  TrtAppConfig config_;
  TrtLogger logger_;
};

class TrtInferSession: public InferSession {
 public:
  TrtInferSession(const TrtAppConfig& config);
  virtual ~TrtInferSession();
  virtual void Infer();
  virtual void InferAsync() { }
  virtual void Wait() { }
  virtual bool IsPending() { return false; }
  virtual void Processed() { }
  virtual void SetSlot(int slot) { }
  virtual TensorView GetTensorView(const std::string& tensor_name, bool on_device=false);
  
  TrtInferSession(const TrtInferSession&) = delete;
  TrtInferSession& operator=(const TrtInferSession&) = delete;
 
 private:
  void BuildEngine();
  void PrepareRuntime();
  void ApplyInputShapesRuntime();
  void MakeSpaceForIOTensors();

 private:
  TrtAppConfig config_;
  TrtLogger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::vector<std::unique_ptr<Tensor>> tensors_;
  std::map<std::string, int> name_to_index_;
  CudaStream stream_;
  CudaEvent h2d_start_;
  CudaEvent h2d_stop_;
  CudaEvent infer_start_;
  CudaEvent infer_stop_;
  CudaEvent d2h_start_;
  CudaEvent d2h_stop_;
};
  
} // namespace oneinfer
