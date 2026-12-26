#include "trt_infersession.h"

#include <chrono>
#include <vector>
#include <algorithm>
#include <limits>
#include <cuda_runtime_api.h>
#include <NvInfer.h>

#include "trt_tensor.h"
#include "oneinfer/tensor_view.h"
#include "oneinfer/infersession.h"
#include "oneinfer/shape.h"
#include "runtime/cuda/cuda_util.h"
#include "runtime/tensor.h"
#include "util/fileop.h"

namespace oneinfer {

namespace {

using nvLogSeversity = nvinfer1::ILogger::Severity;

nvLogSeversity ToSeverity(Logger::LogLevel level) {
  switch (level) {
    case Logger::kFatal:
      return nvLogSeversity::kINTERNAL_ERROR;
    case Logger::kInfo:
      return nvLogSeversity::kINFO;
    case Logger::kWarning:
      return nvLogSeversity::kWARNING;
    case Logger::kError:
      return nvLogSeversity::kERROR;
    case Logger::kDebug:
      return nvLogSeversity::kVERBOSE;
    default:
      return nvLogSeversity::kVERBOSE;
  }
}

bool IsDynamicDims(const nvinfer1::Dims& dims) {
  return std::any_of(dims.d, dims.d + dims.nbDims, [](int32_t value) { return value < 0; });
}

Shape Dims2Shape(const nvinfer1::Dims& dims) {
  assert(dims.nbDims > 0 && "TensorRT returned invalid dimensions.");
  Shape result;
  result.reserve(dims.nbDims);
  for (int i = 0; i < dims.nbDims; ++i) {
    assert(dims.d[i] > 0 && "Only fully static tensor shapes are supported currently.");
    result.push_back(dims.d[i]);
  }
  return result;
}

nvinfer1::Dims Shape2Dims(const Shape& shape) {
  if (shape.empty() ||
      shape.size() > static_cast<std::size_t>(nvinfer1::Dims::MAX_DIMS)) {
    throw std::runtime_error("Input shape rank is outside TensorRT Dims limits.");
  }
  nvinfer1::Dims dims{};
  dims.nbDims = static_cast<int32_t>(shape.size());
  std::copy(shape.begin(), shape.end(), dims.d);
  return dims;
}

std::string ToString(nvinfer1::TensorLocation location) {
  switch (location) {
    case nvinfer1::TensorLocation::kDEVICE:
      return "device";
    case nvinfer1::TensorLocation::kHOST:
      return "host";
    default:
      return "unknown";
  }
}

std::string ToString(nvinfer1::DataType data_type) {
  switch (data_type) {
    case nvinfer1::DataType::kFLOAT:
      return "float32";
    case nvinfer1::DataType::kHALF:
      return "float16";
    case nvinfer1::DataType::kINT8:
      return "int8";
    case nvinfer1::DataType::kINT32:
      return "int32";
    case nvinfer1::DataType::kBOOL:
      return "bool";
    case nvinfer1::DataType::kUINT8:
      return "uint8";
    case nvinfer1::DataType::kFP8:
      return "fp8";
    default:
      return "unknown";
  }
}

// the types that tensorRT 8.6 supports
size_t BitCountForType(nvinfer1::DataType data_type) {
  switch (data_type) {
    case nvinfer1::DataType::kFLOAT:
    case nvinfer1::DataType::kINT32:
      return 32;
    case nvinfer1::DataType::kHALF:
      return 16;
    case nvinfer1::DataType::kINT8:
    case nvinfer1::DataType::kBOOL:
    case nvinfer1::DataType::kUINT8:
    case nvinfer1::DataType::kFP8:
      return 8;
  }
  throw std::runtime_error("Unsupported TensorRT data type.");
}

inline size_t ByteCountForElems(std::size_t element_count, nvinfer1::DataType data_type) {
  size_t nbits_per_elem = BitCountForType(data_type);
  if (element_count > (std::numeric_limits<std::size_t>::max() - 7u) / nbits_per_elem) {
    throw std::runtime_error("Requested buffer size overflowed.");
  }
  return (element_count * nbits_per_elem + 7u) / 8u;
}

std::string DefaultTimingCachePath(bool allow_tf32) {
  return allow_tf32 ? "outputs/cache/tensorrt_timing_tf32.cache"
                    : "outputs/cache/tensorrt_timing_fp32.cache";
}

bool HasDynamicInput(const nvinfer1::INetworkDefinition& network) {
    for (int32_t i = 0; i < network.getNbInputs(); ++i) {
        const nvinfer1::ITensor* input = network.getInput(i);
        if (input != nullptr && IsDynamicDims(input->getDimensions())) {
            return true;
        }
    }
    return false;
}

} // namesapce

TrtBuildResult TrtBuilder::BuildEngineFromONNX() {
  std::unique_ptr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(logger_)};
  if (!builder) {
    throw std::runtime_error("Failed to create TensorRT builder.");
  }
  // the flag is tensorRT 8.x supported
  const auto explicit_batch =
    1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
  std::unique_ptr<nvinfer1::INetworkDefinition> network{builder->createNetworkV2(explicit_batch)};
  if (!network) {
    throw std::runtime_error("Failed to create TensorRT network definition.");
  }

  std::unique_ptr<nvonnxparser::IParser> parser{nvonnxparser::createParser(*network, logger_)};
  if (!parser) {
    throw std::runtime_error("Failed to create TensorRT ONNX parser.");
  }
  const int parser_verbosity = static_cast<int>(ToSeverity(Logger::GetLogLevel()));
  std::string& onnx_path = config_.model_file_path;
  if (!parser->parseFromFile(onnx_path.data(), parser_verbosity)) {
    PrintParserErrors(*parser);
    throw std::runtime_error("Failed to parse ONNX file: " + onnx_path);
  }

  // set builder config
  std::unique_ptr<nvinfer1::IBuilderConfig> builder_config{builder->createBuilderConfig()};
  builder_config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,
                                      1024u*1024u*config_.workspace_mib/*=2GB*/);
  if (!config_.allow_tf32) {
    builder_config->clearFlag(nvinfer1::BuilderFlag::kTF32);
  }

  // set profile for dynamic input shape
  SetDynamicInputProfile(*builder, *builder_config, *network);

  // set time cache
  std::string cache_path = !config_.timing_cache_path.empty() ? config_.timing_cache_path 
                                                              : DefaultTimingCachePath(config_.allow_tf32); 
  TimingCacheResult tc_result;
  std::unique_ptr<nvinfer1::ITimingCache> timing_cache{
    CreateTimingCache(*builder_config, cache_path, tc_result.loaded)};
  
  std::unique_ptr<nvinfer1::IHostMemory> plan_hm{builder->buildSerializedNetwork(*network, *builder_config)};
  if (!plan_hm) {
    throw std::runtime_error("Failed to build serialized TensorRT engine.");
  }
  // serialize timing cache
  if (timing_cache) {
    std::unique_ptr<nvinfer1::IHostMemory> cache_hm{timing_cache->serialize()};
    if (!cache_hm) {
        throw std::runtime_error("Failed to serialize TensorRT timing cache.");
    }
    WriteBinaryFile(cache_path, static_cast<char*>(cache_hm->data()), cache_hm->size());
    tc_result.written = true;
    tc_result.byte_count = cache_hm->size();
  }

  TrtBuildResult result;
  result.timing_cache = tc_result;
  result.serialized_plan.resize(plan_hm->size());
  std::copy_n(static_cast<char*>(plan_hm->data()), plan_hm->size(), result.serialized_plan.data());    
  return result;
}

void TrtBuilder::PrintParserErrors(const nvonnxparser::IParser& parser) {
  for (int i = 0; i < parser.getNbErrors(); ++i) {
    const auto* error = parser.getError(i);
    if (error != nullptr) {
      char* head = "[ONNX Parser]";
      Log(logger_.GetLog(), Logger::kError, "%s %s", head, error->desc());
    }
  }
}

void TrtBuilder::SetDynamicInputProfile(nvinfer1::IBuilder& builder, 
                                        nvinfer1::IBuilderConfig& builder_config, 
                                        const nvinfer1::INetworkDefinition& network) {
  if (!HasDynamicInput(network)) {
    return;
  }
  // profile is internally managed tensorRT, don't need to free externally
  nvinfer1::IOptimizationProfile* profile = builder.createOptimizationProfile();
  if (!profile) {
    throw std::runtime_error("Failed to create TensorRT optimization profile.");
  }

  for (int i = 0; i < network.getNbInputs(); ++i) {
    const nvinfer1::ITensor* input = network.getInput(i);
    if (input == nullptr) {
      throw std::runtime_error("TensorRT network returned a null input.");
    }

    const std::string input_name = input->getName();
    const nvinfer1::Dims input_dims = input->getDimensions();

    if (!IsDynamicDims(input_dims)) {
      continue;
    }

    if (config_.input_shapes.count(input_name) <= 0) {
      throw std::runtime_error("Dynamic ONNX input " + input_name +
                               "need passed static input shape");
    }
    const auto& shape = config_.input_shapes[input_name];
    const nvinfer1::Dims dims = Shape2Dims(shape);
    // so far, min = opt = max
    if (!profile->setDimensions(input_name.c_str(), nvinfer1::OptProfileSelector::kMIN, dims) ||
      !profile->setDimensions(input_name.c_str(), nvinfer1::OptProfileSelector::kOPT, dims) ||
      !profile->setDimensions(input_name.c_str(), nvinfer1::OptProfileSelector::kMAX, dims)) {
      throw std::runtime_error("Failed to set optimization profile dimensions for " + input_name);
    }
  }

  if (!profile->isValid()) {
    throw std::runtime_error("TensorRT optimization profile is invalid.");
  }
  if (builder_config.addOptimizationProfile(profile) < 0) {
    throw std::runtime_error("Failed to add TensorRT optimization profile.");
  }
}

std::unique_ptr<nvinfer1::ITimingCache> TrtBuilder::CreateTimingCache(
  nvinfer1::IBuilderConfig& builder_config, 
  const std::string& cache_path, 
  bool& loaded) {
  if (cache_path.empty()) {
    return nullptr;
  }

  const std::vector<char> cache_data = ReadOptionalBinaryFile(cache_path);
  loaded = !cache_data.empty();
  std::unique_ptr<nvinfer1::ITimingCache> timing_cache{builder_config.createTimingCache(
    cache_data.empty() ? nullptr : cache_data.data(), cache_data.size())};
  if (!timing_cache) {
    Log(logger_.GetLog(), Logger::kWarning, "Failed to create TensorRT timing cache.");
    return nullptr;
  }

  if (!builder_config.setTimingCache(*timing_cache, false)) {
    Log(logger_.GetLog(), Logger::kWarning, "Failed to attach TensorRT timing cache.");
    return nullptr;
  }
  return timing_cache;
}

TrtInferSession::TrtInferSession(const TrtAppConfig& config)
    : config_(config), logger_(config_.log) {
  if (config_.log == nullptr) {
    config_.log = logger_.GetLog();
  }
  BuildEngine();
  PrepareRuntime();
}

TrtInferSession::~TrtInferSession() {
  CUDA_CHECK(cudaStreamSynchronize(stream_.Get()));
}

void TrtInferSession::Infer() {
  for (int i = 0; i < tensors_.size(); ++i) {
    auto* tensor = tensors_[i].get();
    if (tensor->IsInput()) {
      CUDA_CHECK(cudaEventRecord(h2d_start_.Get(), stream_.Get()));
      CUDA_CHECK(cudaMemcpyAsync(tensor->DevData(), tensor->Data(), 
                 tensor->ByteCount(), cudaMemcpyHostToDevice, stream_.Get()));
      CUDA_CHECK(cudaEventRecord(h2d_stop_.Get(), stream_.Get()));
    }
  }
  CUDA_CHECK(cudaEventRecord(infer_start_.Get(), stream_.Get()));
  context_->enqueueV3(stream_.Get());
  CUDA_CHECK(cudaEventRecord(infer_stop_.Get(), stream_.Get()));

  for (int i = 0; i < tensors_.size(); ++i) {
    auto* tensor = tensors_[i].get();
    if (!tensor->IsInput()) {
      CUDA_CHECK(cudaEventRecord(d2h_start_.Get(), stream_.Get()));
      CUDA_CHECK(cudaMemcpyAsync(tensor->Data(), tensor->DevData(), 
                 tensor->ByteCount(), cudaMemcpyDeviceToHost, stream_.Get()));
      CUDA_CHECK(cudaEventRecord(d2h_stop_.Get(), stream_.Get()));
    }
  }
  CUDA_CHECK(cudaEventSynchronize(d2h_stop_.Get()));
  
  // float h2d_ms = 0.0f;
  // float compute_ms = 0.0f;
  // float d2h_ms = 0.0f;

  // CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start_.Get(), h2d_stop_.Get()));  
  // CUDA_CHECK(cudaEventElapsedTime(&compute_ms, infer_start_.Get(), infer_stop_.Get()));
  // CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start_.Get(), d2h_stop_.Get()));
  // printf("h2d cost %.2fms\n", h2d_ms);
  // printf("Compute cost %.2fms\n", compute_ms);
  // printf("d2h cost %.2fms\n", d2h_ms);
}

TensorView TrtInferSession::GetTensorView(const std::string& tensor_name, bool on_device) {
  int index = name_to_index_[tensor_name];
  return !on_device ? tensors_[index]->View() 
                    : tensors_[index]->DevView();
}

void TrtInferSession::BuildEngine() {
  if (config_.build_always || !FileExists(config_.engine_file_path)) {
    TrtBuilder builder(config_);
    builder.Build();
  }
}

void TrtInferSession::MakeSpaceForIOTensors() {
  tensors_.reserve(engine_->getNbIOTensors());
  
  for (int i = 0; i < engine_->getNbIOTensors(); i++) {
    const char* tensor_name = engine_->getIOTensorName(i);
    if (engine_->getTensorLocation(tensor_name) != nvinfer1::TensorLocation::kDEVICE ||
        engine_->getTensorVectorizedDim(tensor_name) != -1) {
      // Not support tensor which is vectorized or located host currently  
      throw std::runtime_error(
        "Supports only linear device IO tensors.Not fit tensor:" +
        std::string(tensor_name));
    }
    TensorInfo meta;
    meta.name = tensor_name;
    meta.shape = Dims2Shape(context_->getTensorShape(tensor_name));
    meta.volume = Volume(meta.shape);
    meta.data_type = ToString(engine_->getTensorDataType(tensor_name));
    meta.location = ToString(engine_->getTensorLocation(tensor_name));
    meta.byte_count = ByteCountForElems(meta.volume, engine_->getTensorDataType(tensor_name));
    const auto io_mode = engine_->getTensorIOMode(tensor_name);
    if (io_mode == nvinfer1::TensorIOMode::kINPUT) {
      meta.is_input = true;
    } else if (io_mode == nvinfer1::TensorIOMode::kOUTPUT) {
      meta.is_input = false;
    } else {
      throw std::runtime_error(
        "TensorRT returned an invalid IO mode from tensor:" + 
        std::string(tensor_name));
    }
    Tensor* tensor = new TrtTensor(std::move(meta));
    if (!context_->setTensorAddress(tensor_name, tensor->DevData()) ) {
        throw std::runtime_error("Failed to bind TensorRT tensor address.");
    }
    tensors_.emplace_back(tensor);
    name_to_index_[tensor_name] = i;
  }
}

void TrtInferSession::PrepareRuntime() {
  runtime_.reset(nvinfer1::createInferRuntime(logger_));
  if (!runtime_) {
      throw std::runtime_error("Failed to create TensorRT runtime.");
  }
  const std::vector<char> model_data = ReadBinaryFile(config_.engine_file_path);
  engine_.reset(runtime_->deserializeCudaEngine(model_data.data(), model_data.size()));
  if (!engine_) {
    throw std::runtime_error("Failed to deserialize TensorRT engine: " + config_.engine_file_path);
  }
  context_.reset(engine_->createExecutionContext());
  if (!context_) {
    throw std::runtime_error("Failed to create TensorRT execution context.");
  }
  ApplyInputShapesRuntime();
  MakeSpaceForIOTensors();
}

void TrtInferSession::ApplyInputShapesRuntime() {  
  for (const auto& [input_name, shape] : config_.input_shapes) {
    if (!context_->setInputShape(input_name.c_str(), Shape2Dims(shape))) {
      throw std::runtime_error("Failed to set runtime input shape for " + input_name);
    }
  }
}

InferSession* NewTrtInferSession(const TrtAppConfig& config) {
  return new TrtInferSession(config);
}

Builder* CreateTrtBuilder(const TrtAppConfig& config) {
  return new TrtBuilder(config);
}

} // namespace oneinfer
