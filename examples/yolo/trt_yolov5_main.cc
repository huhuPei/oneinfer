#include <memory>
#include <iostream>
#include <cassert>
#include <ctime>
#include <chrono>
#include <filesystem>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/core/utils/logger.hpp>

#include "yolo_process.h"
#include "oneinfer/infersession.h"
#include "oneinfer/logger.h"
#include "oneinfer/tensor_view.h"

namespace of = oneinfer;

struct Yolov5Preprocess {
  std::vector<of::LetterboxInfo> operator()(const std::vector<cv::Mat>& bgr_images, 
                                            const of::TensorView& tensor) {
    if (bgr_images.size() != static_cast<size_t>(tensor.GetShape()[0])) {
      throw std::invalid_argument("Size of input data is inconsistent with the batch dim of tensor shape.");
    }
    assert(tensor.GetShape().size() == 4 && "Tesnor shape is not 4 dims.");
    cv::Size input_image_size{tensor.GetShape()[3], tensor.GetShape()[2]};
    auto result = oneinfer::BatchPreprocessToNCHW(bgr_images, 
                                                  input_image_size,
                                                  tensor.Data<float>());
    return result;
  }
};

struct Yolov5Postprocess {
  std::vector<of::Detection> operator()(const of::TensorView& tensor, const of::LetterboxInfo& info) {
    assert(tensor.GetShape()[0] == 1);
    return of::DecodeYolov5Output(tensor.Data<float>(), tensor.GetShape(), info, config);
  }
  of::PostprocessConfig config;
};

int main() {
  cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_WARNING);  
  try {
    Yolov5Preprocess preprocess;
    Yolov5Postprocess postprocess{of::PostprocessConfig{}};
    of::TrtAppConfig config;
    config.model_file_path = "data/yolo/yolov5s.onnx";
    config.engine_file_path = "outputs/engine/yolov5.plan";
    std::unique_ptr<of::InferSession> infer_session;
    infer_session.reset(of::NewTrtInferSession(config));

    std::string src_image_path = "data/yolo/bus.jpg";
    const cv::Mat bus_image = cv::imread(src_image_path, cv::IMREAD_COLOR);

    auto pre_start = std::chrono::steady_clock::now();
    auto input_tensor = infer_session->GetTensorView("images"); 
    auto letterbox_infos = preprocess({bus_image}, input_tensor);
    auto pre_stop = std::chrono::steady_clock::now();
    
    auto infer_start = std::chrono::steady_clock::now();
    infer_session->Infer();
    auto infer_stop = std::chrono::steady_clock::now();
    
    auto post_start = std::chrono::steady_clock::now();
    auto output_tensor = infer_session->GetTensorView("output0");
    std::vector<of::Detection> detections = postprocess(output_tensor, letterbox_infos[0]);
    for (int i = 0; i < detections.size(); ++i) {
      auto& detect = detections[i];
      std::cout << '[' << i << ']' << "class:" << detect.class_name
                << " confidence:" << std::fixed << std::setprecision(2) << detect.confidence << '\n';
    }
    auto post_stop = std::chrono::steady_clock::now();
    
    auto pre_proc = std::chrono::duration_cast<std::chrono::milliseconds>(pre_stop - pre_start).count();
    auto infer_proc = std::chrono::duration_cast<std::chrono::milliseconds>(infer_stop - infer_start).count();      
    auto post_proc = std::chrono::duration_cast<std::chrono::milliseconds>(post_stop - post_start).count();      
    auto total = std::chrono::duration_cast<std::chrono::milliseconds>(post_stop - pre_start).count();
    
    std::cout << "Pre proc cost " << pre_proc << "ms" << '\n';
    std::cout << "Infer cost " << infer_proc << "ms" << '\n';
    std::cout << "Post proc cost " << post_proc << "ms" << '\n';
    std::cout << "Total cost " << total << "ms" << '\n';

    cv::Mat annotated = of::DrawDetections(bus_image, detections);
    std::string image_output_dir = "outputs/images/";
    std::error_code ec;
    std::filesystem::create_directories(image_output_dir, ec);
    cv::imwrite(image_output_dir + "bus_annotated.jpg", annotated); 
  } catch(const std::exception& exp) {
    fprintf(stderr, "Error: %s\n", exp.what());
    return 1;
  }
}
