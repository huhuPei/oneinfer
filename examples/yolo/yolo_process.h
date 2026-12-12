#pragma once

#include <opencv2/core.hpp>
#include "oneinfer/shape.h"

namespace oneinfer {

struct LetterboxInfo {
    // Original image size before any resize or padding. Detection boxes must end up here.
    int original_width{0};
    int original_height{0};

    // Network input size after letterbox. This is the H x W expected by the engine.
    int input_width{0};
    int input_height{0};

    // Size of the aspect-ratio-preserving resize before padding is added.
    int resized_width{0};
    int resized_height{0};

    // Padding in network-input pixels. Keep all four values because odd padding is asymmetric.
    int pad_left{0};
    int pad_top{0};
    int pad_right{0};
    int pad_bottom{0};

    // Multiplier from original image coordinates into the resized image.
    float scale = 1.0f;
};

// struct BatchPreprocessResult {
//     // Contiguous tensor buffer in NCHW order: n * C * H * W + c * H * W + y * W + x.
//     std::vector<float> input_tensor;
//     // One letterbox record per image, needed later to map model boxes back to each source image.
//     std::vector<LetterboxInfo> letterbox_infos;
//     // input tensor layout[N,C,H,W]
//     int32_t batch_size = 0;
//     int32_t channels = 3;
//     int32_t height = 0;
//     int32_t width = 0;
// };

struct LetterboxResult {
  cv::Mat image{};
  LetterboxInfo info{};
};

struct Box {
  float x1{0.0f};
  float y1{0.0f};
  float x2{0.0f};
  float y2{0.0f};

  float Area() const {
    return std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
  }
  
  float Width() const {
    return x2 - x1;
  }

  float Height() const {
    return y2 - y1;
  }
};

struct Detection {
  int class_id{-1};
  std::string class_name;
  float confidence{0.0f};
  Box box;
};

struct PostprocessConfig {
  float confidence_threshold = 0.25f;
  float iou_threshold = 0.45f;
  int max_detections = 100;
};

struct PreprocessConfig {

};

LetterboxResult Letterbox(const cv::Mat&, const cv::Size&);

// Letterbox resize, bgr->rgb, nhwc->nchw, normalize [0, 255]->[0, 1]
std::vector<LetterboxInfo> BatchPreprocessToNCHW(const std::vector<cv::Mat>& bgr_images, 
                                                 const cv::Size& input_size, 
                                                 float* input);

// Box in letterbox is maped to original image
Box MapBoxToOriginal(const Box&, const LetterboxInfo&);

const std::vector<std::string>& CoCoClassNames();
/* 
  yolov5 output: [batch_size, anchors(25200), attributes(85)]
  yolov8 output: [batch_size, attributes(84), anchors(8400)]
*/
std::vector<Detection> DecodeYolov5Output(const float* output, 
                                          const Shape& output_shape, 
                                          const LetterboxInfo& info,
                                          const PostprocessConfig& config);

std::vector<Detection> DecodeYolov8Output(const float* output, 
                                          const Shape& output_shape, 
                                          const LetterboxInfo& info,
                                          const PostprocessConfig& config);

cv::Mat DrawDetections(const cv::Mat& bgr_image, const std::vector<Detection>& detections);

} // namespace oneinfer
