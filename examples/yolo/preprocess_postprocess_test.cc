#include <cassert>
#include <opencv2/core.hpp>
#include <opencv2/core/utils/logger.hpp>

#include "yolo_process.h"

namespace {

bool EqualFloat(float a, float b, float tolerance = 1.0e-5f) {
  return std::abs(a - b) <= tolerance;
}

void TestLetterboxWidenImage() {
  const cv::Mat image(cv::Size(200, 111), CV_8UC3, cv::Scalar(10, 20, 30));
  auto result = oneinfer::Letterbox(image, cv::Size(640, 640));
  const cv::Mat& letterboxed = result.image;
  const oneinfer::LetterboxInfo& info = result.info;
  assert(letterboxed.cols == 640);
  assert(letterboxed.rows == 640);
  assert(info.resized_width == 640);
  assert(info.resized_height == 355);
  assert(info.pad_top == 142);
  assert(info.pad_bottom == 143);
  assert(EqualFloat(info.scale, 3.2f));
}

void TestLetterboxInvalidImage() {
  bool threw = false;
  try {
    (void)oneinfer::Letterbox(cv::Mat{}, cv::Size(640, 640));
  } catch (const std::exception&) {
    threw = true;
  }
  assert(threw);
}

void TestLetterboxExtremeSize() {
    const cv::Mat image(cv::Size(1, 100), CV_8UC3, cv::Scalar(0, 0, 0));
    auto info = oneinfer::Letterbox(image, cv::Size(640, 640)).info;
    assert(info.resized_width == 6 && info.resized_height == 640 && 
           "extreme resize is wrong");
    assert(info.pad_left == 317 && info.pad_right == 317 &&
           "extreme padding is wrong");
}

void TestMapBoxClampsPadding() {
  oneinfer::LetterboxInfo info;
  info.original_width = 500;
  info.original_height = 544;
  info.input_width = 640;
  info.input_height = 640;
  info.resized_width = 588;
  info.resized_height = 640;
  info.pad_left = 26;
  info.pad_right = 26;
  info.scale = 1.1764706f;
  const oneinfer::Box mapped =
    oneinfer::MapBoxToOriginal(oneinfer::Box{0.0f, -5.0f, 700.0f, 700.0f}, info);
  assert(EqualFloat(mapped.x1, 0.0f));
  assert(EqualFloat(mapped.y1, 0.0f));
  assert(EqualFloat(mapped.x2, 500.0f));
  assert(EqualFloat(mapped.y2, 544.0f));
}

void TestMapBoxNoClamp() {
  oneinfer::LetterboxInfo info;
  info.original_width = 1280;
  info.original_height = 1080;
  info.input_width = 640;
  info.input_height = 640;
  info.resized_width = 640;
  info.resized_height = 540;
  info.pad_top = 50;
  info.pad_bottom = 50;
  info.scale = 0.5f;

  const oneinfer::Box mapped =
    oneinfer::MapBoxToOriginal(oneinfer::Box{160.0f, 160.0f, 320.0f, 320.0f}, info);
  assert(EqualFloat(mapped.x1, 320.0f));
  assert(EqualFloat(mapped.y1, 220.0f));
  assert(EqualFloat(mapped.x2, 640.0f));
  assert(EqualFloat(mapped.y2, 540.0f));
}

void TestIOUAndNMSDecodeYolov8() {
  oneinfer::LetterboxInfo info;
  info.original_width = 640;
  info.original_height = 640;
  info.input_width = 640;
  info.input_height = 640;
  info.resized_width = 640;
  info.resized_height = 640;
  info.scale = 1.0f;

  const int attributes = 4 + 80;
  const int boxes = 3;
  std::vector<float> output(static_cast<std::size_t>(attributes) * boxes, 0.0f);
  auto set_box = [&](int index, float cx, float cy, float w, float h, int cls, float score) {
      output[0 * boxes + index] = cx;
      output[1 * boxes + index] = cy;
      output[2 * boxes + index] = w;
      output[3 * boxes + index] = h;
      output[(4 + cls) * boxes + index] = score;
  };
  set_box(2, 100.0f, 100.0f, 50.0f, 50.0f, 16, 0.90f);
  set_box(0, 102.0f, 102.0f, 50.0f, 50.0f, 16, 0.80f);
  set_box(1, 300.0f, 300.0f, 40.0f, 40.0f, 0, 0.70f);

  oneinfer::PostprocessConfig config;
  config.confidence_threshold = 0.25f;
  config.iou_threshold = 0.45f;
  
  const std::vector<oneinfer::Detection> detections =
    oneinfer::DecodeYolov8Output(output.data(), {1, attributes, boxes}, info, config);
  assert(detections.size() == 2);
  assert(detections[0].class_id == 16);
  assert(detections[0].confidence == 0.90f);
  assert(detections[1].class_id == 0);
}


void TestIOUAndNMSDecodeYolov5() {
  oneinfer::LetterboxInfo info;
  info.original_width = 640;
  info.original_height = 640;
  info.input_width = 640;
  info.input_height = 640;
  info.resized_width = 640;
  info.resized_height = 640;
  info.scale = 1.0f;

  const int attributes = 5 + 80;
  const int boxes = 4;
  std::vector<float> output(static_cast<std::size_t>(boxes) * attributes, 0.0f);
  auto set_box = [&](int index, float cx, float cy, float w, float h, float objness, int cls, float score) {
      output[index * attributes + 0] = cx;
      output[index * attributes + 1] = cy;
      output[index * attributes + 2] = w;
      output[index * attributes + 3] = h;
      output[index * attributes + 4] = objness;
      output[index * attributes + (5 + cls)] = score;
  };
  set_box(2, 100.0f, 100.0f, 50.0f, 50.0f, /*objness=*/0.90f, 16, 0.90f);
  set_box(0, 102.0f, 102.0f, 50.0f, 50.0f, /*objness=*/0.90f, 16, 0.80f);
  set_box(1, 300.0f, 300.0f, 40.0f, 40.0f, /*objness=*/0.80f, 0,  0.70f);
  set_box(3, 50.0f,  50.0f,  50.0f, 50.0f, /*objness=*/0.40f, 1,  0.60f);
  
  oneinfer::PostprocessConfig config;
  config.confidence_threshold = 0.25f;
  config.iou_threshold = 0.45f;
  
  const std::vector<oneinfer::Detection> detections =
    oneinfer::DecodeYolov5Output(output.data(), {1, boxes, attributes}, info, config);
  assert(detections.size() == 2);
  assert(detections[0].class_id == 16);
  assert(EqualFloat(detections[0].confidence, 0.81f));
  assert(detections[1].class_id == 0);
}

} // namespace 

int main() {
  cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_WARNING);
  TestLetterboxWidenImage();
  TestLetterboxInvalidImage();
  TestLetterboxExtremeSize();
  TestMapBoxClampsPadding();
  TestMapBoxNoClamp();
  TestIOUAndNMSDecodeYolov8();
  TestIOUAndNMSDecodeYolov5();
}
