#include "yolo_process.h"

#include <vector>
#include <cassert>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "oneinfer/shape.h"

namespace oneinfer {

namespace {

constexpr float kInv255 = 1.0f / 255.0f;
const cv::Scalar kLetterboxColor{114, 114, 114};

void CvtToCHWNormalizedRGB(const cv::Mat& bgr_image, float* input, int chw_index) {
  const int height = bgr_image.rows;
  const int width = bgr_image.cols;
  const size_t plane_stride = static_cast<size_t>(height) * width;
  const size_t image_stride = 3 * plane_stride;
  const size_t chw_offset = static_cast<size_t>(chw_index) * image_stride;
  
  float* chR = input + chw_offset;
  float* chG = chR + plane_stride;
  float* chB = chG + plane_stride;

  for (int y = 0; y < height; ++y) {
    const cv::Vec3b* row = bgr_image.ptr<cv::Vec3b>(y);
    const size_t hw_base = static_cast<size_t>(y) * width;
    for (int x = 0; x < width; ++x) {
      chR[hw_base + x] = row[x][2] * kInv255;
      chG[hw_base + x] = row[x][1] * kInv255;
      chB[hw_base + x] = row[x][0] * kInv255;
      // input[chw_offset + 0 * plane_stride + hw_index] = row[x][2] * kInv255;
      // input[chw_offset + 1 * plane_stride + hw_index] = row[x][1] * kInv255;
      // input[chw_offset + 2 * plane_stride + hw_index] = row[x][0] * kInv255;
    }
  }
}

void CheckLetterboxInfo(const LetterboxInfo& info) {
  if (info.original_width <= 0 || info.original_height <= 0 || info.input_width <= 0 ||
      info.input_height <= 0 || info.resized_width <= 0 || info.resized_height <= 0 ||
      !std::isfinite(info.scale) || info.scale <= 0.0f || info.pad_left < 0 ||
      info.pad_top < 0 || info.pad_right < 0 || info.pad_bottom < 0 ||
      info.resized_width + info.pad_left + info.pad_right != info.input_width ||
      info.resized_height + info.pad_top + info.pad_bottom != info.input_height) {
    throw std::invalid_argument("LetterboxInfo is invalid or internally inconsistent.");
  }
}

Box Xywh2Xyxy(float cx, float cy, float w, float h) {
    return Box{cx - 0.5f * w, cy - 0.5f * h, cx + 0.5f * w, cy + 0.5f * h};
}

float IOU(const Box& a, const Box& b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float intersect_area = Box{x1, y1, x2, y2}.Area();
    const float union_area = a.Area() + b.Area() - intersect_area;
    return union_area <= 0.0f ? 0.0f : intersect_area / union_area;
}

std::vector<int> NMS(const std::vector<Box>& boxes,
                     const std::vector<float>& scores,
                     const std::vector<int>& indices,
                     float iou_threshold) {
  std::vector<int> order = indices;
  std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
      return scores[lhs] > scores[rhs];
  });

  for (int i = 0; i < order.size(); ++i) {
    const int current = order[i];
    order.erase(std::remove_if(order.begin() + i + 1, order.end(), [&](int candidate) {
                  return IOU(boxes[current], boxes[candidate]) >
                         iou_threshold;
                }),
                order.end());
  }
  return order;

  // std::vector<int> kept;
  // while (!order.empty()) {
  //   const int current = order.front();
  //   kept.push_back(current);
  //   order.erase(order.begin());
  //   order.erase(std::remove_if(order.begin(), order.end(), [&](int candidate) {
  //                 return IOU(boxes[current], boxes[candidate]) >
  //                        iou_threshold;
  //               }),
  //               order.end());
  // }
  // return kept;
}

std::vector<Detection> FetchDetections(const std::vector<int> kept,
                                       const std::vector<Box>& boxes, 
                                       const std::vector<float>& scores,
                                       const std::vector<int>& class_ids) {
  const std::vector<std::string>& names = CoCoClassNames();
  std::vector<Detection> detections;
  detections.reserve(kept.size());
  
  for (int index : kept) {
    Detection dec;
    dec.class_id = class_ids[index];
    dec.confidence = scores[index];
    dec.class_name = names[dec.class_id];
    dec.box = boxes[index];
    dec.class_name = dec.class_id >= 0 && dec.class_id < names.size() 
                     ? names[dec.class_id] 
                     : std::to_string(dec.class_id);
    detections.push_back(std::move(dec));
  }
  return detections;
}

} // namespace

LetterboxResult Letterbox(const cv::Mat& bgr_image, const cv::Size& input_size) {
  if (input_size.width <= 0 || input_size.height <= 0) {
    throw std::invalid_argument("Letterbox expects a positive target size.");
  }
  if (bgr_image.empty()) {
    throw std::invalid_argument("Letterbox received an empty image.");
  }
  if (bgr_image.type() != CV_8UC3) {
    throw std::invalid_argument("Letterbox expects a CV_8UC3 BGR image.");
  }
  LetterboxResult result;
  LetterboxInfo& info = result.info;
  
  info.original_width = bgr_image.cols;    
  info.original_height = bgr_image.rows;
  info.input_width = input_size.width;
  info.input_height = input_size.height;

  if (input_size.width == bgr_image.cols && 
      input_size.height == bgr_image.rows) {
    info.scale = 1.0f;
    info.resized_width = bgr_image.cols;
    info.resized_height = bgr_image.rows;
    result.image = bgr_image;
    return result;
  }

  const float scale_w = static_cast<float>(input_size.width) / static_cast<float>(bgr_image.cols);
  const float scale_h = static_cast<float>(input_size.height) / static_cast<float>(bgr_image.rows);
  
  // Use the smaller scale so the resized image fits inside the input without cropping.
  info.scale = std::min(scale_h, scale_w);

  info.resized_width = std::clamp(static_cast<int>(std::round(bgr_image.cols * info.scale)), 1,
                                  input_size.width);
  info.resized_height = std::clamp(static_cast<int>(std::round(bgr_image.rows * info.scale)), 1,
                                   input_size.height);

  const int pad_width = input_size.width - info.resized_width;
  const int pad_height = input_size.height - info.resized_height;
  info.pad_left = pad_width / 2;
  info.pad_top = pad_height / 2;
  info.pad_right = pad_width - info.pad_left;
  info.pad_bottom = pad_height - info.pad_top;

  // cv::Mat resized;
  // cv::resize(bgr_image, resized, cv::Size(info.resized_width, info.resized_height), 0, 0,
  //            cv::INTER_LINEAR);

  cv::Mat letterboxed(input_size, CV_8UC3, kLetterboxColor);
  const cv::Rect roi(info.pad_left, info.pad_top, info.resized_width, info.resized_height);
  // The ROI is where the resized image lives inside the padded network input.
  // resized.copyTo(letterboxed(roi));
  const int interp = (info.scale < 0.5f) ? cv::INTER_AREA : cv::INTER_LINEAR;
  cv::resize(bgr_image, letterboxed(roi), roi.size(), 0, 0, interp);

  result.image = letterboxed;
  return result;
}

std::vector<LetterboxInfo> BatchPreprocessToNCHW(const std::vector<cv::Mat>& bgr_images, 
                                                 const cv::Size& input_image_size,
                                                 float* input) {
  if (bgr_images.empty()) {
    throw std::invalid_argument("Batch preprocess requires at least one image.");
  }

  if (input_image_size.width <= 0 || input_image_size.height <= 0) {
    throw std::invalid_argument("Batch preprocess expects a positive target size.");
  }

  // if (bgr_images.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
  //   throw std::runtime_error("Batch size does not fit the int shape metadata.");
  // }

  // BatchPreprocessResult result;
  // result.batch_size = static_cast<int>(bgr_images.size());
  // result.height = input_size.height;
  // result.width = input_size.width;
  // result.letterbox_infos.reserve(bgr_images.size());
  //result.input_tensor.resize(Volume({result.batch_size, 3, input_size.height, input_size.width}));
  std::vector<LetterboxInfo> letterbox_infos;

  for (int batch_index = 0; batch_index < bgr_images.size(); ++batch_index) {
    LetterboxResult result = Letterbox(bgr_images[batch_index], input_image_size);
    letterbox_infos.push_back(result.info);
    cv::Mat letterboxed = result.image;
    CvtToCHWNormalizedRGB(letterboxed, input, batch_index);
  }
  return letterbox_infos;
}

Box MapBoxToOriginal(const Box& box_in_letterbox,
                     const LetterboxInfo& info) {
  CheckLetterboxInfo(info);
  if (!std::isfinite(box_in_letterbox.x1) || !std::isfinite(box_in_letterbox.y1) ||
      !std::isfinite(box_in_letterbox.x2) || !std::isfinite(box_in_letterbox.y2) || 
      box_in_letterbox.Width() < 0.0f || box_in_letterbox.Height() < 0.0f) {
    throw std::invalid_argument("The letterbox-space box must be finite and non-negative.");
  }
  
  // Undo letterbox in reverse order: remove padding first, then divide by the resize scale.
  const float x1 = (box_in_letterbox.x1 - static_cast<float>(info.pad_left)) / info.scale;
  const float y1 = (box_in_letterbox.y1 - static_cast<float>(info.pad_top)) / info.scale;
  const float x2 = (box_in_letterbox.x2 - static_cast<float>(info.pad_left)) / info.scale;
  const float y2 = (box_in_letterbox.y2 - static_cast<float>(info.pad_top)) / info.scale;

  Box mapped;
  mapped.x1 = std::clamp(x1, 0.0f, static_cast<float>(info.original_width));
  mapped.y1 = std::clamp(y1, 0.0f, static_cast<float>(info.original_height));
  mapped.x2 = std::clamp(x2, 0.0f, static_cast<float>(info.original_width));
  mapped.y2 = std::clamp(y2, 0.0f, static_cast<float>(info.original_height));
  return mapped;
}

const std::vector<std::string>& CoCoClassNames() {
  static const std::vector<std::string> names = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"};
  return names;
}

std::vector<Detection> DecodeYolov8Output(const float* output, 
                                          const Shape& output_shape,
                                          const LetterboxInfo& info,
                                          const PostprocessConfig& config) {
  const int attr_count = static_cast<int>(output_shape[1]);
  const int box_count = static_cast<int>(output_shape[2]);
  const int class_count = attr_count - 4;
  if (output_shape[0] != 1) {
    throw std::runtime_error("Support only batch 1 output.");
  }
  // if (output.size() != static_cast<std::size_t>(attr_count) * box_count) {
  //   throw std::runtime_error("YOLOv8 output size does not match output shape.");
  // }

  std::vector<Box> boxes;
  std::vector<float> scores;
  std::vector<int> class_ids;
  boxes.reserve(box_count);
  scores.reserve(box_count);
  class_ids.reserve(box_count);
  
  const int attr_stride = box_count;
  for (int b = 0; b < box_count; ++b) {
    int best_class = -1;
    float best_score = 0.0f;
    for (int cls = 0; cls < class_count; ++cls) {
      float score = output[(4 + cls) * attr_stride + b];
      if (score > best_score) {
        best_score = score;
        best_class = cls;
      }
    }

    if (best_score < config.confidence_threshold) {
      continue;
    }

    const float cx = output[(0 * attr_stride) + b];
    const float cy = output[(1 * attr_stride) + b];
    const float w  = output[(2 * attr_stride) + b];
    const float h  = output[(3 * attr_stride) + b];
    boxes.push_back(MapBoxToOriginal(Xywh2Xyxy(cx, cy, w, h), info));
    scores.push_back(best_score);
    class_ids.push_back(best_class);
  }

  // do iou nms
  std::vector<int> kept;
  std::vector<int> box_indices;
  box_indices.reserve(boxes.size());
  for (int cls = 0; cls < class_count; ++cls) {
    for (int i = 0; i < class_ids.size(); ++i) {
      // nms by different class
      if (cls == class_ids[i]) {
        box_indices.push_back(i);
      }
    }
    const std::vector<int> kept_in_cls = NMS(boxes, scores, box_indices, config.iou_threshold);
    kept.insert(kept.end(), kept_in_cls.begin(), kept_in_cls.end());
    box_indices.clear();
  }

  std::sort(kept.begin(), kept.end(), [&](int lhs, int rhs) { return scores[lhs] > scores[rhs]; });
  if (static_cast<int>(kept.size()) > config.max_detections) {
    kept.resize(static_cast<std::size_t>(config.max_detections));
  }

  return FetchDetections(kept, boxes, scores, class_ids);
}

std::vector<Detection> DecodeYolov5Output(const float* output, 
                                          const Shape& output_shape, 
                                          const LetterboxInfo& info,
                                          const PostprocessConfig& config) {
  const int attr_count = static_cast<int>(output_shape[2]);
  const int box_count = static_cast<int>(output_shape[1]);
  const int class_count = attr_count - 5;
  if (output_shape[0] != 1) {
    throw std::runtime_error("Support only batch 1 output.");
  }

  std::vector<Box> boxes;
  std::vector<float> scores;
  std::vector<int> class_ids;
  boxes.reserve(box_count);
  scores.reserve(box_count);
  class_ids.reserve(box_count);

  const int box_stride = attr_count;
  for (int b = 0; b < box_count; ++b) {
    float objness = output[b * box_stride + 4];
    if (objness < config.confidence_threshold) {
      continue;
    }

    int best_class = -1;
    float best_score = 0.0f;
    for (int cls = 0; cls < class_count; ++cls) {
      float score = output[b * box_stride + (5 + cls)];
      if (score > best_score) {
        best_score = score;
        best_class = cls;
      }
    }

    if ((best_score = best_score * objness) < config.confidence_threshold) {
      continue;
    }

    const float cx = output[(b * box_stride) + 0];
    const float cy = output[(b * box_stride) + 1];
    const float w  = output[(b * box_stride) + 2];
    const float h  = output[(b * box_stride) + 3];
    boxes.push_back(MapBoxToOriginal(Xywh2Xyxy(cx, cy, w, h), info));
    scores.push_back(best_score);
    class_ids.push_back(best_class);
  }

  // do iou nms
  std::vector<int> kept;
  std::vector<int> box_indices;
  box_indices.reserve(boxes.size());
  for (int cls = 0; cls < class_count; ++cls) {
    for (int i = 0; i < class_ids.size(); ++i) {
      // nms by different class
      if (cls == class_ids[i]) {
        box_indices.push_back(i);
      }
    }
    const std::vector<int> kept_in_cls = NMS(boxes, scores, box_indices, config.iou_threshold);
    kept.insert(kept.end(), kept_in_cls.begin(), kept_in_cls.end());
    box_indices.clear();
  }

  std::sort(kept.begin(), kept.end(), [&](int lhs, int rhs) { return scores[lhs] > scores[rhs]; });
  if (static_cast<int>(kept.size()) > config.max_detections) {
    kept.resize(static_cast<std::size_t>(config.max_detections));
  }

  return FetchDetections(kept, boxes, scores, class_ids);
}

cv::Mat DrawDetections(const cv::Mat& bgr_image, const std::vector<Detection>& detections) {
  if (bgr_image.empty()) {
    throw std::runtime_error("Draw detections received an empty image.");
  }

  cv::Mat output = bgr_image.clone();
  for (int i = 0; i < detections.size(); ++i) {
    const Detection& detection = detections[detections.size() - i - 1];
    const cv::Scalar color((37 * (detection.class_id + 3))  % 255,
                           (17 * (detection.class_id + 7))  % 255,
                           (29 * (detection.class_id + 11)) % 255);
    const int x1 = static_cast<int>(std::round(detection.box.x1));
    const int y1 = static_cast<int>(std::round(detection.box.y1));
    const int x2 = static_cast<int>(std::round(detection.box.x2));
    const int y2 = static_cast<int>(std::round(detection.box.y2));

    cv::rectangle(output, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);
    const std::string label =
      detection.class_name + " " + std::to_string(detection.confidence).substr(0, 4);
    
    int baseline = 0;
    const cv::Size text_size =
    cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    const int label_y = std::max(0, y1 - text_size.height - baseline - 4);
    cv::rectangle(output, cv::Rect(x1, label_y, text_size.width + 4,
                                   text_size.height + baseline + 4), 
                  color, cv::FILLED);
    
    cv::putText(output, label, cv::Point(x1 + 2, label_y + text_size.height + 2),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1,
                cv::LINE_AA);
  }
  return output;
}

} // namespace oneinfer
