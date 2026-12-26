#include <cassert>
#include <cstring>
#include <cerrno>
#include "resnet_process.h"

namespace oneinfer {

Ppm ReadPPMFile(const std::string& file_path) {
  FILE* file = fopen(file_path.c_str(), "rb");
  if (file == nullptr) {
    throw std::runtime_error(file_path + ": " + strerror(errno)); 
  }
  char magic[8], w[32], h[32], max[32];
  fscanf(file, "%7s %31s %31s %31s", magic, w, h, max);
  if (fseek(file, 1, SEEK_CUR) != 0) {
    fclose(file);
    throw std::runtime_error(file_path + ": "+ strerror(errno)); 
  }
  Ppm ppm{atoi(w), atoi(h)};
  size_t byte_count = ppm.Size();
  if (size_t n = fread(ppm.Data(), 1, byte_count, file) < byte_count) {
    fclose(file);
    throw std::runtime_error(file_path + ": " + "partial read." + strerror(errno)); 
  }
  return ppm;
}

// hwc -> chw
// The model ResNet50.onnx from Tensort Sample Data, and it was converted from caffee that trains 
// model using bgr image. So don't need do bgr -> rgb.
void PreprocessPPM(const Ppm& ppm, float* input) {
  int height = ppm.height;
  int width = ppm.width;
  const size_t plane_stride = static_cast<size_t>(height) * width;
  
  float* chB = input;
  float* chG = chB + plane_stride;
  float* chR = chG + plane_stride;

  const uint8_t* src_data = ppm.Data();
  for (int y = 0; y < height; ++y) {   
    for (int x = 0; x < width; ++x) {
      assert(y * width + x < height * width * 3);
      assert(y * width * 3 + x * 3 + 2 < height * width * 3);
      chB[y * width + x] = src_data[y * width * 3 + x * 3 + 0] / 255.0f;
      chG[y * width + x] = src_data[y * width * 3 + x * 3 + 1] / 255.0f;
      chR[y * width + x] = src_data[y * width * 3 + x * 3 + 2] / 255.0f;
    }
  }
}

Classification GetClass(const float* output, const Shape& output_shape) {
  int num_class = output_shape[1];
  
  float max_score = 0.0f;
  int pred_class_id = -1;
  for (int i = 0; i < num_class; ++i) {
    if (output[i] > max_score) {
      max_score = output[i];
      pred_class_id = i;
    }
  }
  return {pred_class_id, std::to_string(pred_class_id), max_score};
}

} // namespace oneinfer 
