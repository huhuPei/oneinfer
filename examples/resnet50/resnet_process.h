#pragma once

#include <string>
#include <stdexcept>
#include <cstdint>
#include "oneinfer/shape.h"

namespace oneinfer {

class Ppm {
public:
  Ppm(int w, int h): width(w), height(h) { 
    data_.resize(static_cast<size_t>(width) * height * 3);
  }
  ~Ppm() = default;
  size_t Size() const { return data_.size(); }
  uint8_t* Data() { return data_.data(); }
  const uint8_t* Data() const { return data_.data(); }
  int width;
  int height;
private:
  std::vector<uint8_t> data_;
};

struct Classification {
  int class_id{-1};
  std::string class_name;
  float confidence{0.0f};
};

Ppm ReadPPMFile(const std::string& file_path);

void PreprocessPPM(const Ppm& pgm, float* input);

Classification GetClass(const float* output, const Shape& output_shape);

} // namespace oneinfer
