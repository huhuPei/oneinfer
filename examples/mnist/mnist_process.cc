#include "mnist_process.h"

#include <cstdint>
#include <cstring>
#include <cerrno>
#include <cmath>
#include <numeric>
#include "oneinfer/shape.h"

namespace oneinfer {

Pgm ReadPGMFile(const std::string& file_path) {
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
  Pgm pgm{atoi(w), atoi(h)};
  size_t byte_count = pgm.Size();
  if (size_t n = fread(pgm.Data(), 1, byte_count, file) < byte_count) {
    fclose(file);
    throw std::runtime_error(file_path + ": " + "partial read." + strerror(errno)); 
  }
  return pgm;
}

void PreprocessPGM(const Pgm& pgm, float* input) {
  const uint8_t* src_data = pgm.Data();
  for (int i = 0; i < pgm.Size(); ++i) {
    input[i] = 1 - src_data[i] / 255.0f;
  }
}

Classification GetClassWithSoftmax(const float* output, const Shape& output_shape) {
  int num_class = output_shape[1];
  float exp_sum = std::accumulate(output, output+num_class, 0.0f, [](float acc, float f){
    return acc + expf(f);
  });
  float max_score = 0.0f;
  int pred_class_id = -1;
  for (int i = 0; i < num_class; ++i) {
    if (output[i] > max_score) {
      max_score = output[i];
      pred_class_id = i;
    }
  }
  return {pred_class_id, std::to_string(pred_class_id), expf(max_score) / exp_sum};
}

} // namespace oneinfer
