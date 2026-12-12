#pragma once

namespace oneinfer {

class Buffer {
 public:
  Buffer() = default;
  virtual ~Buffer() = default;
  virtual char* Data() = 0;
  virtual char* DevData() = 0;
  virtual size_t Size() = 0;

  Buffer(const Buffer&) = delete;
  void operator=(const Buffer&) = delete;

};

extern Buffer* NewCudaBuffer(size_t);
extern Buffer* NewRawHostBuffer(size_t);

} // namespace oneinfer
