#include "runtime/buffer.h"
#include <stdexcept>
#include "runtime/generic_buffer.h"

namespace oneinfer {

namespace {

struct HostAllocate {
  void operator()(void** ptr, size_t size) {
    if((*ptr = malloc(size)) == nullptr) {
      throw std::bad_alloc();
    }
  }
};

struct HostFree {
  void operator()(void* ptr) {
    free(ptr);
  }
};

using PageableHostBuffer = GenericBuffer<HostAllocate, HostFree>;

} // namespace 

class HostBuffer: public Buffer {
  public:
  HostBuffer(size_t size): size_(size), buffer_(size_) { }

  virtual char* Data() { return buffer_.Data(); }

  virtual char* DevData() { return nullptr; }
  
  virtual size_t Size() { return size_; }
  
  private:
  size_t size_;
  PageableHostBuffer buffer_;
};

Buffer* NewHostBuffer(size_t bytes) {
  return new HostBuffer(bytes);
}

} // namespace oneinfer
