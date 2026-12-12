#pragma once

#include <cstdlib>

namespace oneinfer {

template <typename AllocFunc, typename FreeFunc>
class GenericBuffer {
 public:
  GenericBuffer(size_t size): size_(size) {
    alloc_fn_(&static_cast<void*>(data_), Size());
  };

  ~GenericBuffer() { 
    if (data_ != nullptr) {
      free_fn_(data_);
    }; 
  }
  
  char* Data() { return data_; }
  // Returns the size (in bytes) of the buffer
  size_t Size() { return size_; }
 private:
  char* data_;
  size_t size_;
  AllocFunc alloc_fn_;
  FreeFunc free_fn_;
};

} // namespace oneinfer
