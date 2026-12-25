#pragma once

#include <vector>
#include <limits>
#include <cstdint>
#include <stdexcept>
#include <cassert>

namespace oneinfer {

using Shape32 = std::vector<int32_t>;
using Shape64 = std::vector<int64_t>;
using Shape = Shape32;

inline size_t Volume(const Shape& shape) {
  std::size_t vol = 1;
  for (int32_t dim : shape) {
    assert(dim > 0 && "Tensor shape contains dynamic or zero dim.");
    assert(vol <= std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(dim) &&
           "Tensor shape volume overflowed.");
    vol *= static_cast<std::size_t>(dim);
  }
  return vol;
}

} // namespace oneinfer
