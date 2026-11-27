#include "startorch/common/literals.hpp"

#include "startorch/scalar/types.hpp"

namespace startorch {

UnsignedInt64 operator""_KB(unsigned long long size) {
  return static_cast<UnsignedInt64>(size) << 10;
}

UnsignedInt64 operator""_MB(unsigned long long size) {
  return static_cast<UnsignedInt64>(size) << 20;
}

UnsignedInt64 operator""_GB(unsigned long long size) {
  return static_cast<UnsignedInt64>(size) << 30;
}

}  // namespace startorch
