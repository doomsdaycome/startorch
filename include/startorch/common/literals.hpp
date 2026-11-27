#ifndef STARTORCH_COMMON_LITERALS_HPP_
#define STARTORCH_COMMON_LITERALS_HPP_

#include "startorch/scalar/types.hpp"

namespace startorch {

UnsignedInt64 operator""_KB(unsigned long long size);
UnsignedInt64 operator""_MB(unsigned long long size);
UnsignedInt64 operator""_GB(unsigned long long size);

}  // namespace startorch

#endif  // !STARTORCH_COMMON_LITERALS_HPP_
