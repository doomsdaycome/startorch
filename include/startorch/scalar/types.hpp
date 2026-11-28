#ifndef STARTORCH_SCALAR_TYPES_HPP_
#define STARTORCH_SCALAR_TYPES_HPP_

#include <cstdint>
#include <variant>

#if __has_include(<stdfloat>)
#include <stdfloat>
#endif

namespace startorch {

using Undefined = std::monostate;

using UnsignedInt8 = std::uint8_t;
using UnsignedInt16 = std::uint16_t;
using UnsignedInt32 = std::uint32_t;
using UnsignedInt64 = std::uint64_t;

using Int8 = std::int8_t;
using Int16 = std::int16_t;
using Int32 = std::int32_t;
using Int64 = std::int64_t;

#if defined(__STDCPP_FLOAT16_T__) && defined(__STDCPP_FLOAT128_T__)
using Float16 = std::float16_t;
using Float128 = std::float128_t;
#endif

#if defined(__STDCPP_FLOAT32_T__) && defined(__STDCPP_FLOAT64_T__)
using Float32 = std::float32_t;
using Float64 = std::float64_t;
#else
using Float32 = float;
using Float64 = double;
#endif

using CPPType =
    std::variant<Undefined, UnsignedInt8, UnsignedInt16, UnsignedInt32,
                 UnsignedInt64, Int8, Int16, Int32, Int64

#if defined(__STDCPP_FLOAT16_T__)
                 ,
                 Float16
#endif

                 ,
                 Float32, Float64

#if defined(__STDCPP_FLOAT128_T__)
                 ,
                 Float128
#endif

                 >;

enum class ScalarType : UnsignedInt8 {
  kUndefined = 0,

  kUnsignedInt8,
  kUnsignedInt16,
  kUnsignedInt32,
  kUnsignedInt64,

  kInt8,
  kInt16,
  kInt32,
  kInt64,

#if defined(__STDCPP_FLOAT16_T__)
  kFloat16,
#endif

  kFloat32,
  kFloat64,

#if defined(__STDCPP_FLOAT128_T__)
  kFloat128,
#endif

  kOptionCount
};

}  // namespace startorch

#endif  // !STARTORCH_SCALAR_TYPES_HPP_
