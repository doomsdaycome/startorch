#ifndef STARTORCH_MACROS_DISPATCH_HPP_
#define STARTORCH_MACROS_DISPATCH_HPP_

#include "startorch/scalar/types.hpp"

#if defined(__STDCPP_FLOAT16_T__) && defined(__STDCPP_FLOAT128_T__)
#define STARTORCH_FORALL_SCALAR_TYPE(MACRO)      \
  MACRO(::startorch::ScalarType::kUndefined)     \
                                                 \
  MACRO(::startorch::ScalarType::kUnsignedInt8)  \
  MACRO(::startorch::ScalarType::kUnsignedInt16) \
  MACRO(::startorch::ScalarType::kUnsignedInt32) \
  MACRO(::startorch::ScalarType::kUnsignedInt64) \
                                                 \
  MACRO(::startorch::ScalarType::kInt8)          \
  MACRO(::startorch::ScalarType::kInt16)         \
  MACRO(::startorch::ScalarType::kInt32)         \
  MACRO(::startorch::ScalarType::kInt64)         \
                                                 \
  MACRO(::startorch::ScalarType::kFloat16)       \
  MACRO(::startorch::ScalarType::kFloat32)       \
  MACRO(::startorch::ScalarType::kFloat64)       \
  MACRO(::startorch::ScalarType::kFloat128)      \
                                                 \
  MACRO(::startorch::ScalarType::kOptionCount)
#else
#define STARTORCH_FORALL_SCALAR_TYPE(MACRO)      \
  MACRO(::startorch::ScalarType::kUndefined)     \
                                                 \
  MACRO(::startorch::ScalarType::kUnsignedInt8)  \
  MACRO(::startorch::ScalarType::kUnsignedInt16) \
  MACRO(::startorch::ScalarType::kUnsignedInt32) \
  MACRO(::startorch::ScalarType::kUnsignedInt64) \
                                                 \
  MACRO(::startorch::ScalarType::kInt8)          \
  MACRO(::startorch::ScalarType::kInt16)         \
  MACRO(::startorch::ScalarType::kInt32)         \
  MACRO(::startorch::ScalarType::kInt64)         \
                                                 \
  MACRO(::startorch::ScalarType::kFloat32)       \
  MACRO(::startorch::ScalarType::kFloat64)       \
                                                 \
  MACRO(::startorch::ScalarType::kOptionCount)
#endif

#if defined(__STDCPP_FLOAT16_T__) && defined(__STDCPP_FLOAT128_T__)
#define STARTORCH_FORALL_CPP_TYPE(MACRO) \
  MACRO(::startorch::Undefined)          \
                                         \
  MACRO(::startorch::UnsignedInt8)       \
  MACRO(::startorch::UnsignedInt16)      \
  MACRO(::startorch::UnsignedInt32)      \
  MACRO(::startorch::UnsignedInt64)      \
                                         \
  MACRO(::startorch::Int8)               \
  MACRO(::startorch::Int16)              \
  MACRO(::startorch::Int32)              \
  MACRO(::startorch::Int64)              \
                                         \
  MACRO(::startorch::Float16)            \
  MACRO(::startorch::Float32)            \
  MACRO(::startorch::Float64)            \
  MACRO(::startorch::Float128)
#else
#define STARTORCH_FORALL_CPP_TYPE(MACRO) \
  MACRO(::startorch::Undefined)          \
                                         \
  MACRO(::startorch::UnsignedInt8)       \
  MACRO(::startorch::UnsignedInt16)      \
  MACRO(::startorch::UnsignedInt32)      \
  MACRO(::startorch::UnsignedInt64)      \
                                         \
  MACRO(::startorch::Int8)               \
  MACRO(::startorch::Int16)              \
  MACRO(::startorch::Int32)              \
  MACRO(::startorch::Int64)              \
                                         \
  MACRO(::startorch::Float32)            \
  MACRO(::startorch::Float64)
#endif

#endif  // !STARTORCH_MACROS_DISPATCH_HPP_
