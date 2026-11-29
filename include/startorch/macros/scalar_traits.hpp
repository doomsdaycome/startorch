#ifndef STARTORCH_MACROS_TRAITS_HPP_
#define STARTORCH_MACROS_TRAITS_HPP_

#include "startorch/scalar/types.hpp"

#if defined(__STDCPP_FLOAT16_T__) && defined(__STDCPP_FLOAT128_T__)
#define STARTORCH_FORALL_SCALAR_TYPE_TO_CPP_TYPE(MACRO)                      \
  MACRO(::startorch::ScalarType::kUndefined, ::startorch::Undefined)         \
                                                                             \
  MACRO(::startorch::ScalarType::kUnsignedInt8, ::startorch::UnsignedInt8)   \
  MACRO(::startorch::ScalarType::kUnsignedInt16, ::startorch::UnsignedInt16) \
  MACRO(::startorch::ScalarType::kUnsignedInt32, ::startorch::UnsignedInt32) \
  MACRO(::startorch::ScalarType::kUnsignedInt64, ::startorch::UnsignedInt64) \
                                                                             \
  MACRO(::startorch::ScalarType::kInt8, ::startorch::Int8)                   \
  MACRO(::startorch::ScalarType::kInt16, ::startorch::Int16)                 \
  MACRO(::startorch::ScalarType::kInt32, ::startorch::Int32)                 \
  MACRO(::startorch::ScalarType::kInt64, ::startorch::Int64)                 \
                                                                             \
  MACRO(::startorch::ScalarType::kFloat16, ::startorch::Float16)             \
  MACRO(::startorch::ScalarType::kFloat32, ::startorch::Float32)             \
  MACRO(::startorch::ScalarType::kFloat64, ::startorch::Float64)             \
  MACRO(::startorch::ScalarType::kFloat128, ::startorch::Float128)           \
                                                                             \
  MACRO(::startorch::ScalarType::kOptionCount, ::startorch::Undefined)
#else
#define STARTORCH_FORALL_SCALAR_TYPE_TO_CPP_TYPE(MACRO)                      \
  MACRO(::startorch::ScalarType::kUndefined, ::startorch::Undefined)         \
                                                                             \
  MACRO(::startorch::ScalarType::kUnsignedInt8, ::startorch::UnsignedInt8)   \
  MACRO(::startorch::ScalarType::kUnsignedInt16, ::startorch::UnsignedInt16) \
  MACRO(::startorch::ScalarType::kUnsignedInt32, ::startorch::UnsignedInt32) \
  MACRO(::startorch::ScalarType::kUnsignedInt64, ::startorch::UnsignedInt64) \
                                                                             \
  MACRO(::startorch::ScalarType::kInt8, ::startorch::Int8)                   \
  MACRO(::startorch::ScalarType::kInt16, ::startorch::Int16)                 \
  MACRO(::startorch::ScalarType::kInt32, ::startorch::Int32)                 \
  MACRO(::startorch::ScalarType::kInt64, ::startorch::Int64)                 \
                                                                             \
  MACRO(::startorch::ScalarType::kFloat32, ::startorch::Float32)             \
  MACRO(::startorch::ScalarType::kFloat64, ::startorch::Float64)             \
                                                                             \
  MACRO(::startorch::ScalarType::kOptionCount, ::startorch::Undefined)
#endif

#if defined(__STDCPP_FLOAT16_T__) && defined(__STDCPP_FLOAT128_T__)
#define STARTORCH_FORALL_CPP_TYPE_TO_SCALAR_TYPE(MACRO)                      \
  MACRO(::startorch::Undefined, ::startorch::ScalarType::kUndefined)         \
                                                                             \
  MACRO(::startorch::UnsignedInt8, ::startorch::ScalarType::kUnsignedInt8)   \
  MACRO(::startorch::UnsignedInt16, ::startorch::ScalarType::kUnsignedInt16) \
  MACRO(::startorch::UnsignedInt32, ::startorch::ScalarType::kUnsignedInt32) \
  MACRO(::startorch::UnsignedInt64, ::startorch::ScalarType::kUnsignedInt64) \
                                                                             \
  MACRO(::startorch::Int8, ::startorch::ScalarType::kInt8)                   \
  MACRO(::startorch::Int16, ::startorch::ScalarType::kInt16)                 \
  MACRO(::startorch::Int32, ::startorch::ScalarType::kInt32)                 \
  MACRO(::startorch::Int64, ::startorch::ScalarType::kInt64)                 \
                                                                             \
  MACRO(::startorch::Float16, ::startorch::ScalarType::kFloat16)             \
  MACRO(::startorch::Float32, ::startorch::ScalarType::kFloat32)             \
  MACRO(::startorch::Float64, ::startorch::ScalarType::kFloat64)             \
  MACRO(::startorch::Float128, ::startorch::ScalarType::kFloat128)
#else
#define STARTORCH_FORALL_CPP_TYPE_TO_SCALAR_TYPE(MACRO)                      \
  MACRO(::startorch::Undefined, ::startorch::ScalarType::kUndefined)         \
                                                                             \
  MACRO(::startorch::UnsignedInt8, ::startorch::ScalarType::kUnsignedInt8)   \
  MACRO(::startorch::UnsignedInt16, ::startorch::ScalarType::kUnsignedInt16) \
  MACRO(::startorch::UnsignedInt32, ::startorch::ScalarType::kUnsignedInt32) \
  MACRO(::startorch::UnsignedInt64, ::startorch::ScalarType::kUnsignedInt64) \
                                                                             \
  MACRO(::startorch::Int8, ::startorch::ScalarType::kInt8)                   \
  MACRO(::startorch::Int16, ::startorch::ScalarType::kInt16)                 \
  MACRO(::startorch::Int32, ::startorch::ScalarType::kInt32)                 \
  MACRO(::startorch::Int64, ::startorch::ScalarType::kInt64)                 \
                                                                             \
  MACRO(::startorch::Float32, ::startorch::ScalarType::kFloat32)             \
  MACRO(::startorch::Float64, ::startorch::ScalarType::kFloat64)
#endif

#endif  // !STARTORCH_MACROS_TRAITS_HPP_
