
#ifndef STARTORCH_SCALAR_DISPATCH_HPP_
#define STARTORCH_SCALAR_DISPATCH_HPP_

#include <utility>

#include "startorch/macros/scalar_traits.hpp"
#include "startorch/scalar/types.hpp"

#define STARTORCH_DISPATCH_SCALAR_TYPE(S, C, ...) \
  ::startorch::DispatchScalarType(                \
      S, [&]<typename C>() -> decltype(auto) { __VA_ARGS__; })

#define STARTORCH_DEF_DISPATCH_SCALAR_TYPE_CASE(S, C) \
  case S:                                             \
    return std::forward<Fn>(fn).template operator()<C>();

namespace startorch {

template <typename Fn>
decltype(auto) DispatchScalarType(ScalarType scalar_type, Fn&& fn) {
  switch (scalar_type) {
    STARTORCH_FORALL_SCALAR_TYPE_TO_CPP_TYPE(
        STARTORCH_DEF_DISPATCH_SCALAR_TYPE_CASE)

    default:
      break;
  }

  return std::forward<Fn>(fn).template operator()<Undefined>();
}

}  // namespace startorch

#undef STARTORCH_DISPATCH_SCALAR_TYPE_CASE

#endif  // !STARTORCH_SCALAR_DISPATCH_HPP_
