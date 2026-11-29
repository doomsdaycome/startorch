
#ifndef STARTORCH_SYSTEM_TEST_HPP_
#define STARTORCH_SYSTEM_TEST_HPP_

#include <gtest/gtest.h>

#include <array>

#include "startorch/common/literals.hpp"
#include "startorch/scalar/types.hpp"
#include "startorch/system/device.hpp"
#include "startorch/system/memory.hpp"
#include "startorch/system/types.hpp"

namespace startorch {
namespace {

struct SystemCase {
  SystemType type;
  UnsignedInt64 index;
};

constexpr auto kSystemCases = [] {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
  return std::array{
      SystemCase{SystemType::kHost, 0},
      SystemCase{SystemType::kDevice, 0},
  };
#else
  return std::array{
      SystemCase{SystemType::kHost, 0},
  };
#endif
}();

// Memory tests

void TestMemoryConstructor() {
  Memory m0;

  EXPECT_TRUE(m0.IsUndefined());
  EXPECT_FALSE(static_cast<bool>(m0));
  EXPECT_EQ(m0.GetSystemType(), SystemType::kUndefined);
  EXPECT_TRUE(m0.GetDefaultAllocator().IsUndefined());

#if STARTORCH_ENABLE_CUDA_TOOLKIT
  EXPECT_TRUE(m0.GetVirtualAllocator().IsUndefined());
#endif

  for (const auto& t0 : kSystemCases) {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
    Memory m1(1_MB, 1_MB, t0.type);
#else
    Memory m1(1_MB, t0.type);
#endif

    EXPECT_FALSE(m1.IsUndefined());
    EXPECT_TRUE(static_cast<bool>(m1));
    EXPECT_EQ(m1.GetSystemType(), t0.type);

    EXPECT_FALSE(m1.GetDefaultAllocator().IsUndefined());
    EXPECT_EQ(m1.GetDefaultAllocator().GetBuffer().GetBytes(), 1_MB);

#if STARTORCH_ENABLE_CUDA_TOOLKIT
    EXPECT_FALSE(m1.GetVirtualAllocator().IsUndefined());
    EXPECT_EQ(m1.GetVirtualAllocator().GetBuffer().GetBytes(), 1_MB);
#endif
  }
}

void TestMemoryOperatorBool() {
  Memory m0;

  EXPECT_FALSE(static_cast<bool>(m0));
  EXPECT_TRUE(!m0);

  for (const auto& t0 : kSystemCases) {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
    Memory m1(1_MB, 1_MB, t0.type);
#else
    Memory m1(1_MB, t0.type);
#endif

    EXPECT_TRUE(static_cast<bool>(m1));
    EXPECT_FALSE(!m1);
  }
}

void TestMemoryGetDefaultAllocator() {
  Memory m0;
  const Memory m1;

  EXPECT_TRUE(m0.GetDefaultAllocator().IsUndefined());
  EXPECT_TRUE(m1.GetDefaultAllocator().IsUndefined());

  for (const auto& t0 : kSystemCases) {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
    Memory m2(1_MB, 1_MB, t0.type);
    const Memory m3(1_MB, 1_MB, t0.type);
#else
    Memory m2(1_MB, t0.type);
    const Memory m3(1_MB, t0.type);
#endif

    EXPECT_FALSE(m2.GetDefaultAllocator().IsUndefined());
    EXPECT_FALSE(m3.GetDefaultAllocator().IsUndefined());

    EXPECT_EQ(m2.GetDefaultAllocator().GetBuffer().GetBytes(), 1_MB);
    EXPECT_EQ(m3.GetDefaultAllocator().GetBuffer().GetBytes(), 1_MB);
  }
}

#if STARTORCH_ENABLE_CUDA_TOOLKIT

void TestMemoryGetVirtualAllocator() {
  Memory m0;
  const Memory m1;

  EXPECT_TRUE(m0.GetVirtualAllocator().IsUndefined());
  EXPECT_TRUE(m1.GetVirtualAllocator().IsUndefined());

  for (const auto& t0 : kSystemCases) {
    Memory m2(1_MB, 1_MB, t0.type);
    const Memory m3(1_MB, 1_MB, t0.type);

    EXPECT_FALSE(m2.GetVirtualAllocator().IsUndefined());
    EXPECT_FALSE(m3.GetVirtualAllocator().IsUndefined());

    EXPECT_EQ(m2.GetVirtualAllocator().GetBuffer().GetBytes(), 1_MB);
    EXPECT_EQ(m3.GetVirtualAllocator().GetBuffer().GetBytes(), 1_MB);
  }
}

#endif

void TestMemoryGetSystemType() {
  Memory m0;
  const Memory m1;

  EXPECT_EQ(m0.GetSystemType(), SystemType::kUndefined);
  EXPECT_EQ(m1.GetSystemType(), SystemType::kUndefined);

  for (const auto& t0 : kSystemCases) {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
    Memory m2(1_MB, 1_MB, t0.type);
    const Memory m3(1_MB, 1_MB, t0.type);
#else
    Memory m2(1_MB, t0.type);
    const Memory m3(1_MB, t0.type);
#endif

    EXPECT_EQ(m2.GetSystemType(), t0.type);
    EXPECT_EQ(m3.GetSystemType(), t0.type);
  }
}

void TestMemoryIsUndefined() {
  Memory m0;

  EXPECT_TRUE(m0.IsUndefined());

  for (const auto& t0 : kSystemCases) {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
    Memory m1(1_MB, 1_MB, t0.type);
#else
    Memory m1(1_MB, t0.type);
#endif

    EXPECT_FALSE(m1.IsUndefined());
  }
}

void TestMemoryGetUndefined() {
  Memory& m0 = Memory::GetUndefined();
  const Memory& m1 = Memory::GetUndefined();

  EXPECT_TRUE(m0.IsUndefined());
  EXPECT_FALSE(static_cast<bool>(m0));

  EXPECT_EQ(m0.GetSystemType(), SystemType::kUndefined);
  EXPECT_TRUE(m0.GetDefaultAllocator().IsUndefined());

#if STARTORCH_ENABLE_CUDA_TOOLKIT
  EXPECT_TRUE(m0.GetVirtualAllocator().IsUndefined());
#endif

  EXPECT_EQ(&m0, &m1);
  EXPECT_EQ(&m0, &Memory::GetUndefined());
}

// Device tests

void TestDeviceConstructor() {
  Device d0;

  EXPECT_TRUE(d0.IsUndefined());
  EXPECT_FALSE(static_cast<bool>(d0));
  EXPECT_EQ(d0.GetIndex(), -1);
  EXPECT_EQ(d0.GetSystemType(), SystemType::kUndefined);
  EXPECT_TRUE(d0.GetMemory().IsUndefined());

  for (const auto& t0 : kSystemCases) {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
    Device d1(t0.index, 1_MB, 1_MB, t0.type);
#else
    Device d1(t0.index, 1_MB, t0.type);
#endif

    EXPECT_FALSE(d1.IsUndefined());
    EXPECT_TRUE(static_cast<bool>(d1));

    EXPECT_EQ(d1.GetIndex(), t0.index);
    EXPECT_EQ(d1.GetSystemType(), t0.type);

    EXPECT_FALSE(d1.GetMemory().IsUndefined());
    EXPECT_EQ(d1.GetMemory().GetSystemType(), t0.type);

    EXPECT_EQ(d1.GetMemory().GetDefaultAllocator().GetBuffer().GetBytes(),
              1_MB);

#if STARTORCH_ENABLE_CUDA_TOOLKIT
    EXPECT_EQ(d1.GetMemory().GetVirtualAllocator().GetBuffer().GetBytes(),
              1_MB);
#endif
  }
}

void TestDeviceOperatorBool() {
  Device d0;

  EXPECT_FALSE(static_cast<bool>(d0));
  EXPECT_TRUE(!d0);

  for (const auto& t0 : kSystemCases) {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
    Device d1(t0.index, 1_MB, 1_MB, t0.type);
#else
    Device d1(t0.index, 1_MB, t0.type);
#endif

    EXPECT_TRUE(static_cast<bool>(d1));
    EXPECT_FALSE(!d1);
  }
}

void TestDeviceGetIndex() {
  Device d0;
  const Device d1;

  EXPECT_EQ(d0.GetIndex(), -1);
  EXPECT_EQ(d1.GetIndex(), -1);

  for (const auto& t0 : kSystemCases) {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
    Device d2(t0.index, 1_MB, 1_MB, t0.type);
    const Device d3(t0.index, 1_MB, 1_MB, t0.type);
#else
    Device d2(t0.index, 1_MB, t0.type);
    const Device d3(t0.index, 1_MB, t0.type);
#endif

    EXPECT_EQ(d2.GetIndex(), t0.index);
    EXPECT_EQ(d3.GetIndex(), t0.index);
  }
}

void TestDeviceGetMemory() {
  Device d0;
  const Device d1;

  EXPECT_TRUE(d0.GetMemory().IsUndefined());
  EXPECT_TRUE(d1.GetMemory().IsUndefined());

  for (const auto& t0 : kSystemCases) {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
    Device d2(t0.index, 1_MB, 1_MB, t0.type);
    const Device d3(t0.index, 1_MB, 1_MB, t0.type);
#else
    Device d2(t0.index, 1_MB, t0.type);
    const Device d3(t0.index, 1_MB, t0.type);
#endif

    EXPECT_FALSE(d2.GetMemory().IsUndefined());
    EXPECT_FALSE(d3.GetMemory().IsUndefined());

    EXPECT_EQ(d2.GetMemory().GetSystemType(), t0.type);
    EXPECT_EQ(d3.GetMemory().GetSystemType(), t0.type);

    EXPECT_EQ(d2.GetMemory().GetDefaultAllocator().GetBuffer().GetBytes(),
              1_MB);

    EXPECT_EQ(d3.GetMemory().GetDefaultAllocator().GetBuffer().GetBytes(),
              1_MB);
  }
}

void TestDeviceGetSystemType() {
  Device d0;
  const Device d1;

  EXPECT_EQ(d0.GetSystemType(), SystemType::kUndefined);
  EXPECT_EQ(d1.GetSystemType(), SystemType::kUndefined);

  for (const auto& t0 : kSystemCases) {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
    Device d2(t0.index, 1_MB, 1_MB, t0.type);
    const Device d3(t0.index, 1_MB, 1_MB, t0.type);
#else
    Device d2(t0.index, 1_MB, t0.type);
    const Device d3(t0.index, 1_MB, t0.type);
#endif

    EXPECT_EQ(d2.GetSystemType(), t0.type);
    EXPECT_EQ(d3.GetSystemType(), t0.type);
  }
}

void TestDeviceIsUndefined() {
  Device d0;

  EXPECT_TRUE(d0.IsUndefined());

  for (const auto& t0 : kSystemCases) {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
    Device d1(t0.index, 1_MB, 1_MB, t0.type);
#else
    Device d1(t0.index, 1_MB, t0.type);
#endif

    EXPECT_FALSE(d1.IsUndefined());
  }
}

void TestDeviceGetUndefined() {
  Device& d0 = Device::GetUndefined();
  const Device& d1 = Device::GetUndefined();

  EXPECT_TRUE(d0.IsUndefined());
  EXPECT_FALSE(static_cast<bool>(d0));

  EXPECT_EQ(d0.GetIndex(), -1);
  EXPECT_EQ(d0.GetSystemType(), SystemType::kUndefined);
  EXPECT_TRUE(d0.GetMemory().IsUndefined());

  EXPECT_EQ(&d0, &d1);
  EXPECT_EQ(&d0, &Device::GetUndefined());
}

}  // namespace

// Memory tests

TEST(MemoryTest, ConstructorTest) { TestMemoryConstructor(); }
TEST(MemoryTest, OperatorBoolTest) { TestMemoryOperatorBool(); }
TEST(MemoryTest, GetSystemTypeTest) { TestMemoryGetSystemType(); }
TEST(MemoryTest, IsUndefinedTest) { TestMemoryIsUndefined(); }
TEST(MemoryTest, GetUndefinedTest) { TestMemoryGetUndefined(); }
TEST(MemoryTest, GetDefaultAllocatorTest) { TestMemoryGetDefaultAllocator(); }
#if STARTORCH_ENABLE_CUDA_TOOLKIT
TEST(MemoryTest, GetVirtualAllocatorTest) { TestMemoryGetVirtualAllocator(); }
#endif

// Device tests

TEST(DeviceTest, ConstructorTest) { TestDeviceConstructor(); }
TEST(DeviceTest, OperatorBoolTest) { TestDeviceOperatorBool(); }
TEST(DeviceTest, GetIndexTest) { TestDeviceGetIndex(); }
TEST(DeviceTest, GetMemoryTest) { TestDeviceGetMemory(); }
TEST(DeviceTest, GetSystemTypeTest) { TestDeviceGetSystemType(); }
TEST(DeviceTest, IsUndefinedTest) { TestDeviceIsUndefined(); }
TEST(DeviceTest, GetUndefinedTest) { TestDeviceGetUndefined(); }

}  // namespace startorch

#endif  // !STARTORCH_SYSTEM_TEST_HPP_
