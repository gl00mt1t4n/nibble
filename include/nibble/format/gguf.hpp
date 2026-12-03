#pragma once

// In-memory description of a parsed GGUF v3 file. Tensor bytes stay in the mapping.

#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "nibble/core/types.hpp"

namespace nibble {

enum class GgufValueType : std::uint32_t {
  u8 = 0,
  i8 = 1,
  u16 = 2,
  i16 = 3,
  u32 = 4,
  i32 = 5,
  f32 = 6,
  boolean = 7,
  string = 8,
  array = 9,
  u64 = 10,
  i64 = 11,
  f64 = 12,
};

// Integers widen to 64 bits and floats to double; `wire_type` keeps the stored type.
// Nested arrays are skipped safely and kept as std::monostate.
using GgufData = std::variant<std::monostate, std::uint64_t, std::int64_t, double, bool, std::string,
                              std::vector<std::uint64_t>, std::vector<std::int64_t>, std::vector<double>,
                              std::vector<bool>, std::vector<std::string>>;

struct GgufValue {
  GgufValueType wire_type = GgufValueType::u8;
  GgufValueType element_type = GgufValueType::u8;  // meaningful for arrays only
  GgufData data;
};

struct GgufMetadataEntry {
  std::string key;
  GgufValue value;
};

struct GgufTensorInfo {
  std::string name;
  TensorShape shape;
  ElementType type = ElementType::F32;
  ByteOffset data_offset = 0;  // absolute offset in the file
  ByteCount data_bytes = 0;
};

struct GgufDocument {
  std::uint32_t version = 0;
  std::uint32_t alignment = 32;
  std::vector<GgufMetadataEntry> metadata;
  std::vector<GgufTensorInfo> tensors;
  ByteOffset tensor_data_offset = 0;
};

}  // namespace nibble
