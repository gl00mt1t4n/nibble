#include "nibble/format/gguf_reader.hpp"

#include <unordered_set>

#include "nibble/core/checked_math.hpp"
#include "nibble/io/binary_reader.hpp"

namespace nibble {

namespace {

constexpr std::uint32_t kGgufMagic = 0x46554747;  // "GGUF" read as little-endian u32
constexpr std::uint32_t kGgufVersion = 3;
constexpr std::uint32_t kDefaultAlignment = 32;
constexpr int kMaxArrayNesting = 4;

Status corrupt(std::string message) { return {StatusCode::corrupt_format, std::move(message)}; }

// ggml type ids from ggml.h, named so an unsupported file says what it contains.
std::string ggml_type_name(std::uint32_t id) {
  static constexpr const char *kNames[] = {
      "F32",     "F16",    "Q4_0",   "Q4_1",    "Q4_2",   "Q4_3",   "Q5_0",   "Q5_1",  "Q8_0",   "Q8_1",
      "Q2_K",    "Q3_K",   "Q4_K",   "Q5_K",    "Q6_K",   "Q8_K",   "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S",
      "IQ4_NL",  "IQ3_S",  "IQ2_S",  "IQ4_XS",  "I8",     "I16",    "I32",    "I64",   "F64",    "IQ1_M",
      "BF16"};
  if (id < std::size(kNames)) return kNames[id];
  return "ggml type " + std::to_string(id);
}

std::optional<ElementType> element_type_from_ggml(std::uint32_t id) {
  switch (id) {
    case 0: return ElementType::F32;
    case 1: return ElementType::F16;
    case 2: return ElementType::Q4_0;
    default: return std::nullopt;
  }
}

bool is_known_value_type(std::uint32_t raw) { return raw <= static_cast<std::uint32_t>(GgufValueType::f64); }

// Reads one scalar of `type` into the widened representation.
Result<GgufData> read_scalar(BinaryReader &reader, GgufValueType type) {
  switch (type) {
    case GgufValueType::u8: { NIBBLE_ASSIGN_OR_RETURN(auto v, reader.read<std::uint8_t>()); return GgufData(std::uint64_t{v}); }
    case GgufValueType::u16: { NIBBLE_ASSIGN_OR_RETURN(auto v, reader.read<std::uint16_t>()); return GgufData(std::uint64_t{v}); }
    case GgufValueType::u32: { NIBBLE_ASSIGN_OR_RETURN(auto v, reader.read<std::uint32_t>()); return GgufData(std::uint64_t{v}); }
    case GgufValueType::u64: { NIBBLE_ASSIGN_OR_RETURN(auto v, reader.read<std::uint64_t>()); return GgufData(v); }
    case GgufValueType::i8: { NIBBLE_ASSIGN_OR_RETURN(auto v, reader.read<std::int8_t>()); return GgufData(std::int64_t{v}); }
    case GgufValueType::i16: { NIBBLE_ASSIGN_OR_RETURN(auto v, reader.read<std::int16_t>()); return GgufData(std::int64_t{v}); }
    case GgufValueType::i32: { NIBBLE_ASSIGN_OR_RETURN(auto v, reader.read<std::int32_t>()); return GgufData(std::int64_t{v}); }
    case GgufValueType::i64: { NIBBLE_ASSIGN_OR_RETURN(auto v, reader.read<std::int64_t>()); return GgufData(v); }
    case GgufValueType::f32: { NIBBLE_ASSIGN_OR_RETURN(auto v, reader.read<float>()); return GgufData(double{v}); }
    case GgufValueType::f64: { NIBBLE_ASSIGN_OR_RETURN(auto v, reader.read<double>()); return GgufData(v); }
    case GgufValueType::boolean: {
      NIBBLE_ASSIGN_OR_RETURN(auto v, reader.read<std::uint8_t>());
      if (v > 1) return corrupt("bool value " + std::to_string(v) + " at offset " + std::to_string(reader.offset() - 1));
      return GgufData(v == 1);
    }
    case GgufValueType::string: { NIBBLE_ASSIGN_OR_RETURN(auto v, reader.read_string()); return GgufData(std::move(v)); }
    case GgufValueType::array: break;
  }
  return Status{StatusCode::internal, "read_scalar called with array type"};
}

template <typename Element>
Result<GgufData> read_typed_array(BinaryReader &reader, GgufValueType type, std::uint64_t count) {
  std::vector<Element> values;
  values.reserve(count);
  for (std::uint64_t i = 0; i < count; ++i) {
    NIBBLE_ASSIGN_OR_RETURN(GgufData item, read_scalar(reader, type));
    values.push_back(std::get<Element>(std::move(item)));
  }
  return GgufData(std::move(values));
}

Result<GgufValue> read_value(BinaryReader &reader, GgufValueType type, int depth);

Result<GgufValue> read_array(BinaryReader &reader, int depth) {
  NIBBLE_ASSIGN_OR_RETURN(const std::uint32_t raw_element, reader.read<std::uint32_t>());
  NIBBLE_ASSIGN_OR_RETURN(const std::uint64_t count, reader.read<std::uint64_t>());
  if (!is_known_value_type(raw_element)) return corrupt("unknown array element type " + std::to_string(raw_element));
  // Every element occupies at least one byte, so a larger count cannot be honest.
  if (count > reader.remaining()) return corrupt("array of " + std::to_string(count) + " elements exceeds the file");

  const auto element = static_cast<GgufValueType>(raw_element);
  GgufValue value{GgufValueType::array, element, {}};
  switch (element) {
    case GgufValueType::u8: case GgufValueType::u16: case GgufValueType::u32: case GgufValueType::u64: {
      NIBBLE_ASSIGN_OR_RETURN(value.data, read_typed_array<std::uint64_t>(reader, element, count));
      break;
    }
    case GgufValueType::i8: case GgufValueType::i16: case GgufValueType::i32: case GgufValueType::i64: {
      NIBBLE_ASSIGN_OR_RETURN(value.data, read_typed_array<std::int64_t>(reader, element, count));
      break;
    }
    case GgufValueType::f32: case GgufValueType::f64: {
      NIBBLE_ASSIGN_OR_RETURN(value.data, read_typed_array<double>(reader, element, count));
      break;
    }
    case GgufValueType::boolean: {
      NIBBLE_ASSIGN_OR_RETURN(value.data, read_typed_array<bool>(reader, element, count));
      break;
    }
    case GgufValueType::string: {
      NIBBLE_ASSIGN_OR_RETURN(value.data, read_typed_array<std::string>(reader, element, count));
      break;
    }
    case GgufValueType::array:  // nested arrays: parse to stay in sync, keep nothing
      for (std::uint64_t i = 0; i < count; ++i) {
        NIBBLE_ASSIGN_OR_RETURN([[maybe_unused]] GgufValue skipped, read_value(reader, element, depth + 1));
      }
      break;
  }
  return value;
}

Result<GgufValue> read_value(BinaryReader &reader, GgufValueType type, int depth) {
  if (depth > kMaxArrayNesting) return corrupt("metadata arrays nested too deeply");
  if (type == GgufValueType::array) return read_array(reader, depth);
  NIBBLE_ASSIGN_OR_RETURN(GgufData data, read_scalar(reader, type));
  return GgufValue{type, type, std::move(data)};
}

Result<GgufTensorInfo> read_tensor_info(BinaryReader &reader) {
  GgufTensorInfo info;
  NIBBLE_ASSIGN_OR_RETURN(info.name, reader.read_string());
  NIBBLE_ASSIGN_OR_RETURN(const std::uint32_t rank, reader.read<std::uint32_t>());
  if (rank == 0 || rank > kMaxTensorRank) {
    return corrupt("tensor '" + info.name + "' has rank " + std::to_string(rank));
  }
  info.shape.rank = rank;
  std::uint64_t elements = 1;
  for (std::uint32_t i = 0; i < rank; ++i) {
    NIBBLE_ASSIGN_OR_RETURN(info.shape.dimensions[i], reader.read<std::uint64_t>());
    if (info.shape.dimensions[i] == 0) return corrupt("tensor '" + info.name + "' has a zero dimension");
    const auto product = checked_mul(elements, info.shape.dimensions[i]);
    if (!product) return corrupt("tensor '" + info.name + "' element count overflows");
    elements = *product;
  }

  NIBBLE_ASSIGN_OR_RETURN(const std::uint32_t ggml_type, reader.read<std::uint32_t>());
  const auto type = element_type_from_ggml(ggml_type);
  if (!type) {
    return Status{StatusCode::unsupported,
                  "tensor '" + info.name + "' has type " + ggml_type_name(ggml_type) + "; nibble executes F32, F16, Q4_0"};
  }
  info.type = *type;
  if (info.shape.dimensions[0] % element_type_block_elements(info.type) != 0) {
    return corrupt("tensor '" + info.name + "' rows are not a whole number of " +
                   std::string(element_type_name(info.type)) + " blocks");
  }
  const auto bytes = element_type_bytes(info.type, elements);
  if (!bytes) return corrupt("tensor '" + info.name + "' byte size overflows");
  info.data_bytes = *bytes;

  NIBBLE_ASSIGN_OR_RETURN(info.data_offset, reader.read<std::uint64_t>());  // relative until rebased
  return info;
}

}  // namespace

Result<GgufDocument> GgufReader::parse(ConstBytes file_bytes) {
  BinaryReader reader(file_bytes);
  GgufDocument doc;

  NIBBLE_ASSIGN_OR_RETURN(const std::uint32_t magic, reader.read<std::uint32_t>());
  if (magic != kGgufMagic) return corrupt("missing GGUF magic");
  NIBBLE_ASSIGN_OR_RETURN(doc.version, reader.read<std::uint32_t>());
  if (doc.version != kGgufVersion) {
    // A big-endian v3 file reads its version byte-swapped, which lands here too.
    return Status{StatusCode::unsupported, "GGUF version " + std::to_string(doc.version) + " (nibble reads little-endian v3)"};
  }
  NIBBLE_ASSIGN_OR_RETURN(const std::uint64_t tensor_count, reader.read<std::uint64_t>());
  NIBBLE_ASSIGN_OR_RETURN(const std::uint64_t metadata_count, reader.read<std::uint64_t>());
  if (tensor_count > reader.remaining() || metadata_count > reader.remaining()) {
    return corrupt("header counts exceed the file size");
  }

  doc.metadata.reserve(metadata_count);
  for (std::uint64_t i = 0; i < metadata_count; ++i) {
    GgufMetadataEntry entry;
    NIBBLE_ASSIGN_OR_RETURN(entry.key, reader.read_string());
    NIBBLE_ASSIGN_OR_RETURN(const std::uint32_t raw_type, reader.read<std::uint32_t>());
    if (!is_known_value_type(raw_type)) {
      return corrupt("metadata '" + entry.key + "' has unknown value type " + std::to_string(raw_type));
    }
    NIBBLE_ASSIGN_OR_RETURN(entry.value, read_value(reader, static_cast<GgufValueType>(raw_type), 0));
    doc.metadata.push_back(std::move(entry));
  }

  if (has_key(doc, "general.alignment")) {
    NIBBLE_ASSIGN_OR_RETURN(const std::uint64_t alignment, find_u64(doc, "general.alignment"));
    if (alignment == 0 || alignment % 8 != 0 || alignment > UINT32_MAX) {
      return corrupt("general.alignment " + std::to_string(alignment) + " is not a positive multiple of 8");
    }
    doc.alignment = static_cast<std::uint32_t>(alignment);
  } else {
    doc.alignment = kDefaultAlignment;
  }

  doc.tensors.reserve(tensor_count);
  std::unordered_set<std::string> names;
  for (std::uint64_t i = 0; i < tensor_count; ++i) {
    NIBBLE_ASSIGN_OR_RETURN(GgufTensorInfo info, read_tensor_info(reader));
    if (!names.insert(info.name).second) return corrupt("duplicate tensor '" + info.name + "'");
    doc.tensors.push_back(std::move(info));
  }

  const auto data_start = align_up(reader.offset(), doc.alignment);
  if (!data_start || *data_start > file_bytes.size()) return corrupt("tensor data section starts past the file");
  doc.tensor_data_offset = *data_start;

  for (GgufTensorInfo &info : doc.tensors) {
    if (info.data_offset % doc.alignment != 0) {
      return corrupt("tensor '" + info.name + "' offset " + std::to_string(info.data_offset) + " is not " +
                     std::to_string(doc.alignment) + "-byte aligned");
    }
    const auto begin = checked_add(doc.tensor_data_offset, info.data_offset);
    const auto end = begin ? checked_add(*begin, info.data_bytes) : std::nullopt;
    if (!end || *end > file_bytes.size()) return corrupt("tensor '" + info.name + "' ends past the file");
    info.data_offset = *begin;
  }
  return doc;
}

namespace {

Result<const GgufValue *> find_value(const GgufDocument &doc, std::string_view key) {
  for (const GgufMetadataEntry &entry : doc.metadata) {
    if (entry.key == key) return &entry.value;
  }
  return Status{StatusCode::corrupt_format, "missing metadata key '" + std::string(key) + "'"};
}

Status wrong_type(std::string_view key, std::string_view expected) {
  return {StatusCode::corrupt_format, "metadata '" + std::string(key) + "' is not " + std::string(expected)};
}

template <typename T>
Result<T> find_alternative(const GgufDocument &doc, std::string_view key, std::string_view expected) {
  NIBBLE_ASSIGN_OR_RETURN(const GgufValue *value, find_value(doc, key));
  if (const T *typed = std::get_if<T>(&value->data)) return *typed;
  return wrong_type(key, expected);
}

}  // namespace

bool has_key(const GgufDocument &doc, std::string_view key) { return find_value(doc, key).has_value(); }

Result<std::string> find_string(const GgufDocument &doc, std::string_view key) {
  return find_alternative<std::string>(doc, key, "a string");
}

Result<std::uint64_t> find_u64(const GgufDocument &doc, std::string_view key) {
  NIBBLE_ASSIGN_OR_RETURN(const GgufValue *value, find_value(doc, key));
  if (const auto *u = std::get_if<std::uint64_t>(&value->data)) return *u;
  if (const auto *i = std::get_if<std::int64_t>(&value->data); i && *i >= 0) return static_cast<std::uint64_t>(*i);
  return wrong_type(key, "a non-negative integer");
}

Result<float> find_f32(const GgufDocument &doc, std::string_view key) {
  NIBBLE_ASSIGN_OR_RETURN(const double value, find_alternative<double>(doc, key, "a float"));
  return static_cast<float>(value);
}

Result<bool> find_bool(const GgufDocument &doc, std::string_view key) {
  return find_alternative<bool>(doc, key, "a bool");
}

Result<std::vector<std::string>> find_string_array(const GgufDocument &doc, std::string_view key) {
  return find_alternative<std::vector<std::string>>(doc, key, "a string array");
}

Result<std::vector<float>> find_f32_array(const GgufDocument &doc, std::string_view key) {
  NIBBLE_ASSIGN_OR_RETURN(const auto values, find_alternative<std::vector<double>>(doc, key, "a float array"));
  return std::vector<float>(values.begin(), values.end());
}

Result<std::vector<std::int64_t>> find_i64_array(const GgufDocument &doc, std::string_view key) {
  NIBBLE_ASSIGN_OR_RETURN(const GgufValue *value, find_value(doc, key));
  if (const auto *i = std::get_if<std::vector<std::int64_t>>(&value->data)) return *i;
  if (const auto *u = std::get_if<std::vector<std::uint64_t>>(&value->data)) {
    std::vector<std::int64_t> out;
    out.reserve(u->size());
    for (const std::uint64_t v : *u) {
      if (v > static_cast<std::uint64_t>(INT64_MAX)) return wrong_type(key, "an int64 array");
      out.push_back(static_cast<std::int64_t>(v));
    }
    return out;
  }
  return wrong_type(key, "an integer array");
}

Result<const GgufTensorInfo *> find_tensor(const GgufDocument &doc, std::string_view name) {
  for (const GgufTensorInfo &info : doc.tensors) {
    if (info.name == name) return &info;
  }
  return Status{StatusCode::corrupt_format, "missing tensor '" + std::string(name) + "'"};
}

}  // namespace nibble
