#pragma once

// [G0] On-disk formats.
//   .bin  : pretraining token stream (uint16), 1024B header
//   .dbin : decision pack, 1024B header

#include <cstdint>

namespace aphelion {

struct TokenFileHeader {
  char     magic[8];        // "APHBIN\0\0"
  uint32_t version;
  uint32_t vocab_size;
  uint64_t token_count;
  uint64_t reserved[119];   // pad to 1024 bytes
};
static_assert(sizeof(TokenFileHeader) == 1024, "header must be 1024B");

struct DecisionPackHeader {
  char     magic[8];        // "APHDBIN\0"
  uint32_t version;
  uint32_t vocab_size;
  uint64_t sample_count;
  uint64_t reserved[119];
};
static_assert(sizeof(DecisionPackHeader) == 1024, "header must be 1024B");

}  // namespace aphelion
