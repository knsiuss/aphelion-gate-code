#pragma once

// [G1+] Pure C ABI so the engine can be called from Rust / Go / Node via FFI.

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aphelion_engine aphelion_engine;

// One decision request: tokens + available tools, one decision out.
typedef struct {
  const unsigned short* tokens;
  size_t                n_tokens;
  const char* const*    tool_names;
  size_t                n_tools;
} aphelion_request;

typedef struct {
  int   action;        // 0 = answer, 1 = call tool
  int   tool_index;    // -1 when action == 0
  float score;         // calibrated confidence in [0, 1]
  float abstain_prob;  // probability of abstaining from a call
} aphelion_decision;

aphelion_engine* aphelion_load(const char* model_path);

int aphelion_decide(aphelion_engine* engine, const aphelion_request* req,
                    aphelion_decision* out);

void aphelion_free(aphelion_engine* engine);

#ifdef __cplusplus
}
#endif
