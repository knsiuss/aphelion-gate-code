#pragma once

// [G0] 15M proxy model: 6 layers, d_model=256.
// Purpose: kernel parity tests and overfit sanity checks on a single T4.

namespace aphelion::config {

struct Proxy15M {
  static constexpr int n_layers      = 6;
  static constexpr int d_model       = 256;
  static constexpr int n_heads       = 8;
  static constexpr int head_dim      = 32;   // d_model / n_heads
  static constexpr int d_ff          = 1024; // SwiGLU intermediate
  static constexpr int vocab_size    = 32768;
  static constexpr int max_seq_len   = 1024;
  static constexpr float rope_theta  = 10000.0f;
  static constexpr float rms_eps     = 1e-6f;
};

}  // namespace aphelion::config
