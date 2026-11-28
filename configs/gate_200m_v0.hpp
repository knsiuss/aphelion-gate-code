#pragma once

// [G1+] 200M Control model: 27 layers, d_model=768, n=1 (no mHC).
// LM pretraining backbone only; decision head is deferred to v1a.

namespace aphelion::config {

struct Gate200MV0 {
  static constexpr int n_layers      = 27;
  static constexpr int d_model       = 768;
  static constexpr int n_heads       = 12;
  static constexpr int head_dim      = 64;
  static constexpr int d_ff          = 2048;
  static constexpr int vocab_size    = 32768;
  static constexpr int max_seq_len   = 4096;
  static constexpr float rope_theta  = 10000.0f;
  static constexpr float rms_eps     = 1e-6f;

  static constexpr bool use_mhc       = false;
  static constexpr bool use_swa_3to1  = false;
  static constexpr bool use_set_pointer = false;
};

}  // namespace aphelion::config
