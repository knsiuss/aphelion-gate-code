#pragma once

// [G1+] 200M experimental model: 27 layers, d_model=768, n=2 (mHC).
// Adds 3:1 sliding-window attention and a Set-Pointer decision head.

namespace aphelion::config {

struct Gate200MV1A {
  static constexpr int n_layers      = 27;
  static constexpr int d_model       = 768;
  static constexpr int n_heads       = 12;
  static constexpr int head_dim      = 64;
  static constexpr int d_ff          = 2048;
  static constexpr int vocab_size    = 32768;
  static constexpr int max_seq_len   = 4096;
  static constexpr float rope_theta  = 10000.0f;
  static constexpr float rms_eps     = 1e-6f;

  static constexpr bool use_mhc         = true;
  static constexpr int  mhc_n          = 2;

  static constexpr bool use_swa_3to1    = true;
  static constexpr int  swa_window      = 1024;  // 3 full-attn layers : 1 SWA layer

  static constexpr bool use_set_pointer = true;
  static constexpr int  set_pointer_layers = 2;  // SAB blocks without RoPE
};

}  // namespace aphelion::config
