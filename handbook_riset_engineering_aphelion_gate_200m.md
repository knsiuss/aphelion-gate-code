# Aphelion-Gate-200M: Researcher's End-to-End Handbook & Master Lab Manual

**Edisi:** v3.0 (Complete Scientist Edition + Executable Master TODO)  
**Domain Riset:** *Low-Latency System One Decision Model*, *Tool Gating*, & *Progressive Skill Routing*  
**Stack:** Bare-Metal C++20 & CUDA C++ (Zero PyTorch/TensorFlow di *Training* & *Inference Runtime*)

> **Cara Membaca Dokumen Ini:** Dokumen ini dirancang sebagai *lab manual* sekaligus bahan belajar dari *first principles*. Setiap bab membedah **Intuisi (Kenapa)**, **Matematika (Rumus Eksak)**, dan **Fisika Hardware (Kenapa C++/CUDA)**. Di bagian akhir (**Bab 7**), seluruh teori tersebut dipecah menjadi **Master Scientist TODO Checklist** langkah demi langkah dari Hari ke-0 hingga rilis produksi.

---

## Bab 0: Formulasi Masalah, Hipotesis Riset & Taksonomi Kegagalan

### 0.1 Mengapa LLM Generatif Gagal sebagai *Agentic Gate*?

Pada arsitektur agen modern, memanggil LLM generatif ($7\text{B}$--$70\text{B}$) hanya untuk memutuskan *"apakah pertanyaan user butuh tool X atau perlu memuat file `SKILL.md`?"* menimbulkan tiga masalah fundamental:
1. **Inefisiensi Komputasi $O(T_{\text{out}})$:** Dekoding *autoregressive* membaca seluruh bobot model dari HBM untuk setiap satu token JSON yang dihasilkan.
2. **Ketidaksinkronan Probabilitas (*Uncalibrated Confidence*):** Probabilitas token teks (misal token `"true"` vs `"false"`) sangat sensitif terhadap *prompting* dan gagal merepresentasikan ketidakpastian epistemik.
3. **Bias Posisi (*Position Bias*):** Menukar urutan daftar *tool* di dalam *system prompt* sering kali mengubah keputusan model.

**Aphelion-Gate-200M** memformulasikan ulang masalah ini sebagai **Single-Pass Calibrated Set Selection**:
Diberikan konteks percakapan (*Shared State*) $S = (x_1, x_2, \dots, x_T)$ dan himpunan kandidat aksi tak-terurut $\mathcal{O} = \{o_0, o_1, \dots, o_K\}$, di mana $o_0 \equiv \texttt{ABSTAIN / NO\_TOOL}$ dan $o_1, \dots, o_K$ adalah deskripsi *tool* atau dokumen `SKILL.md`, model $f_\theta$ memetakan $(S, \mathcal{O}) \mapsto \hat{p} \in \Delta^K$ dalam **1 kali *forward pass*** (target latensi $< 10\text{ ms}$).

### 0.2 Tiga Aksioma Matematis Wajib

1. **Permutation Equivariance (Invariansi Urutan Kandidat):**
   $$f_\theta(S, \pi(\mathcal{O})) = \pi(f_\theta(S, \mathcal{O})), \qquad \forall \pi \in S_{K+1}$$
   Mengacak urutan kandidat *tool* tidak boleh mengubah distribusi probabilitasnya.
2. **Proper Calibration (Kejujuran Probabilitas):**
   $$\mathbb{P}(Y = y \mid \hat{p}_y = q) = q, \qquad \forall q \in [0, 1]$$
   Diukur menggunakan *Expected Calibration Error* (ECE) dan *Brier Score*.
3. **Selective Escalation (Risk-Coverage Optimality):**
   Model kecil tidak dipaksa menjawab semua kasus *multi-hop*. Jika probabilitas jatuh di zona abu-abu ($0.20 \le \hat{p}_{\text{tool}} \le 0.85$), *gateway* secara deterministik mengekskalasi ke LLM besar atau mengembalikan `ASK_FOLLOWUP`.

### 0.3 Hipotesis Riset yang Dapat Difalsifikasi (*Falsifiable Hypotheses*)

Sebagai *researcher*, setiap keputusan desain harus diperlakukan sebagai hipotesis yang diuji secara empiris:
* **$H_1$ (Alokasi Parameter):** Mengunci *vocab* di $V = 32768$ (*tied embeddings*) sehingga $84.5\%$ parameter berada di *backbone* $27$-layer akan mengalahkan akurasi *tool gating* model $270\text{M}$ ber-*vocab* besar ($V = 262\text{K}$) pada ukuran memori setara.
* **$H_2$ (Inductive Bias Hibrida):** Menggabungkan *Prefix-Bidirectional + Branch-Isolated Attention* dengan *Set-Pointer Head* (tanpa RoPE) akan menurunkan *position flip rate* menjadi $0.0\%$ secara struktural.
* **$H_3$ (mHC Ablation):** Menambahkan *Manifold-Constrained Hyper-Connections* ($n = 2$) pada *backbone* $200\text{M}$ akan menurunkan *validation loss* dan menaikkan metrik $\text{Capability} = \frac{1}{2}(\text{Intelligence} + \text{Calibration})$ dibanding *residual* standar ($n = 1$). *(Jika $H_3$ gagal di Gate 1, mHC dibuang).*

### 0.4 Taksonomi 4 Mode Kegagalan Utama (*Failure Modes*)
1. **Structural Alignment Bias (SAB):** Input user mengandung tipe data/kata kunci yang cocok dengan skema *tool* (misal tanggal atau nama kota), padahal maksud semantiknya hanya bertanya definisi umum (`ABSTAIN`).
2. **Over-Abstention Collapse:** Terlalu banyak data negatif saat SFT membuat model "penakut" dan menolak memanggil *tool* yang seharusnya dipanggil.
3. **Silent Gradient Corruption:** Bug kecil pada *backward pass* kernel CUDA tidak memunculkan `NaN`, tetapi membuat model gagal konvergen tajam saat dilatih puluhan miliar token.
4. **Quantization Overconfidence:** Kuantisasi ekstrem 4-bit (`Q4_K_M`) pada model kecil menghancurkan kalibrasi probabilitas (ECE melonjak drastis).

---

## Bab 1: Skeleton Bare-Metal C++20/CUDA & Fisika Hardware

### 1.1 Roofline Model: Kenapa C++/CUDA Murni?

Pada GPU modern, setiap operasi jatuh ke salah satu dari dua rezim berdasarkan *Arithmetic Intensity* ($I = \text{FLOPs} / \text{Bytes}$):
* **Compute-Bound** ($I$ tinggi): Perkalian matriks besar (`GEMM` di proyeksi $QKV, O$, dan MLP). Wajib diserahkan ke `cuBLASLt` agar *Tensor Core* mencapai utilisasi maksimal.
* **Memory-Bandwidth-Bound** ($I$ rendah): `RMSNorm`, `RoPE`, `QK-Norm`, `SwiGLU`, `Residual Add`, dan `AdamW`. Di PyTorch, setiap operasi ini memicu *kernel launch* terpisah dan bolak-balik membaca/menulis HBM. Di C++/CUDA murni, kita melakukan **kernel fusion** (membaca dari HBM 1 kali, menghitung seluruh rumus di register/shared memory, menulis kembali 1 kali) dan menghilangkan *overhead* peluncuran Python.

### 1.2 Struktur Repositori Lengkap (`[G0]` vs `[G1+]`)

Aturan besi: **Jangan membuat file `[G1+]` sebelum seluruh modul `[G0]` lulus uji *parity* dan *overfit*.**

```text
aphelion-gate/
├── CMakeLists.txt                   # [G0] Multi-SM (75/80/89/90) + toggle FP32/BF16
├── configs/
│   ├── proxy_15m.hpp                # [G0] 6L, d=256 (uji parity & overfit di T4)
│   ├── gate_200m_v0.hpp             # [G1+] 27L, d=768, Control (n=1)
│   └── gate_200m_v1a.hpp            # [G1+] 27L, d=768, mHC (n=2) + 3:1 SWA + Set-Pointer
├── include/aphelion/
│   ├── cuda_utils.hpp               # [G0] CUDA_CHECK, CUBLAS_CHECK, dtype typedef
│   ├── tensor.hpp                   # [G0] Non-owning TensorView (ptr, shape, stride)
│   ├── arena.hpp                    # [G0] Static GPU Memory Arena (1x cudaMalloc)
│   ├── binary_format.hpp            # [G0] Header 1024B (.bin) & Decision Pack (.dbin)
│   └── c_api.h                      # [G1+] Pure C ABI buat FFI ke Rust/Go/Node
├── src/
│   ├── core/
│   │   ├── arena.cu                 # [G0] Pointer-bumping allocator (align 256B)
│   │   ├── dataloader.cpp           # [G0] mmap uint16 reader (.bin & .dbin)
│   │   ├── checkpoint.cpp           # [G0] Bitwise-exact save/resume
│   │   └── scheduler.cpp            # [G0] WSD learning rate schedule
│   ├── kernels/
│   │   ├── rmsnorm.cu               # [G0] Fused Pre-RMSNorm + Residual (float4)
│   │   ├── rope_qknorm.cu           # [G0] Fused QK-Norm + Split-Half RoPE fwd/bwd
│   │   ├── swiglu.cu                # [G0] Fused SwiGLU fwd/bwd
│   │   ├── gemm.cu                  # [G0] cuBLASLt wrapper (FP32 / BF16)
│   │   ├── attention.cu             # [G0] Prefix-Bidirectional -> upgrade FlashMask 1D + 3:1 SWA
│   │   ├── loss_chunked.cu          # [G0] Chunked Cross-Entropy Loss + Aux Z-Loss
│   │   ├── adamw.cu                 # [G0] Fused AdamW + Global Grad Norm Clip
│   │   ├── mhc.cu                   # [G1+] Warp-level 2x2 Sinkhorn-Knopp
│   │   ├── set_pointer.cu           # [G1+] 2x SAB (tanpa RoPE) + Abstain + Pointer Head
│   │   ├── loss_decision.cu         # [G1+] CE + Brier + RPS + SAB Margin Loss
│   │   └── muon.cu                  # [G1+] Hybrid Muon (Newton-Schulz 5-step)
│   ├── model/
│   │   ├── gate_v0.cu               # [G0] Backbone V0 Control
│   │   └── gate_v1a.cu              # [G1+] Backbone V1a + Set-Pointer Head
│   ├── inference/
│   │   ├── engine.cu                # [G1+] Zero-copy 1-pass inference + Dual-Mode JSON
│   │   └── gguf_export.cpp          # [G1+] Export Q8_0 + FP16 Head + suhu kalibrasi
│   └── train.cu                     # [G0] Entry point training loop + MFU logger
├── data/                            # [Offline] Tokenizer, .bin/.dbin packing, synthetic gen
├── tests/                           # [G0] gen_oracle.py, test_parity.cu, test_determinism.cu
└── eval/                            # [G1+] calibrate.cu, bench_suite.py
```

### 1.3 Anggaran Memori Statis (`GpuArena`) & Aturan Presisi

Seluruh VRAM dialokasikan **1 kali** lewat `cudaMalloc` dengan *alignment* $256\text{ B}$ (sesuai ukuran sektor L2 cache GPU).

| Komponen Memori Statis | Proxy 15M (T4 FP32) | Target 200M (SM80+ BF16 + FP32 Master) |
| :--- | :--- | :--- |
| Bobot Aktif (*Weights*) | $15\text{M} \times 4\text{ B} = 60\text{ MB}$ | $202\text{M} \times 2\text{ B} = 404\text{ MB}$ |
| Gradien (*Gradients*) | $15\text{M} \times 4\text{ B} = 60\text{ MB}$ | $202\text{M} \times 2\text{ B} = 404\text{ MB}$ |
| *Master Weights* (FP32) | *(sama dgn bobot aktif)* | $202\text{M} \times 4\text{ B} = 808\text{ MB}$ |
| *Optimizer State* ($m_t, v_t$ FP32) | $15\text{M} \times 8\text{ B} = 120\text{ MB}$ | $202\text{M} \times 8\text{ B} = 1.62\text{ GB}$ *(lebih hemat jika pakai Muon)* |
| **Total Static State** | **$\approx 240\text{ MB}$** | **$\approx 3.24\text{ GB}$** *(di luar aktivasi & workspace `cuBLASLt`)* |

**Aturan Presisi Hardware:**
* **Tesla T4 (`sm_75`):** Wajib **FP32 murni** (`-DAPHELION_USE_BF16=OFF`). Arsitektur Turing tidak mendukung BF16 *native*.
* **L4 / A100 / H100 (`sm_80+`):** Aktifkan **BF16** untuk bobot & aktivasi, tetapi **wajib FP32** untuk *master weights*, *optimizer states*, dan seluruh operasi reduksi (`RMSNorm`, `Softmax`, `Sinkhorn-Knopp`, `Loss`).
* **Larangan:** Hindari FP16 (rawan *underflow* gradien), hindari FP8 (di 200M hanya naik $4\%$--$7\%$ kecepatan dengan risiko instabilitas tinggi), dan **matikan CUDA MPS parsial** pada GPU Hopper (H100) untuk mencegah *silent corruption* pada `cuBLASLt`.

---

## Bab 2: Matematika *First-Principles* & 6 Kernel Inti (Gate 0)

Semua kernel di Gate 0 dikembangkan pada **Proxy 15M** ($L=6, d=256, d_{ff}=768, n_q=4, n_{kv}=2, d_h=64, V=32768$) di 1 GPU T4 FP32. Setiap kernel wajib dikerjakan sepasang: **Forward + Backward**.

### 2.1 Kernel 1: Fused Pre-RMSNorm + Residual (`rmsnorm.cu`)

* **Forward:** Untuk setiap token $x \in \mathbb{R}^d$ dan bobot skala $\gamma \in \mathbb{R}^d$:
  $$s = \frac{1}{d}\sum_{i=1}^{d} x_i^2, \qquad r = \frac{1}{\sqrt{s + \epsilon}}, \qquad y_i = x_i \cdot r \cdot \gamma_i$$
  *Catatan CUDA:* Simpan skalar $r$ (1 `float` per token) ke VRAM agar *backward pass* tidak perlu menghitung akar kuadrat ulang. Gunakan *vectorized load* `float4` (128-bit) dan reduksi paralel antar-thread dalam satu *warp* via `__shfl_down_sync(0xffffffff, val, offset)`.
* **Backward:** Diberikan gradien hulu $g = \frac{\partial \mathcal{L}}{\partial y}$:
  $$\frac{\partial \mathcal{L}}{\partial \gamma_i} = \sum_{b,t} g_{b,t,i} \cdot (x_{b,t,i} \cdot r_{b,t})$$
  $$c = \frac{1}{d}\sum_{j=1}^{d} g_j \gamma_j x_j, \qquad \frac{\partial \mathcal{L}}{\partial x_i} = r \left( g_i \gamma_i - x_i r^2 c \right)$$
  *Catatan CUDA:* Akumulasi $\frac{\partial \mathcal{L}}{\partial \gamma_i}$ lintas token menggunakan *shared memory reduction* sebelum `atomicAdd` ke memori global FP32 agar bebas *bottleneck* kontensi.

### 2.2 Kernel 2: `cuBLASLt` GEMM Wrapper (`gemm.cu`)

Digunakan untuk seluruh proyeksi linear ($W_{qkv}, W_o, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$).
* **Forward:** $Y = X W^\top$ dengan $X \in \mathbb{R}^{M \times K}, W \in \mathbb{R}^{N \times K}, Y \in \mathbb{R}^{M \times N}$.
* **Backward:**
  $$dX = dY \cdot W, \qquad dW = dY^\top \cdot X$$
* *Catatan CUDA:* `cuBLASLt` secara bawaan berasumsi *column-major*, sedangkan tensor C/C++ adalah *row-major*. Trik klasik tanpa transposisi fisik: $C_{\text{row}} = A_{\text{row}} B_{\text{row}}$ ekuivalen dengan $C^\top_{\text{col}} = B^\top_{\text{col}} A^\top_{\text{col}}$. Cukup tukar urutan operand $A$ dan $B$ saat memanggil `cublasLtMatmul`.

### 2.3 Kernel 3: Fused QK-Norm + Split-Half RoPE (`rope_qknorm.cu`)

* **Mengapa QK-Norm wajib?** Pada arsitektur *deep-thin* (27 layer), magnitudo *dot-product* $q^\top k / \sqrt{d_h}$ cenderung membesar seiring kedalaman (*attention logit growth*). Menerapkan RMSNorm per-head pada $Q$ dan $K$ sebelum rotasi RoPE mengunci stabilitas *training*.
* **RoPE Forward:** Untuk posisi token $m$ dan pasangan dimensi $(k, k + d_h/2)$ dengan $\theta_k = \theta_{\text{base}}^{-2k/d_h}$:
  $$\begin{pmatrix} x'_{k} \\ x'_{k + d_h/2} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_k) & -\sin(m\theta_k) \\ \sin(m\theta_k) & \cos(m\theta_k) \end{pmatrix} \begin{pmatrix} x_{k} \\ x_{k + d_h/2} \end{pmatrix}$$
* **RoPE Backward:** Matriks rotasi bersifat ortogonal ($R^\top = R^{-1}$), sehingga *backward pass* cukup memutar balik dengan sudut negatif:
  $$\begin{pmatrix} dx_{k} \\ dx_{k + d_h/2} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_k) & \sin(m\theta_k) \\ -\sin(m\theta_k) & \cos(m\theta_k) \end{pmatrix} \begin{pmatrix} dx'_{k} \\ dx'_{k + d_h/2} \end{pmatrix}$$
* **Aturan 3:1 SWA/NoPE:** Pada layer Global (setiap layer ke-4 di 200M), matikan rotasi RoPE (identitas) guna mempermudah ekstrapolasi panjang konteks $4\text{K} \to 8\text{K}$.

### 2.4 Kernel 4: Fused SwiGLU (`swiglu.cu`)

* **Forward:** Diberikan $a = x W_{\text{gate}}$ dan $b = x W_{\text{up}}$:
  $$\sigma(a) = \frac{1}{1 + e^{-a}}, \qquad \text{SiLU}(a) = a \cdot \sigma(a), \qquad y = \text{SiLU}(a) \odot b$$
* **Backward:** Diberikan $dy = \frac{\partial \mathcal{L}}{\partial y}$:
  $$db = dy \odot \text{SiLU}(a), \qquad da = dy \odot b \odot \sigma(a)\left(1 + a(1 - \sigma(a))\right)$$

### 2.5 Kernel 5: Attention (`attention.cu`)

* **Tahap Gate 0 (Standar + Online Softmax):** Tulis kernel *attention* yang mendukung GQA ($n_q$ query heads membagi $n_{kv}$ key/value heads dengan rasio $g = n_q / n_{kv}$) dan *mask* **Prefix-Bidirectional + Branch-Isolated**:
  * Token di `Shared State` $S$ saling melihat (*bidirectional*).
  * Setiap cabang opsi $o_k$ melihat seluruh $S$ dan token internal $o_k$, tetapi **terisolasi total** dari opsi $o_{j \neq k}$.
* **Backward Attention (Identitas Kunci):** Untuk $P = \text{softmax}(Q K^\top / \sqrt{d_h})$ dan $O = P V$:
  $$dV = P^\top dO, \qquad dP = dO \, V^\top, \qquad D_i = \sum_j dO_{i,j} O_{i,j}$$
  $$dS_{i,j} = P_{i,j} (dP_{i,j} - D_i), \qquad dQ = \frac{1}{\sqrt{d_h}} dS \, K, \qquad dK = \frac{1}{\sqrt{d_h}} dS^\top Q$$
* **Tahap Gate 1+ (Optimasi):** Upgrade ke **FlashMask 1D** (4 vektor batas 1D *column-wise* tanpa mematerialisasi matriks $O(T^2)$) + **Sliding Window** $W = 512$ menggunakan CuTe/CUTLASS (SM80/SM89) atau ThunderKittens 2.0 (SM90).

### 2.6 Kernel 6: Chunked Cross-Entropy Loss + Auxiliary Z-Loss (`loss_chunked.cu`)

* **Alasan Chunking:** Pada $B=16, T=2048, V=32768$, matriks logits FP32 memakan $4.29\text{ GB}$ VRAM. Dengan memecah komputasi per *chunk* $C = 1024$ token, puncak memori logits turun menjadi hanya $134\text{ MB}$.
* **Log-Sum-Exp Numerically Stable + Z-Loss:** Untuk vektor logit $z \in \mathbb{R}^V$ dengan target $y$ dan $m = \max_v z_v$:
  $$\log Z = m + \log\sum_{v=1}^{V} \exp(z_v - m)$$
  $$\mathcal{L}_{\text{CE}} = \log Z - z_y, \qquad \mathcal{L}_{\text{z}} = \alpha_z (\log Z)^2 \quad (\alpha_z = 10^{-4})$$
  $$\frac{\partial (\mathcal{L}_{\text{CE}} + \mathcal{L}_z)}{\partial z_v} = \left(1 + 2\alpha_z \log Z\right) p_v - \mathbb{I}[v = y]$$
  Tambahan *Auxiliary Z-Loss* mencegah pergeseran (*drift*) nilai $\log Z$ saat *training* BF16 jangka panjang.

### 2.7 Protokol Verifikasi Numerik (`Golden-Parity` & `Finite-Difference`)

1. **Oracle Generator (`tests/gen_oracle.py`):** Menjalankan operasi referensi dalam **FP64** lalu men-dump tensor input, bobot, output *forward*, dan gradien *backward* ke format biner mentah `test_vectors.bin`.
2. **Tolerance Gate:**
   $$\max_i \left| \hat{y}_i^{\text{CUDA}} - y_i^{\text{FP64}} \right| < \begin{cases} 10^{-4} & \text{untuk FP32 (T4)} \\ 10^{-2} & \text{untuk BF16 (SM80+)} \end{cases}$$
3. **Finite-Difference Sanity Check:** Khusus untuk kernel baru (seperti `mhc.cu` dan `set_pointer.cu`), verifikasi gradien analitik terhadap aproksimasi beda hingga sentral:
   $$\frac{\partial \mathcal{L}}{\partial \theta_i} \approx \frac{\mathcal{L}(\theta + \delta e_i) - \mathcal{L}(\theta - \delta e_i)}{2\delta}, \qquad \delta = 10^{-4}$$

---

## Bab 3: Arsitektur Hibrida Aphelion-Gate-200M, $\mu$P & Gate 1 Ablation

### 3.1 Rincian Parameter & Penghematan KV Cache

Dengan *tied embeddings* ($V = 32768, d = 768$), hanya $12.5\%$ parameter berada di *embedding*, menyisakan **$84.5\%$ murni untuk *backbone* penalaran**:

| Komponen | Konfigurasi Eksak | Parameter | Proporsi |
| :--- | :--- | :--- | :--- |
| **Token Embeddings (Tied)** | $V = 32768, d = 768$ | $25.17\text{M}$ | $12.5\%$ |
| **Backbone Attention ($L=27$)** | GQA $n_q=12, n_{kv}=4, d_h=64$ (3:1 SWA $W=512$ : Global NoPE) | $42.47\text{M}$ | $21.0\%$ |
| **Backbone SwiGLU ($L=27$)** | $d = 768, d_{ff} = 2048$ ($3 \times 768 \times 2048 \times 27$) | $127.40\text{M}$ | $63.1\%$ |
| **RMSNorms** | Pre-Attn, Pre-MLP, QK-Norm, Final Norm | $0.05\text{M}$ | $< 0.1\%$ |
| **mHC Residual Mixing (V1a)** | $n = 2$ *parallel streams*, Sinkhorn-Knopp $2 \times 2$ | $0.75\text{M}$ | $0.4\%$ |
| **Set-Pointer Head** | Proyeksi $768 \to 512$, 2x SAB (8 head, tanpa RoPE), Abstain anchor | $6.16\text{M}$ | $3.0\%$ |
| **TOTAL MODEL** | **Aphelion-Gate-200M (V1a-mHC2)** | **$202.00\text{M}$** | **$100\%$** |

**Bukti Penghematan KV Cache (Konteks $T = 8192$, BF16 = 2 byte):**
* Full Attention di 27 layer: $27 \times 2 \times 4 \times 64 \times 8192 \times 2\text{ B} = 226.5\text{ MB}$.
* Hybrid 3:1 SWA ($20$ layer $W=512$ + $7$ layer Global $8192$):
  $$(20 \times 512 + 7 \times 8192) \times 2 \times 4 \times 64 \times 2\text{ B} \approx 69.2\text{ MB} \quad (-69.4\%)$$

### 3.2 Primitif Hibrida: mHC ($n=2$) + Set-Pointer Head

1. **Manifold-Constrained Hyper-Connections (mHC, $n=2$):**
   Memperluas *residual stream* menjadi matriks $H_l \in \mathbb{R}^{2 \times d}$. Sebelum masuk ke sub-layer $\mathcal{F}_l$, matriks pencampur $\tilde{\mathcal{H}}^{\text{res}}_l \in \mathbb{R}^{2 \times 2}$ diproyeksikan ke *Birkhoff polytope* (*doubly stochastic*) lewat 4 iterasi **Sinkhorn-Knopp** di register GPU:
   $$M^{(0)} = \exp(\tilde{\mathcal{H}}^{\text{res}}_l), \qquad M^{(k+1)} = \mathcal{T}_{\text{col}}\!\left(\mathcal{T}_{\text{row}}(M^{(k)})\right)$$
   Karena $\mathcal{H}^{\text{res}}_l = M^{(4)}$ bersifat *doubly stochastic*, norm spektralnya dijamin $\|\mathcal{H}^{\text{res}}_l\|_2 \le 1$, mencegah ledakan aktivasi maupun gradien pada kedalaman 27 layer.
2. **Permutation-Equivariant Set-Pointer Head:**
   Ekstrak representasi akhir dari tiap cabang opsi $e_1, \dots, e_K \in \mathbb{R}^{768}$, proyeksikan ke $d_{\text{inter}} = 512$, lalu gabungkan dengan vektor jangkar terlatih $e_0 \in \mathbb{R}^{512}$ (`ABSTAIN`). Matriks $Z^{(0)} \in \mathbb{R}^{(K+1) \times 512}$ diproses oleh **2 layer Set Attention Block (SAB) tanpa RoPE**:
   $$Z^{(m)} = \text{SAB}^{(m)}(Z^{(m-1)}), \quad m \in \{1, 2\}$$
   $$u_j = \frac{(W_q q_{\text{decide}})^\top (W_k z_j^{(2)})}{\sqrt{d_{\text{inter}}}}, \qquad \hat{p}_j = \frac{\exp(u_j / T)}{\sum_{i=0}^{K} \exp(u_i / T)}$$

### 3.3 $\mu$P (*Maximal Update Parametrization*) Transfer

Agar *learning rate* optimal yang ditemukan di proksi kecil ($d_{\text{base}} = 256$) dapat ditransfer langsung ke $d = 768$ (rasio lebar $m = d / d_{\text{base}} = 3$) tanpa *grid search* mahal:

| Parameter | Inisialisasi Variansi ($\sigma^2$) | Scaling Learning Rate (AdamW) |
| :--- | :--- | :--- |
| Input Embeddings | $\sigma_{\text{base}}^2$ (tetap) | $\eta_{\text{base}}$ (tetap) |
| Hidden Weights ($W_{qkv}, W_o, W_{\text{mlp}}$) | $\sigma_{\text{base}}^2 / m$ | $\eta_{\text{base}} / m$ |
| Output / Readout Projection | $\sigma_{\text{base}}^2 / m^2$ | $\eta_{\text{base}} / m$ |
| LayerNorm / RMSNorm Gains ($\gamma$) | $1.0$ | $\eta_{\text{base}}$ (tetap) |

### 3.4 Matriks Ablasi Terkontrol (Gate 1)

| Varian | Konfigurasi | Anggaran Uji | Kriteria Lolos ke Gate 2 |
| :--- | :--- | :--- | :--- |
| **V0 (Control)** | $27\text{L}, d=768$, 3:1 SWA + Global NoPE, Residual standar ($n=1$) | $10\text{B}$ token (~7.2 jam di 1x H100) | Baseline wajib; konvergen stabil tanpa *loss spike*. |
| **V1a (mHC-2)** | V0 + *mHC* ($n=2$, Sinkhorn-Knopp 4 iterasi) | $10\text{B}$ token identik | Wajib menang di *val loss* **dan** $\text{Capability} = \frac{1}{2}(I + C)$ pada *probe* `OpenDecisions` + `When2Call`. Jika imbang, **buang mHC**. |

---

## Bab 4: Tokenizer BPE 32.768, Format Biner (`mmap`) & Rekayasa Dataset

### 4.1 Custom BPE Tokenizer ($V = 32768$)

* **Alasan $V = 32768$:** Setiap token ID muat di `uint16_t` (2 byte), menghemat $50\%$ penyimpanan dan *bandwidth* I/O.
* **Komposisi Latih Tokenizer:** $40\%$ teks edukasi/teknis (Inggris + Indonesia), $40\%$ kode (`Python`, `TS`, `JSON`, `SQL`, `Bash`), $20\%$ spesifikasi OpenAPI & skema MCP. Target efisiensi: *bytes-per-token* pada JSON schema minimal $20\%$ lebih tinggi dari tokenizer teks biasa.
* **32 Special Control Tokens (ID `32736`--`32767`):** Wajib mencakup `<|state|>`, `<|end_state|>`, `<|question|>`, `<|option|>`, `<|opt_end|>`, `<|decide|>`, `<|tool|>`, `<|skill|>`, `<|abstain|>`, `<|pad|>`, `<|eos|>`.

### 4.2 Spesifikasi Byte-Level Format Biner (`binary_format.hpp`)

```cpp
// 1. Pretraining Shard (.bin) - Header tepat 1024 byte
struct PretrainHeader {
    uint32_t magic;       // 0x41504831 ("APH1")
    uint32_t version;     // 1
    uint32_t vocab_size;  // 32768
    uint32_t reserved0;
    uint64_t num_tokens;  // Total elemen uint16_t setelah header
    uint32_t crc32;       // Checksum integritas data
    uint32_t pad[249];    // Padding hingga tepat 1024 byte
};
// Payload: uint16_t tokens[num_tokens]

// 2. Decision Pack Record (.dbin) - Variable length packed record
struct DecisionRecordHeader {
    uint16_t primitive_type; // 0=Choice, 1=Noul, 2=Score, 3=Gate
    uint16_t num_options;    // K (tidak termasuk ABSTAIN)
    uint32_t state_len;      // Panjang token Shared State S
    uint32_t opt_offsets[64];// Offset relatif tiap opsi o_1..o_K
    uint32_t soft_label_flag;// 1 = float32[K+1] soft target, 0 = one-hot
};
// Payload: uint16_t state_tokens[state_len]
//          uint16_t opt_tokens[total_opt_len]
//          float    target_probs[num_options + 1] // index 0 = ABSTAIN
```

### 4.3 Kurasi Korpus Pretraining & Post-Training

* **Pretraining ($150\text{B}$--$300\text{B}$ Token):**
  * Fase Stable ($90\%$): `FineWeb-Edu` ($45\%$), `DCLM-Baseline` ($20\%$), `Stack-Edu` ($20\%$), `FineMath 3+/4+` ($10\%$), `FineWeb2-HQ` Multilingual termasuk Indonesia ($5\%$).
  * Fase Decay ($10\%$ akhir): Perpanjang konteks $4\text{K} \to 8\text{K}$, naikkan porsi kode & dokumen panjang (`dolmino-mix`, `OpenCodeReasoning`), dan sisipkan **$15\%$ *Prefix-Denoising*** (ala UL2) agar *backbone* fasih membaca *bidirectional prefix*.
* **Post-Training Publik + Dekontaminasi:**
  * Gabungkan `OpenJevData-140k`, `nvidia/When2Call`, `Team-ACE/ToolACE`, `Nanbeige/ToolMind`, dan `xlam-irrelevance-7.5k`.
  * **Dekontaminasi Wajib:** Jalankan filter *10-gram overlap* terhadap seluruh *test split* (`OpenDecisions`, `When2Call-test`, `BFCL v4`, `SABEval`). Hapus setiap sampel latih yang bocor.
* **4 Jalur Data Sintetis Wajib:**
  1. **SAB Counterfactuals + Function Masking:** Buat pasangan kueri yang cocok secara tipe argumen tetapi salah secara maksud (`ABSTAIN`). Lakukan *function masking* (mengganti nama fungsi/argumen dengan ID acak `fn_8a2f` sembari mempertahankan deskripsi) agar model memproses deskripsi semantik, bukan menghafal nama tool.
  2. **Progressive Skill Routing 3-Tahap (`SKILL.md` / MCP):**
     * *Tahap 1 (Discovery):* `state` + indeks ringkas $8$--$64$ *skill* $\to$ pilih *skill* atau `ABSTAIN`.
     * *Tahap 2 (Activation):* `state` + isi `SKILL.md` $\to$ `CALL_READY`, `LOAD_REF_FILE`, `CLARIFY_MISSING_PARAM`, atau `ABSTAIN`.
     * *Tahap 3 (Security Gate):* Deteksi *prompt injection* di `SKILL.md` dan klasifikasi risiko (`read_only`, `reversible`, `irreversible`).
  3. **Soft-Target Committee:** Evaluasi kasus ambigu menggunakan komite 3 LLM besar independen; simpan distribusi rata-ratanya sebagai *soft target* $q^*$.
  4. **Rasio Anti-Collapse:** Pertahankan **$65\%$--$70\%$ positif**, **$15\%$--$20\%$ *hard negatives* (SAB)**, dan **$10\%$--$15\%$ *clarify/missing param***.

---

## Bab 5: Pretraining WSD, Hybrid Muon & Mid-Training OPD (Gate 2)

### 5.1 Jadwal Warmup-Stable-Decay (WSD)

$$\eta(t) = \begin{cases} \eta_{\max} \cdot \frac{t}{T_{\text{warmup}}} & t < T_{\text{warmup}} \\ \eta_{\max} & T_{\text{warmup}} \le t < T_{\text{decay\_start}} \\ \eta_{\max} \cdot \left(1 - \frac{t - T_{\text{decay\_start}}}{T_{\text{total}} - T_{\text{decay\_start}}}\right) & t \ge T_{\text{decay\_start}} \end{cases}$$

* **Keunggulan WSD:** Simpan *checkpoint* tepat sebelum $T_{\text{decay\_start}}$ (misal di $135\text{B}$ token). Jika ingin memperpanjang ke $300\text{B}$ token di kemudian hari, cukup lanjutkan dari *checkpoint* tersebut tanpa mengulang dari awal.

### 5.2 Hybrid Optimizer: Muon (2D Matrix) + AdamW (1D & Embeddings)

* **Muon** melakukan ortogonalisasi gradien matriks $G_t \in \mathbb{R}^{m \times n}$ menggunakan 5 langkah iterasi **Newton-Schulz** (koefisien $a = 3.4445, b = -4.7750, c = 2.0315$):
  $$X_0 = \frac{G_t}{\|G_t\|_F + \epsilon}, \qquad X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k$$
  Lalu skalakan *update* RMS agar seragam ($\approx 0.2$--$0.4$). Muon hanya diterapkan pada matriks bobot 2D di *backbone*.
* **AdamW** ($\beta_1 = 0.9, \beta_2 = 0.95$) dipakai pada *RMSNorm*, bias, dan *tied embeddings* dengan **`weight_decay = 0.0` pada *embedding***.

### 5.3 Mid-Training: On-Policy Knowledge Distillation (OPD)

Sebelum masuk SFT keras, lakukan OPD dengan meminimalkan **per-token Reverse-KL** terhadap guru spesialis *tool-use* ($8\text{B}$--$32\text{B}$) pada trajektori *on-policy* yang disampling dari siswa $p_\theta$:
$$\mathcal{L}_{\text{OPD}}(\theta) = \mathbb{E}_{y \sim p_\theta(\cdot \mid x)} \left[ \sum_{t} D_{\text{KL}}\!\left(p_\theta(\cdot \mid x, y_{<t}) \,\|\, p_{\text{teacher}}(\cdot \mid x, y_{<t})\right) \right]$$
*Mengapa Reverse-KL?* Forward-KL bersifat *mean-seeking* (memaksa model kecil 200M menyebar probabilitasnya ke seluruh mode guru sehingga menjadi kabur). Reverse-KL bersifat *mode-seeking*, memfokuskan kapasitas 200M pada keputusan tajam bernilai tinggi dan menekan *exposure bias*.

---

## Bab 6: Post-Training, Proper Scoring, Kalibrasi & Kuantisasi (Gate 3)

### 6.1 Decision SFT dengan Proper Scoring Rules

Pada tahap SFT, **wajib kembali ke AdamW penuh** untuk mencegah *overfitting* agresif. Optimalkan *backbone* + *Set-Pointer Head* dengan fungsi *loss* gabungan atas *soft target* $q^*$:
$$\mathcal{L}_{\text{decision}} = \lambda_{\text{CE}}\mathcal{L}_{\text{CE}}(\hat{p}, q^*) + \lambda_{\text{Brier}}\sum_{k=0}^{K}(\hat{p}_k - q^*_k)^2 + \mathbb{I}_{\text{score}}\lambda_{\text{RPS}}\text{RPS}(\hat{p}, q^*) + \lambda_{\text{SAB}}\mathcal{L}_{\text{margin}}$$

* **Ranked Probability Score (RPS)** untuk primitif ordinal `Score`:
  $$\text{RPS}(\hat{p}, q^*) = \frac{1}{K-1}\sum_{i=1}^{K-1}\left(\sum_{j=1}^{i}(\hat{p}_j - q^*_j)\right)^2$$
* **SAB Margin Loss:** Memaksa logit `ABSTAIN` ($u_0$) mengungguli logit *tool* pengecoh ($u_{\text{sab}}$) dengan margin $m > 0$:
  $$\mathcal{L}_{\text{margin}} = \max\!\left(0, \, m - (u_0 - \max_{j \neq 0} u_j)\right)$$
* **Tahap RL Opsional (RLCD / RPO):** Gunakan *Brier Score* sebagai *proper reward* dengan penalti KL ke model SFT ($\pi_{\text{ref}}$). Adopsi *checkpoint* RL **hanya jika** unggul signifikan (*paired bootstrap test*, $p < 0.05$) terhadap SFT terkalibrasi pada *held-out* ECE.

### 6.2 Kalibrasi Pasca-Pelatihan & Risk-Coverage Audit

Optimalkan 4 skalar suhu terpisah ($T_{\text{choice}}, T_{\text{noul}}, T_{\text{score}}, T_{\text{gate}}$) pada *calibration dev set* menggunakan L-BFGS / *grid search* untuk meminimalkan NLL dan ECE:
$$\text{ECE} = \sum_{b=1}^{B}\frac{|I_b|}{N}\left|\text{acc}(I_b) - \text{conf}(I_b)\right|$$
Plot **Reliability Diagram** dan **Risk-Coverage Curve** (*Area Under Risk-Coverage Curve / AURC*) untuk memverifikasi zona eskalasi deterministik:
* $\hat{p}_{\max} > 0.85$ atau $\hat{p}_{\text{tool}} < 0.20 \to$ Eksekusi langsung ($< 10\text{ ms}$).
* $0.20 \le \hat{p}_{\text{tool}} \le 0.85 \to$ Eskalasi ke LLM besar atau `ASK_FOLLOWUP`.

### 6.3 Audit Kuantisasi & Integrasi Produksi

* **Server GPU:** BF16 ($385.3\text{ MB}$), estimasi latensi 1-pass $7.13\text{ ms}$ (8 opsi) di RTX 4090 / $1.43\text{ ms}$ di H100.
* **Edge / CPU (GGUF):** **`Q8_0`** ($204.7\text{ MB}$) dengan *Set-Pointer Head* dikunci di **FP16/FP32**. **Dilarang `Q4_K_M`** karena merusak kalibrasi.
* **Security Invariant:** Skor risiko `Noul`/`Score` hanya merupakan sinyal *pre-filter*; isolasi eksekusi dan izin *sandbox* tetap wajib ditegakkan secara deterministik di kode aplikasi.

---

## Bab 7: Master Scientist TODO Checklist (Hari ke-0 sampai Rilis Produksi)

Centang setiap item hanya setelah bukti objektifnya (*log*, *unit test*, atau grafik metrik) terverifikasi.

### Fase 0: Setup Lingkungan, Repo & Smoke Test (`[G0]`)
- [ ] **0.1** Inisialisasi repositori Git lokal (`aphelion-gate`) dengan struktur folder `[G0]` saja (tahan semua file `[G1+]`).
  - Belum: repo sudah ada (`aphelion-gate-code`), tetapi `src/kernels/mhc.cu`, `muon.cu`, dan `set_pointer.cu` masih ada di tree sebagai stub `[G1+]`.
- [x] **0.2** Tulis `CMakeLists.txt` dengan deteksi/override `-DCMAKE_CUDA_ARCHITECTURES` (`75` untuk T4, `80/89/90` untuk A100/L4/H100) dan *flag* `-DAPHELION_USE_BF16=OFF/ON`.
  - Bukti: `CMakeLists.txt` memakai `if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)` (default `75`) dan `option(APHELION_USE_BF16 ...)`. Arsitektur lain dipilih lewat `-D` saat configure.
- [x] **0.3** Tulis `include/aphelion/cuda_utils.hpp`, `tensor.hpp`, `arena.hpp`, `src/core/arena.cu`, dan `configs/proxy_15m.hpp`.
  - Bukti: kelima berkas ada dan terisi, bukan stub kosong.
- [ ] **0.4** Siapkan notebook *thin runner* 3 sel di Kaggle (Accelerator: **GPU T4 x2**, Internet: ON).
  - Belum: `notebooks/runner.ipynb` sudah 3 sel kode, tetapi masih placeholder `<REPO_URL>`, memakai `-DAPH_DTYPE=FP32` (nama *flag* salah; CMake memakai `APHELION_USE_BF16`), dan memanggil target `aphelion_train` yang belum ada di `CMakeLists.txt`.
- [x] **0.5 Exit Criteria (Smoke Test):** `test_parity` terkompilasi bersih dengan `nvcc` di T4 dan mencetak `[OK] Arena allocated ...` tanpa *memory leak* atau *warning* kritis.
  - Bukti: lolos compile + run di 1x T4 FP32; `tests/test_parity.cu` mencetak `[OK] Arena allocated %zu B / %zu B`.

### Fase 1: Implementasi 6 Kernel Inti & Verifikasi Gate 0 (`[G0]`)
- [ ] **1.1** Tulis `tests/gen_oracle.py` (FP64 reference dumper) dan format loader biner di `tests/test_parity.cu`.
- [ ] **1.2** Implementasikan & luluskan *parity* (`< 1e-4` FP32) untuk `src/kernels/rmsnorm.cu` (fwd + bwd, `float4` + *warp shuffle*).
- [ ] **1.3** Implementasikan & luluskan *parity* untuk `src/kernels/gemm.cu` (`cuBLASLt` row-major wrapper, fwd + bwd $dX, dW$).
- [ ] **1.4** Implementasikan & luluskan *parity* untuk `src/kernels/rope_qknorm.cu` (QK-Norm + Split-Half RoPE fwd + bwd).
- [ ] **1.5** Implementasikan & luluskan *parity* untuk `src/kernels/swiglu.cu` (fwd + bwd).
- [ ] **1.6** Implementasikan & luluskan *parity* untuk `src/kernels/attention.cu` (GQA + *online softmax* + *mask* Prefix-Bidirectional & Branch-Isolated, fwd + bwd).
- [ ] **1.7** Implementasikan & luluskan *parity* untuk `src/kernels/loss_chunked.cu` (Chunked Cross-Entropy + Auxiliary Z-Loss, fwd + bwd).
- [ ] **1.8** Implementasikan `src/kernels/adamw.cu` (Fused AdamW + *global gradient norm clipping* $\|\nabla\|_2 \le 1.0$).
- [ ] **1.9** Rakit `src/model/gate_v0.cu` (Proxy 15M), `src/core/dataloader.cpp` (`mmap` `uint16_t`), `src/core/checkpoint.cpp`, dan `src/train.cu`.
- [ ] **1.10 Exit Criteria (GATE 0 GO/NO-GO):**
  - Seluruh 6 kernel lolos *Golden-Parity* (`max abs err < 1e-4` di T4 FP32).
  - Uji *overfit* 1 batch ($4 \times 512$ token) menurunkan *loss* mulus mendekati $0.0$.
  - `test_determinism` lolos: stop di step 50 $\to$ *resume checkpoint* $\to$ *loss* step 51 **bitwise identical** dengan *run* kontinu.

### Fase 2: Custom Tokenizer & Pipeline Data Biner (`[G0]` $\to$ `[G1+]`)
- [ ] **2.1** Kumpulkan sampel korpus tokenizer ($40\%$ edukasi EN+ID, $40\%$ kode, $20\%$ OpenAPI/MCP).
- [ ] **2.2** Latih BPE Tokenizer $V = 32768$ (`data/train_tokenizer.py`) + reservasi 32 *special control tokens*.
- [ ] **2.3** Verifikasi efisiensi kompresi pada JSON schema ($+20\%$ *bytes-per-token* vs tokenizer umum) dan uji 100% *round-trip* pada $100.000$ sampel.
- [ ] **2.4** Implementasikan *binary packer* `data/pack_pretrain.py` (menghasilkan shard `.bin` ber-header 1024B + `uint16_t` + CRC32).
- [ ] **2.5** Uji kecepatan *streaming* `dataloader.cpp` via `mmap` dan verifikasi *throughput* I/O tidak mem-block GPU.

### Fase 3: Upgrade Kernel `[G1+]` & Mini-Ablation Gate 1
- [ ] **3.1** Pindah/uji kompilasi mode BF16 (`-DAPHELION_USE_BF16=ON`) di GPU SM80+ (L4/A100/H100) dan ulangi `test_parity` (`max abs err < 1e-2`).
- [ ] **3.2** Upgrade `attention.cu` ke **FlashMask 1D** + **3:1 Sliding Window ($W = 512$) & Global NoPE**; luluskan *parity* terhadap versi standar Gate 0.
- [ ] **3.3** Implementasikan `src/kernels/mhc.cu` ($n=2$, 4 iterasi Sinkhorn-Knopp di register) + verifikasi *finite-difference gradient check*.
- [ ] **3.4** Implementasikan `src/kernels/set_pointer.cu` (2x SAB tanpa RoPE + `ABSTAIN` anchor + Pointer Readout) dan verifikasi secara empiris bahwa permutasi acak opsi menghasilkan *max diff* probabilitas $< 10^{-5}$.
- [ ] **3.5** Implementasikan `src/kernels/muon.cu` (5-step Newton-Schulz untuk matriks 2D) + `src/core/scheduler.cpp` (WSD schedule).
- [ ] **3.6** Jalankan eksperimen $\mu$P di proksi 15M/30M untuk mengunci $\eta_{\max}$ dan $\sigma_{\text{init}}$.
- [ ] **3.7 Exit Criteria (GATE 1 GO/NO-GO):** Latih **V0 (Control)** vs **V1a (mHC-2)** masing-masing $10\text{B}$ token di 1x H100, lalu *probe* SFT di `OpenDecisions` + `When2Call`. Kunci arsitektur pemenang (buang mHC jika tidak unggul jelas).

### Fase 4: Pretraining Skala 200M (WSD) & Mid-Training OPD (Gate 2)
- [ ] **4.1** Siapkan shard `.bin` untuk $150\text{B}$ token (Stable mix $90\%$ + Decay mix $10\%$ berisikan $15\%$ *Prefix-Denoising* & dokumen $8\text{K}$).
- [ ] **4.2** Jalankan Pretraining Stage 1 & 2 (Warmup $2.000$ step + Stable LR dengan Hybrid Muon + AdamW, `weight_decay = 0.0` di *embedding*). Pantau *loss*, *grad norm*, dan MFU.
- [ ] **4.3** Simpan *branching checkpoint* sebelum fase *Decay* (cadangan ekspansi ke $300\text{B}$ token).
- [ ] **4.4** Jalankan Stage 3 (*Linear Decay* LR ke $0$ + *Context Extension* $4\text{K} \to 8\text{K}$).
- [ ] **4.5** Jalankan **Mid-Training OPD** (*per-token reverse-KL* dari guru spesialis *tool-use* $8\text{B}$--$32\text{B}$ pada trajektori *on-policy*).
- [ ] **4.6 Exit Criteria (GATE 2 GO/NO-GO):** *Pretraining* & OPD selesai tanpa *loss spike* tak pulih; *perplexity* $8\text{K}$ dan *retrieval needle-in-a-haystack* lolos ambang target.

### Fase 5: Rekayasa Dataset Keputusan & Post-Training SFT
- [ ] **5.1** Kumpulkan korpus publik (`OpenJevData-140k`, `When2Call`, `ToolACE`, `ToolMind`, `xlam-irrelevance-7.5k`) dan jalankan **dekontaminasi 10-gram** terhadap semua *benchmark test set*.
- [ ] **5.2** Jalankan `data/gen_synthetic_sab.py` untuk membangun 4 jalur sintetis: SAB Counterfactuals + Function Masking, 3-Tahap `SKILL.md` Routing, dan Soft-Target Committee (3 LLM besar).
- [ ] **5.3** Audit rasio kelas akhir: pastikan $65\%$--$70\%$ positif, $15\%$--$20\%$ *hard negatives* (SAB), $10\%$--$15\%$ *clarify*. Pack ke format `.dbin` via `data/pack_decisions.py`.
- [ ] **5.4** Implementasikan `src/kernels/loss_decision.cu` (`CE + Brier + RPS + SAB Margin`) dan luluskan *parity test*.
- [ ] **5.5** Latih **Decision SFT** (*backbone* + *Set-Pointer Head*) menggunakan **AdamW penuh** (bukan Muon).
- [ ] **5.6 (Opsional)** Uji RL (*RLCD / RPO* dengan *Brier reward* + KL ke SFT). Pertahankan **hanya jika** unggul signifikan (*paired bootstrap*, $p < 0.05$) terhadap SFT terkalibrasi.

### Fase 6: Kalibrasi, Kuantisasi & Audit Statistik (Gate 3)
- [ ] **6.1** Jalankan `eval/calibrate.cu` pada *held-out calibration set* untuk mengoptimalkan $T_{\text{choice}}, T_{\text{noul}}, T_{\text{score}}, T_{\text{gate}}$.
- [ ] **6.2** Ekspor model ke format `GGUF` (`src/inference/gguf_export.cpp`) dalam **BF16** ($385\text{ MB}$) dan **`Q8_0` + FP16 Head** ($205\text{ MB}$), lalu *fit* ulang suhu kalibrasi pada model `Q8_0`.
- [ ] **6.3** Jalankan `eval/bench_suite.py` pada `OpenDecisions`, `When2Call`, `BFCL v4`, `SABEval`, dan *holdout* `SKILL.md`. Plot **Reliability Diagram** dan **Risk-Coverage Curve**.
- [ ] **6.4 Exit Criteria (GATE 3 GO/NO-GO):**
  - ECE pasca-kalibrasi $< 0.05$.
  - *Tool hallucination* `When2Call` $< 3\%$ tanpa kolaps `simple_python_acc`.
  - *Position flip rate* saat opsi diacak $= 0.0\%$.
  - Selisih akurasi & ECE antara `BF16` vs `Q8_0` $< 0.5$ poin.
  - Latensi P95 1-pass (32 opsi) $< 12\text{ ms}$ di RTX 4090.

### Fase 7: Integrasi C ABI, Shadow Mode & Rilis Produksi
- [ ] **7.1** Tulis `src/inference/engine.cu` (*zero-copy 1-pass inference*) dan ekspos antarmuka C murni di `include/aphelion/c_api.h` (`aphelion_init`, `aphelion_decide`, `aphelion_free`).
- [ ] **7.2** Pasang aturan eskalasi deterministik di *agent gateway* ($\hat{p}_{\max} > 0.85$ / $< 0.20$ langsung eksekusi; zona $0.20$--$0.85$ eskalasi ke LLM besar) + pastikan *sandbox* izin eksekusi tetap dikunci di kode aplikasi.
- [ ] **7.3** Jalankan **Shadow Mode** di *traffic* agen nyata untuk memantau *distribution drift* dan mengaudit ECE produksi sebelum pengalihan *traffic* penuh.
- [ ] **7.4** Dokumentasikan hasil ablasi Gate 1, kurva *loss* Gate 2, dan *reliability diagram* Gate 3 sebagai laporan riset (*Technical Report / Model Card*) di repositori.