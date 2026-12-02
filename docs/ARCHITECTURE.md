# crgemm architecture

This document explains what crgemm guarantees, why that guarantee is cheap for block-scaled formats, and how the code is laid out so that new formats, kernels, and CPUs can join without weakening it. The build order lives in [PLAN.md](PLAN.md). Numbers marked "measured" come from the prototypes in `research/prototypes/` on an Apple M5 on 2026-12-01.

## The numerical contract

crgemm computes `C = A · Bᵀ` for MXFP4 matrices `A` (M × K) and `B` (N × K). Each output is the exact real dot product, rounded once to FP32.

- Rounding is round-to-nearest-even with IEEE 754 subnormals. A result past the FP32 range becomes ±Inf.
- An exact-zero result is `+0.0`. The real value has no sign of zero, so the contract fixes one.
- The OCP MX v1.0 spec defines scale byte `0xFF` as NaN. A NaN scale anywhere in a reduction makes that output NaN.
- K is a multiple of 32. The C ABI rejects any other shape.

Every kernel returns the same bits for every thread count, tile shape, split-K factor, and batch size. Each kernel computes the exact sum, so the reduction order cannot change the answer. Determinism follows from the contract. It is not a mode.

`CRGEMM_CONTRACT_VERSION` names the contract. A change to any output bit for any input is a major version change.

This contract is the project's claim. Fixed-order and batch-invariant kernels already give run-to-run determinism on one implementation. A correctly rounded result is the same on every implementation that meets the spec, on any vendor's hardware, which fixed-order kernels cannot promise.

## Why exactness is cheap for MXFP4

An E2M1 element is `M/2`, with `M` in {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}. An E8M0 scale byte `E` means `2^(E−127)`. For block `b` of 32 elements:

- The block sum `S_b = Σ Ma·Mb` satisfies `|S_b| ≤ 32 · 144 = 4608 < 2^13`. `SDOT` (`vdotq_s32`) computes it exactly in int32.
- The dot product is `2^−256 · Σ_b S_b · 2^(t_b)`, where `t_b = Ea_b + Eb_b` is in [0, 508].

So the only wide arithmetic is the cross-block sum, and it runs once per 32 multiply-adds. Each kernel picks its accumulator from the scales before any arithmetic. Let `nb = K/32` and `spread = max(t_b) − min(t_b)`.

| Condition on `spread` | Accumulator | Exact |
| --- | --- | --- |
| `spread ≤ 30` | One int64 accumulator. `vmlal_n_s32` adds each block sum times `2^(t_b − t_min)`. | yes, for K below 2^24 |
| `spread ≤ 61` | Two int64 accumulators anchored 31 binades apart, merged in int128 once per output. | yes |
| any spread up to 508 | 18 carry-save digits of 32 bits. | yes |

The window is 30 binades because `vmlal_n_s32` takes an int32 multiplier, and `2^30` is the largest power of two in int32. The int64 sum cannot overflow while `nb · 4608 · 2^30 < 2^63`.

The spread test is an integer comparison on bytes the kernel already loads. It is sound by construction. It replaces the floating-point error-bound certifier from the prospectus.

One integer routine, `round.hpp`, does the final round-to-nearest-even. In the FP32 normal range, the hardware int64-to-float conversion (`scvtf`) already rounds correctly, and the scale by `2^(t_min − 256)` is exact. A subnormal result goes through the integer routine instead, because converting and then scaling would round twice.

### Evidence from prototype P1

`research/prototypes/p1_certify.py` compares NEON-style FP32 accumulation, with four lanes and a pairwise reduce, against a Python bigint oracle. It ran 2,000 dot products for each of 18 configurations, using synthetic data and one seed (measured).

| Data | K | Median scale spread | FP32 accumulation correctly rounded | Prospectus certifier passes, FP32 output | Certifier passes, BF16 output | int64 window exact |
| --- | --- | --- | --- | --- | --- | --- |
| Gaussian, flat scales | 4096 | 2 | 100% | 0% | 84% | 100% |
| Gaussian, 0.5% of channels at 64× | 11008 | 8 | 100% | 0% | 78% | 100% |
| Student-t (3 dof) activations | 11008 | 5 | 100% | 0% | 61% | 100% |
| Gaussian, block scales spread 8 binades | 4096 | 16 | 88% | 0% | 93% | 100% |
| Gaussian, block scales spread 16 binades | 11008 | 32 | 13% | 0% | 87% | 100% |

Rerun it with `python3 research/prototypes/p1_certify.py`, which takes about 13 seconds.

The table supports three conclusions.

1. The prospectus certifier passed 0 of 36,000 outputs for FP32 output. With FP32 accumulation and FP32 output, the bound `γ_n · Σ|terms|` is always wider than half an ulp. A certifier needs an accumulator wider than the output.
2. FP32 accumulation was already correctly rounded on every output when the scale spread stayed at or below 10 binades, outlier data included. Rounding errors and order dependence appeared only past about 16 binades. Scale spread predicts drift. Outliers alone do not.
3. The int64 window was exact on every output in every configuration.

### Evidence from prototype P2

`research/prototypes/p2_accum_bench/` times four ways to do the cross-block accumulate on one M5 core with N = 4096. Block scales come from [120, 134], which gives a spread near 28 binades. Each cell is the median of 11 interleaved runs, in nanoseconds per output. Every exact variant matched a scalar int128 reference on every output (measured).

| Accumulate | K = 4096, M = 1 | K = 11008, M = 1 | K = 4096, M = 8 | K = 11008, M = 8 |
| --- | --- | --- | --- | --- |
| FP32 `fmla`, not exact | 60.5 | 165.2 | 34.9 | 96.3 |
| int64 `vmlal_n_s32`, exact | 63.1 | 171.8 | 42.7 | 114.1 |
| int64 `sshl` and add, exact | 92.2 | 248.9 | 66.9 | 184.4 |
| float64 `fmla`, exact in this scale range | 83.0 | 223.6 | 57.5 | 154.8 |

Build it with `clang++ -std=c++17 -O3 -mcpu=native -o bench research/prototypes/p2_accum_bench/bench.cpp`. Run it with `./bench 11`, where the argument is the number of rounds. Raw output is in `run1.txt` and `run2.txt`.

The table supports three conclusions.

1. The exact `vmlal_n_s32` accumulate costs 4% more than FP32 on GEMV and 19 to 22% more at M = 8. The shift form costs 51 to 92% more, because it needs four more vector instructions per block. Instruction count sets the price, so the kernels use the multiply form.
2. NEON instruction issue limits every variant. Memory does not. Decode plus `SDOT` alone takes 87% of the FP32 kernel's time on GEMV, and decode takes 62% of that. A faster decode helps every kernel more than any change to the accumulate.
3. The FP32 kernel was correctly rounded on 24% of outputs at K = 4096. That agrees with the high-spread rows of the P1 table.

The prospectus certifier cannot recover the gap at M = 8, because it never passes for FP32 output. PLAN.md records what to do if the gap survives the I8MM kernel and threading. These numbers come from one thread. With several threads, GEMV shapes may become memory-bound, which would shrink the gap. That is inferred, not measured.

## FP8

E4M3 values are fixed-point numbers of 18 bits. Products need 36 bits, so float64 accumulation of E4M3 products is exact while `36 + log2(K) ≤ 53`, which allows K up to 2^17. E5M2 values need 32 bits and products need 64, so E5M2 needs int128 or the carry-save digits.

A 32-element FP8 block sum does not fit int32, so `SDOT` does not apply directly. Correctness is settled. Speed is an open fork with three candidates.

- Accumulate in float64. Exact for E4M3, but two lanes per instruction.
- Split each value into int8 pieces and use `SDOT` on each piece pair. This is the Ozaki scheme.
- Use SME `SMOPA` with int16 inputs and int64 accumulators. The M5 reports `FEAT_SME_I16I64` (measured with `sysctl`).

The M5 reports no FP8 conversion instructions, so every candidate decodes FP8 in software. A prototype at the start of the FP8 work picks one.

With per-tensor FP32 scales, the contract is `RN(s_a · s_b · Σ a_i·b_i)`, with the scale product taken exactly before the single rounding.

## The oracle chain

Each level is verified against the level above it, at a larger scale than the level above can run.

| Level | Implementation | Verified against | Volume |
| --- | --- | --- | --- |
| 0 | `python/crgemm/oracle.py`. Python integers, summed per element | Hand-built cases with known answers | All rounding edge cases |
| 1 | `src/ref/`. Scalar C++, summed per block into carry-save digits | Level 0 | 10^6 cases per CI run |
| 2 | `src/neon/`, `src/sme/`. SIMD kernels | Level 1 | 10^5 cases per PR, 10^8 nightly |

Levels 0 and 1 differ on purpose. Level 0 sums per element and level 1 sums per block, so one shared mistake has to appear in two unrelated code shapes to go unnoticed.

Four metamorphic tests need no oracle at all. Each one changes the input in a way that must not change the output bits.

- Permute the K blocks of `A` and `B` together.
- Split K into parts and merge the partial accumulators.
- Add rows to `A`, which is the batch-invariance test.
- Change the thread count.

A 256-bit MPFR oracle, as the prospectus proposes, is not exact here. Product scales span `2^−256` to `2^265`, so an adversarial sum needs more than 520 bits. MPFR also ignores subnormals unless the caller sets the exponent range and calls `mpfr_subnormalize`. Python integers are exact for any input and need no dependency.

## Code layout

This is the target layout. [PLAN.md](PLAN.md) says which pull request creates each file.

```text
crgemm/
├── include/crgemm/crgemm.h      The C ABI. The only public C interface.
├── src/
│   ├── abi.cpp                  Validates every argument, then calls the registry.
│   ├── round.hpp                The one integer round-to-nearest-even routine.
│   ├── accum.hpp                int64, int128, and carry-save accumulators.
│   ├── kernels.cpp              The kernel registry table.
│   ├── cpu_features.cpp         sysctl on macOS, getauxval on Linux.
│   ├── ref/mxfp4_ref.cpp        Oracle level 1.
│   ├── neon/mxfp4_sdot.cpp      SDOT kernel.
│   ├── neon/mxfp4_i8mm.cpp      SMMLA tile kernel.
│   └── sme/mxfp4_smopa.cpp      SME2 kernel.
├── python/crgemm/
│   ├── _lib.py                  ctypes bindings for crgemm.h.
│   ├── oracle.py                Oracle level 0.
│   ├── ops.py                   torch.library custom op.
│   └── nn.py                    CRLinear.
├── tests/                       pytest. Oracle, differential, and metamorphic tests.
├── benchmarks/                  C++ timing harness.
└── research/                    Prototypes, the drift study, and the QAT study.
```

### Data shapes

One layout reaches the kernels.

```c
typedef struct {
	size_t rows, k;          /* k % 32 == 0 */
	const uint8_t *codes;    /* rows x k/2 bytes. Element 2i is the low nibble. */
	const uint8_t *scales;   /* rows x k/32 bytes of E8M0 */
} crgemm_mx_matrix;
```

Both operands are K-major, which matches `nn.Linear` weights, so `Y = X · Wᵀ` needs no transpose. Converters for GGUF `block_mxfp4` and `torch.float4_e2m1fn_x2` live in Python at the edge. No kernel knows about them.

### The kernel registry

`kernels.cpp` holds one table. Each entry names a kernel, its format, the CPU features it needs, and its function pointer. The dispatcher takes the first entry the CPU supports. Tests and benchmarks loop over the same table, so a kernel is tested from the moment it is registered.

`CRGEMM_KERNEL=<name>` forces one entry. With it, a runner that has I8MM still tests the SDOT and reference kernels.

## The Python and PyTorch boundary

The C ABI is the only native interface. `abi.cpp` validates the arguments and returns a status code. Exceptions never cross it. Code behind it trusts its inputs.

Python calls the library through `ctypes`. PyTorch support uses `torch.library.custom_op` in Python, which passes `tensor.data_ptr()` to the C ABI, plus `register_fake` for `torch.compile`. The library never links libtorch or the Python C API, which has two effects.

- One wheel per platform covers every Python and PyTorch version.
- A PyTorch release cannot break the build, because there is no PyTorch ABI to break.

The cost is about a microsecond of Python dispatch per call, which is small next to a CPU GEMM.

## Parallelism

Exact accumulators are associative. Splitting K and merging partial accumulators therefore returns the same bits as one pass. Threads split the M × N tiles first, and they split K only when M · N is too small to fill the cores, as in a GEMV. No kernel needs a deterministic mode.

## Autograd

The forward pass `Y = X · Wᵀ` reduces over input features, so the MX blocks run along K. Backward reduces over different axes.

- `dX = dY · W` reduces over output features, so `W` must be quantized again in blocks along N. That gives different values from the forward quantization.
- `dW = dYᵀ · X` reduces over the batch, so both operands are quantized again along the batch axis.

The prospectus does not say which of these GEMMs run in MXFP4 and which stay in BF16. `CRLinear` cannot be specified until that is decided. [PLAN.md](PLAN.md) lists it as an open decision.

## CI and hardware coverage

| Runner | DotProd | I8MM | SME2 |
| --- | --- | --- | --- |
| GitHub-hosted macOS arm64 | yes | no, M1-class (inferred, check before relying on it) | no |
| GitHub-hosted `ubuntu-24.04-arm` | yes | yes, Neoverse N2 (inferred, check) | no |
| Developer Apple M5 | yes | yes | yes (measured) |

Hosted runners cannot test SME2. The SME2 kernel is verified on the M5 before merge, and CI marks it as not covered.

## Benchmarks

macOS gives user code no cycle counter. `mach_absolute_time` ticks at 24 MHz on Apple Silicon, and the PMU needs `kperf` and root. The harness reports nanoseconds and GMAC/s, and reports cycles only from a `kperf` run.

The harness alternates kernels in each round, runs each kernel at least seven times, and reports the median and range. It also counts outputs that differ from the reference.

Speed claims compare against outside code, not only against crgemm's own FP32 kernel. The two outside baselines are llama.cpp's MXFP4 dot product and Arm KleidiAI.

## Prior art

- ExBLAS, by Iakymchuk, Collange, Defour, and Graillat, computes correctly rounded and reproducible BLAS on GPUs with Kulisch accumulators. It is the closest prior work.
- ReproBLAS, by Demmel and Nguyen, gives reproducible summation with binned accumulators. Its results are reproducible, not correctly rounded.
- The Ozaki scheme splits floating-point matrices into integer slices whose products are exact. Recent work runs it on int8 matrix units.
- Thinking Machines' 2025 post "Defeating Nondeterminism in LLM Inference" removes batch-size dependence with batch-invariant kernels and a fixed reduction order. It does not need exact arithmetic.
