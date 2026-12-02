# crgemm build plan

This plan turns the prospectus into 14 pull requests. Each pull request is one change with its own evidence, and an owner works through it box by box. [ARCHITECTURE.md](ARCHITECTURE.md) explains the design that these pull requests build.

## What changes from the prospectus

- Tier 3, the certified hybrid, is removed. Prototype P1 showed that its FP32 error-bound check passed 0 of 36,000 outputs. Kernels choose an exact accumulator from an integer test on the block scales instead.
- The exact path costs 4% over FP32 accumulation on GEMV and 19 to 22% at M = 8, measured by prototype P2 on one M5 core. The prospectus assumed exactness was expensive enough to need a fast path.
- Kernels use `SDOT`, `SMMLA`, and `SMOPA`. The `vmull_s8` and `vpadalq_s16` path predates Armv8.2 and is dropped.
- The level-0 oracle uses Python integers. A 256-bit MPFR oracle is not exact over the MX scale range.
- Bindings use a C ABI with `ctypes` and `torch.library.custom_op`. The plan drops pybind11 and C++ torch operator registration.
- Research question 1 measures block-scale spread on real weights before it counts rounding flips. The QAT study waits on two open decisions.
- The four phases become 14 pull requests. Each one lands only with unit, live, and perf evidence.

## Landing order and dependencies

| PR | Title | Depends on | Can run in parallel with |
| --- | --- | --- | --- |
| 1 | `build: CMake, CI, and the C ABI header` | trunk | 2 |
| 2 | `feat(oracle): bigint MXFP4 oracle and rounding` | trunk | 1 |
| 3 | `feat(ref): scalar exact reference behind the C ABI` | 1, 2 | none |
| 4 | `feat(dispatch): kernel registry and CPU detection` | 3 | none |
| 5 | `feat(bench): timing harness and FP32 baseline kernel` | 4 | 10, 12 |
| 6 | `feat(neon): exact SDOT kernel` | 5 | 10, 12 |
| 7 | `feat(bench): llama.cpp and KleidiAI baselines` | 6 | 8, 9, 13 |
| 8 | `feat(neon): I8MM tile kernel` | 6 | 7, 9, 13 |
| 9 | `feat(threads): tile and split-K parallelism` | 6 | 7, 8, 13 |
| 10 | `feat(python): torch custom op and CRLinear forward` | 3 | 5 to 9, 12 |
| 11 | `research: real-model scale spread and drift` | 6, 10, decision 3 | 12, 13 |
| 12 | `feat(fp8): E4M3 and E5M2 exact path` | 4 | 5 to 11 |
| 13 | `feat(sme): SME2 SMOPA kernel` | 6 | 7, 8, 9 |
| 14 | `research: QAT study` | 10, 11, decisions 2 and 4 | none |

After PR 4, three streams can run at once. They are the kernel stream (PRs 5 to 9 and 13), the Python stream (PR 10), and the FP8 stream (PR 12). Their files do not overlap, with two exceptions. Each kernel adds one line to `src/kernels.cpp` and one line to `CMakeLists.txt`. Merge those pull requests one at a time and resolve the one-line conflicts by hand.

## Open decisions for the operator

No prototype can settle these four questions.

1. Output formats for version 1. The choice is FP32 only, or FP32 and BF16. Each output format is its own rounding target in the contract.
2. Backward semantics for `CRLinear`. `dX` and `dW` reduce over different axes, so each needs a new quantization. Decide which backward GEMMs run in MXFP4 and which run in BF16.
3. Real weights for the drift study. gpt-oss ships its expert weights in MXFP4, so they need no extra quantization step. A download is several gigabytes.
4. The QAT scale. Training costs about `6 × parameters × tokens` FLOPs, which is about 8 × 10^15 FLOPs for a 135M-parameter model on 10M tokens. Estimate the wall time from PR 9's measured throughput, multiplied by seeds and by two arms, before you commit to a model size.

## PR 1. `build: CMake, CI, and the C ABI header`

- [ ] Depends on trunk.
- [ ] Files: `CMakeLists.txt`, `include/crgemm/crgemm.h`, `src/abi.cpp`, `pyproject.toml`, `python/crgemm/__init__.py`, `python/crgemm/_lib.py`, `.github/workflows/ci.yml`, `.gitignore`.
- [ ] Change: a shared library that exports `crgemm_contract_version()` and declares `crgemm_mxfp4_gemm`, which returns `CRGEMM_ENOTIMPL` for now.
- [ ] Result: `python -c "import crgemm; print(crgemm.contract_version())"` prints `1`.
- [ ] Unit: a pytest checks the version and checks that each invalid argument returns its status code. The invalid arguments are a null pointer, K not divisible by 32, and a zero dimension.
- [ ] Live: CI passes on the hosted macOS arm64 runner and on `ubuntu-24.04-arm`. The CI log prints the CPU model and the feature flags of each runner, which settles the coverage table in ARCHITECTURE.md.
- [ ] Perf: none. This pull request has no compute path. Say so in the pull request body.

## PR 2. `feat(oracle): bigint MXFP4 oracle and rounding`

- [ ] Depends on trunk. It is pure Python and can merge before or after PR 1.
- [ ] Files: `python/crgemm/oracle.py`, `tests/test_oracle.py`.
- [ ] Change: `round_to_f32(n, e)` rounds `n · 2^e` to FP32 with round-to-nearest-even, subnormals, and overflow. `mxfp4_dot` sums per element with Python integers.
- [ ] Result: `oracle.mxfp4_dot(...)` returns the correctly rounded FP32 value for any input.
- [ ] Unit: these hand-built cases pass.
  - `1 + 2^−24` rounds to `1.0`.
  - `1 + 3·2^−24` rounds to `1 + 2^−22`.
  - `2^−150` rounds to `+0.0`.
  - `3·2^−151` rounds to `2^−149`.
  - `(2^24 − 0.5) · 2^104` rounds to `+Inf`.
- [ ] Unit: `round_to_f32` matches NumPy's single rounding from float64 on 10^5 random values that are exact in float64.
- [ ] Live: the oracle reproduces the P1 "correctly rounded" column within 0.1 points when it replaces the prototype's rounding function.
- [ ] Perf: none. The oracle's speed only sets test budgets.

## PR 3. `feat(ref): scalar exact reference behind the C ABI`

- [ ] Depends on PR 1 and PR 2.
- [ ] Files: `src/round.hpp`, `src/accum.hpp`, `src/ref/mxfp4_ref.cpp`, `src/abi.cpp`, `python/crgemm/_lib.py`, `tests/gen.py`, `tests/test_ref.py`.
- [ ] Change: `crgemm_mxfp4_gemm` computes every output with the carry-save accumulator and `round.hpp`.
- [ ] Result: `crgemm.mxfp4_gemm(a, b)` returns a float32 NumPy array.
- [ ] Unit: `tests/gen.py` generates adversarial inputs, and the reference matches the oracle on 10^6 of them with 0 mismatches. The generator covers these cases.
  - Exact ties that round down to even and up to even.
  - Cancellation, such as `+2^254 − 2^254 + 2^−256`.
  - Scale spreads of every value from 0 to 508.
  - Subnormal results, overflow to Inf, and NaN scales.
  - All-negative-zero codes.
  - K = 32 and K = 2^16.
- [ ] Unit: the four metamorphic tests in ARCHITECTURE.md pass. They are block permutation, split K, added rows, and thread count. The thread-count test is trivial until PR 9.
- [ ] Live: from a fresh clone, `pip install -e .` and a 64 × 4096 × 4096 problem match the oracle on 1,000 sampled outputs.
- [ ] Perf: record outputs per second at K = 4096 on the M5 as the first trunk baseline. This pull request has no fail threshold. The number sets the fuzz budget for PR 6.

## PR 4. `feat(dispatch): kernel registry and CPU detection`

- [ ] Depends on PR 3.
- [ ] Files: `src/kernels.cpp`, `src/cpu_features.cpp`, `src/abi.cpp`, `tests/test_dispatch.py`.
- [ ] Change: a registry table with the reference as its only entry, CPU feature detection, and the `CRGEMM_KERNEL` override.
- [ ] Result: `crgemm.kernels()` lists each registered kernel and whether this CPU can run it.
- [ ] Unit: every test from PR 3 loops over the registry. An unknown `CRGEMM_KERNEL` name returns `CRGEMM_EINVAL`.
- [ ] Live: on the M5, detection reports DotProd, I8MM, and SME2, matching `sysctl hw.optional.arm`. On `ubuntu-24.04-arm`, it matches `/proc/cpuinfo`.
- [ ] Perf: the PR 3 benchmark through the registry stays within 2% of the PR 3 baseline, median of 7 runs.

## PR 5. `feat(bench): timing harness and FP32 baseline kernel`

- [ ] Depends on PR 4.
- [ ] Files: `benchmarks/harness.cpp`, `src/neon/mxfp4_fp32.cpp`, `src/kernels.cpp`, `CMakeLists.txt`.
- [ ] Change: an FP32-accumulate NEON kernel, registered as benchmark-only and never chosen by the dispatcher, plus a harness. The harness alternates kernels, runs each at least 7 times, and prints the median, the range, and the mismatch count against the reference.
- [ ] Result: `benchmarks/harness --shapes llm` prints one row per kernel per shape. The shapes are M in {1, 32, 512, 2048} and K, N in {4096, 11008}.
- [ ] Unit: the FP32 kernel's mismatch rate against the reference on P1's data matches the P1 table within 1 point.
- [ ] Live: the harness runs on the M5 and on CI. CI only checks that it runs. It does not gate on timings.
- [ ] Perf: this pull request records the FP32 baseline on the M5. It fails if run-to-run spread exceeds 5% of the median, because a noisy harness cannot gate PR 6.

## PR 6. `feat(neon): exact SDOT kernel`

- [ ] Depends on PR 5.
- [ ] Files: `src/neon/mxfp4_sdot.cpp`, `src/accum.hpp`, `src/kernels.cpp`, `CMakeLists.txt`.
- [ ] Change: a `vqtbl1q_s8` decode, `vdotq_s32` block sums, and an int64 accumulate with `vmlal_n_s32` by `2^(t_b − t_min)`. The integer spread test picks one window, two windows, or the carry-save digits, as the accumulator table in ARCHITECTURE.md describes. Prototype P2 showed that the `vshlq_s64` form costs four more vector instructions per block, so this kernel does not use it.
- [ ] Result: the dispatcher picks `neon_sdot` on any CPU with DotProd.
- [ ] Unit: 10^5 cases per PR and 10^8 nightly, bit-exact against the reference. The cases include spreads of 31 to 508 to force each fallback.
- [ ] Live: CRLinear from PR 10, or the Python API if PR 10 has not landed, runs one real layer's weights and matches the reference.
- [ ] Perf: GMAC/s against the PR 5 FP32 baseline at every harness shape. This pull request fails if the exact kernel's median is more than 15% slower than the FP32 baseline at any shape with M = 1. P2 measured 4% at M = 1, so 15% leaves room for the spread test and the fallbacks.

## PR 7. `feat(bench): llama.cpp and KleidiAI baselines`

- [ ] Depends on PR 6.
- [ ] Files: `benchmarks/external/`, `benchmarks/harness.cpp`.
- [ ] Change: the harness times llama.cpp's MXFP4 dot product and a KleidiAI int4 matmul on the same shapes. llama.cpp pairs MXFP4 weights with Q8_0 activations, so the report labels that difference.
- [ ] Result: the harness prints the outside baselines next to crgemm's kernels.
- [ ] Unit: each outside baseline's output agrees with the reference within its documented error. This check proves that the work ran.
- [ ] Live: the harness runs at a pinned upstream commit, recorded in `benchmarks/external/VERSIONS`.
- [ ] Perf: this pull request only reports. The report names the limiter for each kernel, from a profile run that is not used for timing.

## PR 8. `feat(neon): I8MM tile kernel`

- [ ] Depends on PR 6.
- [ ] Files: `src/neon/mxfp4_i8mm.cpp`, `src/kernels.cpp`, `CMakeLists.txt`.
- [ ] Change: a `vmmlaq_s32` kernel for M ≥ 2 with a 2 × 2 output micro-tile per instruction.
- [ ] Unit: the same fuzz and metamorphic suites as PR 6, run on the M5 and on `ubuntu-24.04-arm`.
- [ ] Live: `CRGEMM_KERNEL=neon_i8mm` and `CRGEMM_KERNEL=neon_sdot` return identical bits on a 512 × 4096 × 4096 problem.
- [ ] Perf: this pull request fails unless `neon_i8mm` beats `neon_sdot` at M ≥ 32, median of 7.
- [ ] Perf: report the gap to the FP32 baseline at M ≥ 32. P2 measured 19 to 22% at M = 8 for the SDOT form. If the gap is still above 15% after PR 9, record the decision in this pull request. The two options are to accept the gap, or to route outputs with `spread ≤ 24 − ⌈log2(nb · 4608)⌉` to FP32 accumulation, which is exact under that test. Do not add an error-bound certifier.

## PR 9. `feat(threads): tile and split-K parallelism`

- [ ] Depends on PR 6.
- [ ] Files: `src/parallel.cpp`, `src/abi.cpp`, `tests/test_metamorphic.py`.
- [ ] Change: a thread pool that splits M × N tiles, and that splits K for GEMV shapes and merges the partial accumulators.
- [ ] Unit: outputs are bit-identical for 1, 2, 3, 7, and 10 threads and for split-K factors 1 to 8.
- [ ] Live: a 2048 × 11008 × 4096 problem on 10 threads matches 1 thread bit for bit.
- [ ] Perf: this pull request fails if 10-thread scaling is below 6× at M = 2048. Report the limiter, either memory bandwidth or compute, with the bytes-per-second arithmetic. P2 measured one core streaming weights at 34 to 36 GB/s, so GEMV shapes may hit memory bandwidth before 10 threads. If they do, the exact kernel's compute gap shrinks too. Measure both kernels at full thread count.

## PR 10. `feat(python): torch custom op and CRLinear forward`

- [ ] Depends on PR 3.
- [ ] Files: `python/crgemm/ops.py`, `python/crgemm/nn.py`, `python/crgemm/convert.py`, `tests/test_torch.py`.
- [ ] Change: `crgemm::mxfp4_matmul` through `torch.library.custom_op`, `register_fake`, converters from `torch.float4_e2m1fn_x2` and GGUF, and a forward-only `CRLinear`.
- [ ] Unit: `torch.library.opcheck` passes. `torch.compile` traces a model with `CRLinear` and does not break the graph.
- [ ] Live: a small Hugging Face model with its linear layers swapped for `CRLinear` produces logits that are identical across batch sizes 1, 7, and 64.
- [ ] Perf: Python dispatch overhead per call stays under 5 µs, median of 1,000 calls.

## PR 11. `research: real-model scale spread and drift`

- [ ] Depends on PR 6, PR 10, and decision 3.
- [ ] Files: `research/drift/`.
- [ ] Change: a script that measures the distribution of block-scale spread per layer on real MXFP4 weights and activations. It then counts outputs where FP32 accumulation differs from crgemm, at FP32 output and at BF16 output.
- [ ] Result: a per-layer table and a plot of flip rate against scale spread.
- [ ] Live: the script runs on one full model. Its synthetic-data mode reproduces the P1 table.
- [ ] Perf: none. This pull request is a study.

## PR 12. `feat(fp8): E4M3 and E5M2 exact path`

- [ ] Depends on PR 4.
- [ ] Files: `python/crgemm/oracle.py`, `src/ref/fp8_ref.cpp`, `src/neon/fp8_*.cpp`, `src/kernels.cpp`, `research/prototypes/p3_fp8/`.
- [ ] Change: first, a prototype that compares the three FP8 strategies in ARCHITECTURE.md. Then the oracle, the reference, and the winning kernel.
- [ ] Unit: the oracle chain and the metamorphic suites, now covering FP8.
- [ ] Live: an FP8 checkpoint layer matches the oracle on 1,000 sampled outputs.
- [ ] Perf: the prototype's measured winner, with the benchmark checklist applied, is the trunk baseline for later FP8 work.

## PR 13. `feat(sme): SME2 SMOPA kernel`

- [ ] Depends on PR 6.
- [ ] Files: `src/sme/mxfp4_smopa.cpp`, `src/kernels.cpp`, `CMakeLists.txt`.
- [ ] Change: int8 `SMOPA` outer products into int32 ZA tiles for block sums, with cross-block accumulation outside streaming mode.
- [ ] Unit: the full fuzz suite on the M5. CI reports the SME2 kernel as not covered.
- [ ] Live: `CRGEMM_KERNEL=sme_smopa` matches `neon_i8mm` bit for bit on every harness shape.
- [ ] Perf: this pull request fails unless `sme_smopa` beats `neon_i8mm` at M ≥ 512. Report the cost of entering and leaving streaming mode separately.

## PR 14. `research: QAT study`

- [ ] Depends on PR 10, PR 11, and decisions 2 and 4.
- [ ] Files: `research/qat/`.
- [ ] Change: one training script with two arms, FP32-accumulated MXFP4 and crgemm, with several seeds per arm.
- [ ] Result: loss curves with a band across seeds, plus a test of whether the arms differ by more than the spread between seeds.
- [ ] Live: both arms run from one command on the chosen model.
- [ ] Perf: none. Record the wall time per arm.
- [ ] Before any run, write down the expected result. MXFP4 quantization error is near `2^−2` relative, and FP32 accumulation error is near `2^−24 · √K`. The expected outcome is no measurable difference in loss. A difference across seeds is the finding.
