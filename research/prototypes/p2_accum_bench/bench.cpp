// Throwaway prototype: MXFP4 GEMV/GEMM cross-block accumulate cost on AArch64 (NEON, SDOT).
#include <arm_neon.h>
#include <pthread.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

static const int8_t LUTv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

enum { V_MEM, V_DEC, V_DOT, V_A, V_B, V_B2, V_C, NV };
static const char* VN[NV] = {"mem-only", "decode-only", "dec+sdot(int32 add)", "A fp32", "B int64 shl", "B2 int64 smlal", "C fp64"};

struct Dat { int K, nb, sp, M, N; uint8_t *Ac, *Bc, *As, *Bs; };
typedef void (*Fn)(const Dat&, float*, int8_t*);

static inline int tmin_pair(const uint8_t* a, const uint8_t* b, int sp) {
  uint16x8_t mn = vdupq_n_u16(0xffff);
  for (int i = 0; i < sp; i += 16) {
    uint8x16_t x = vld1q_u8(a + i), y = vld1q_u8(b + i);
    mn = vminq_u16(mn, vminq_u16(vaddl_u8(vget_low_u8(x), vget_low_u8(y)), vaddl_high_u8(x, y)));
  }
  return vminvq_u16(mn);
}
static inline float f32bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline double f64bits(uint64_t u) { double f; memcpy(&f, &u, 8); return f; }

template <int V, int MT, int NR, int M>
__attribute__((noinline)) void gemm(const Dat& d, float* C, int8_t* Ad) {
  const int K = d.K, nb = d.nb, N = d.N, sp = d.sp;
  const int8x16_t lut = vld1q_s8(LUTv);
  const uint8x16_t m0f = vdupq_n_u8(15);
  if (V >= V_DOT) {  // decode A once per call (inside timed region)
    for (int m = 0; m < MT; m++)
      for (int b = 0; b < nb; b++) {
        uint8x16_t c = vld1q_u8(d.Ac + (size_t)m * (K / 2) + b * 16);
        vst1q_s8(Ad + (size_t)m * K + b * 32, vqtbl1q_s8(lut, vandq_u8(c, m0f)));
        vst1q_s8(Ad + (size_t)m * K + b * 32 + 16, vqtbl1q_s8(lut, vshrq_n_u8(c, 4)));
      }
  }
  for (int n = 0; n < N; n += NR)
  for (int m0 = 0; m0 < MT; m0 += M) {
    const uint8_t* bc[NR];
    const uint8_t* bs[NR];
    for (int r = 0; r < NR; r++) { bc[r] = d.Bc + (size_t)(n + r) * (K / 2); bs[r] = d.Bs + (size_t)(n + r) * sp; }
    int tmin[M][NR];
    if (V == V_B || V == V_B2)
      for (int m = 0; m < M; m++)
        for (int r = 0; r < NR; r++) tmin[m][r] = tmin_pair(d.As + (size_t)(m0 + m) * sp, bs[r], sp);
    int32x4_t ai[M][NR];
    float32x4_t af[M][NR];
    int64x2_t al[M][NR], ah[M][NR];
    float64x2_t d0[M][NR], d1[M][NR];
    uint8x16_t ax[NR];
    for (int m = 0; m < M; m++)
      for (int r = 0; r < NR; r++) {
        ai[m][r] = vdupq_n_s32(0); af[m][r] = vdupq_n_f32(0); al[m][r] = ah[m][r] = vdupq_n_s64(0);
        d0[m][r] = d1[m][r] = vdupq_n_f64(0);
      }
    for (int r = 0; r < NR; r++) ax[r] = vdupq_n_u8(0);
    for (int b = 0; b < nb; b++) {
      int8x16_t lo[NR], hi[NR];
      for (int r = 0; r < NR; r++) {
        uint8x16_t c = vld1q_u8(bc[r] + b * 16);
        if (V == V_MEM) { ax[r] = veorq_u8(ax[r], c); continue; }
        lo[r] = vqtbl1q_s8(lut, vandq_u8(c, m0f));
        hi[r] = vqtbl1q_s8(lut, vshrq_n_u8(c, 4));
        if (V == V_DEC) ax[r] = veorq_u8(ax[r], veorq_u8(vreinterpretq_u8_s8(lo[r]), vreinterpretq_u8_s8(hi[r])));
      }
      if (V >= V_DOT)
        for (int m = 0; m < M; m++) {
          int8x16_t alo = vld1q_s8(Ad + (size_t)(m0 + m) * K + b * 32), ahi = vld1q_s8(Ad + (size_t)(m0 + m) * K + b * 32 + 16);
          int ea = d.As[(size_t)(m0 + m) * sp + b];
          for (int r = 0; r < NR; r++) {
            int32x4_t S = vdotq_s32(vdotq_s32(vdupq_n_s32(0), alo, lo[r]), ahi, hi[r]);
            int t = ea + bs[r][b];
            if (V == V_DOT) ai[m][r] = vaddq_s32(ai[m][r], S);
            if (V == V_A) af[m][r] = vfmaq_n_f32(af[m][r], vcvtq_f32_s32(S), f32bits((uint32_t)(t - 129) << 23));
            if (V == V_B) {
              int64x2_t sh = vdupq_n_s64(t - tmin[m][r]);
              al[m][r] = vaddq_s64(al[m][r], vshlq_s64(vmovl_s32(vget_low_s32(S)), sh));
              ah[m][r] = vaddq_s64(ah[m][r], vshlq_s64(vmovl_high_s32(S), sh));
            }
            if (V == V_B2) {
              int32_t mul = 1 << (t - tmin[m][r]);
              al[m][r] = vmlal_n_s32(al[m][r], vget_low_s32(S), mul);
              ah[m][r] = vmlal_high_n_s32(ah[m][r], S, mul);
            }
            if (V == V_C) {
              float32x4_t f = vcvtq_f32_s32(S);
              double sd = f64bits((uint64_t)(t + 767) << 52);
              d0[m][r] = vfmaq_n_f64(d0[m][r], vcvt_f64_f32(vget_low_f32(f)), sd);
              d1[m][r] = vfmaq_n_f64(d1[m][r], vcvt_high_f64_f32(f), sd);
            }
          }
        }
    }
    if (V < V_DOT) {
      if (m0 == 0) for (int r = 0; r < NR; r++) C[n + r] = (float)vaddvq_u8(ax[r]);
    } else {
      for (int m = 0; m < M; m++)
        for (int r = 0; r < NR; r++) {
          float o;
          if (V == V_DOT) o = (float)vaddvq_s32(ai[m][r]);
          else if (V == V_A) o = vaddvq_f32(af[m][r]);
          else if (V == V_C) o = (float)vaddvq_f64(vaddq_f64(d0[m][r], d1[m][r]));
          else {
            int64_t tot = vaddvq_s64(vaddq_s64(al[m][r], ah[m][r]));
            o = (float)tot * f32bits((uint32_t)(tmin[m][r] - 129) << 23);  // exact pow2 scale (== ldexpf, no subnormals here)
          }
          C[(size_t)(m0 + m) * N + n + r] = o;
        }
    }
  }
}

// cfg index: (MB,NR) pairs per total M
static const int CFG1[][2] = {{1,1},{1,2},{1,4},{1,8}};
static const int CFG8[][2] = {{8,1},{8,2},{4,1},{4,2},{4,4},{2,2},{2,4},{2,8}};
template <int V, int MT, int MB> Fn getnr(int nr) {
  switch (nr) { case 1: return gemm<V, MT, 1, MB>; case 2: return gemm<V, MT, 2, MB>; case 4: return gemm<V, MT, 4, MB>; case 8: return gemm<V, MT, 8, MB>; }
  return nullptr;
}
template <int V> Fn getm(int M, int mb, int nr) {
  if (M == 1) return getnr<V, 1, 1>(nr);
  switch (mb) { case 8: return getnr<V, 8, 8>(nr); case 4: return getnr<V, 8, 4>(nr); default: return getnr<V, 8, 2>(nr); }
}
static Fn pick(int v, int M, int mb, int nr) {
  switch (v) {
    case V_MEM: return getm<V_MEM>(M, mb, nr); case V_DEC: return getm<V_DEC>(M, mb, nr); case V_DOT: return getm<V_DOT>(M, mb, nr);
    case V_A: return getm<V_A>(M, mb, nr); case V_B: return getm<V_B>(M, mb, nr); case V_B2: return getm<V_B2>(M, mb, nr);
    default: return getm<V_C>(M, mb, nr);
  }
}

static uint64_t rs = 88172645463325252ULL;
static inline uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static float g_sink;

static double run(Fn f, const Dat& d, float* C, int8_t* Ad, int reps) {  // ns per output
  double t0 = now();
  for (int i = 0; i < reps; i++) { f(d, C, Ad); g_sink += C[(i * 977) % (d.M * d.N)]; }
  double t1 = now();
  return (t1 - t0) / ((double)reps * d.M * d.N);
}

int main(int argc, char** argv) {
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  { double t0 = now(); uint64_t x = 0; for (int i = 0; i < 100000000; i++) { asm volatile("add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1" : "+r"(x)); }
    printf("dependent-add clock estimate: %.2f GHz (x=%llu)\n", 1e9 / (now() - t0) * 1e9 / 1e9 * 1.0, (unsigned long long)x); printf("  (1e9 dependent adds in %.3f s)\n", (now() - t0) / 1e9); }
  const int N = 4096, ROUNDS = argc > 1 ? atoi(argv[1]) : 11;
  const int Ks[2] = {4096, 11008}, Ms[2] = {1, 8};
  const int order[NV] = {V_A, V_B, V_C, V_B2, V_DOT, V_DEC, V_MEM};
  for (int ki = 0; ki < 2; ki++) for (int mi = 0; mi < 2; mi++) {
    int K = Ks[ki], M = Ms[mi], nb = K / 32, sp = (nb + 15) / 16 * 16;
    Dat d{K, nb, sp, M, N, nullptr, nullptr, nullptr, nullptr};
    posix_memalign((void**)&d.Ac, 128, (size_t)M * K / 2); posix_memalign((void**)&d.Bc, 128, (size_t)N * K / 2);
    posix_memalign((void**)&d.As, 128, (size_t)M * sp); posix_memalign((void**)&d.Bs, 128, (size_t)N * sp);
    for (size_t i = 0; i < (size_t)M * K / 2; i++) d.Ac[i] = rnd();
    for (size_t i = 0; i < (size_t)N * K / 2; i++) d.Bc[i] = rnd();
    for (int m = 0; m < M; m++) for (int b = 0; b < sp; b++) d.As[(size_t)m * sp + b] = b < nb ? 120 + rnd() % 15 : 255;
    for (int n = 0; n < N; n++) for (int b = 0; b < sp; b++) d.Bs[(size_t)n * sp + b] = b < nb ? 120 + rnd() % 15 : 255;
    int8_t* Ad = (int8_t*)aligned_alloc(128, (size_t)M * K);
    float* C = (float*)aligned_alloc(128, (size_t)M * N * 4);
    // exact reference: scalar, __int128 accumulate, one RNE rounding to fp32
    std::vector<uint32_t> ref((size_t)M * N);
    {
      std::vector<int8_t> Ar((size_t)M * K), br(K);
      for (int m = 0; m < M; m++) for (int j = 0; j < K; j++) { uint8_t by = d.Ac[(size_t)m * K / 2 + j / 2]; Ar[(size_t)m * K + j] = LUTv[(j & 1) ? by >> 4 : by & 15]; }
      for (int n = 0; n < N; n++) {
        for (int j = 0; j < K; j++) { uint8_t by = d.Bc[(size_t)n * K / 2 + j / 2]; br[j] = LUTv[(j & 1) ? by >> 4 : by & 15]; }
        for (int m = 0; m < M; m++) {
          __int128 acc = 0;
          for (int b = 0; b < nb; b++) {
            int S = 0; for (int j = 0; j < 32; j++) S += Ar[(size_t)m * K + b * 32 + j] * br[b * 32 + j];
            acc += (__int128)S << (d.As[(size_t)m * sp + b] + d.Bs[(size_t)n * sp + b] - 240);
          }
          __int128 aa = acc < 0 ? -acc : acc; if (aa >= ((__int128)1 << 53)) { puts("ref overflow of exact double"); return 1; }
          float f = ldexpf((float)(double)acc, 240 - 256); memcpy(&ref[(size_t)m * N + n], &f, 4);
        }
      }
    }
    printf("\n=== K=%d M=%d N=%d  (B codes %.1f MB) ===\n", K, M, N, (double)N * K / 2 / 1e6);
    // correctness at NR=1 and tuning over NR
    const int (*cf)[2] = M == 1 ? CFG1 : CFG8; int nn = M == 1 ? 4 : 8;
    int best[NV];
    for (int v = 0; v < NV; v++) {
      double bt = 1e30; best[v] = 1;
      for (int i = 0; i < nn; i++) {
        Fn f = pick(v, M, cf[i][0], cf[i][1]);
        f(d, C, Ad);
        if (v >= V_A) {
          long eq = 0, maxulp = 0; for (size_t j = 0; j < (size_t)M * N; j++) { uint32_t u; memcpy(&u, &C[j], 4); eq += u == ref[j]; maxulp = std::max(maxulp, labs((long)(int32_t)u - (int32_t)ref[j])); }
          printf("  check %-16s MB=%d NR=%d: %ld/%d bit-equal (mismatch %.3f%%, max ulp %ld)\n", VN[v], cf[i][0], cf[i][1], eq, M * N, 100.0 * (M * N - eq) / (M * N), maxulp);
        }
        double w = run(f, d, C, Ad, 2); double tt = 1e30;
        int reps = std::max(1, (int)(30e6 / (w * M * N)));
        for (int k = 0; k < 3; k++) tt = std::min(tt, run(f, d, C, Ad, reps));
        if (tt < bt) { bt = tt; best[v] = i; }
        printf("  tune  %-20s MB=%d NR=%d: %.1f ns/out\n", VN[v], cf[i][0], cf[i][1], tt);
      }
    }
    // interleaved measurement
    std::vector<double> res[NV]; int repsv[NV];
    for (int v = 0; v < NV; v++) { double w = run(pick(v, M, cf[best[v]][0], cf[best[v]][1]), d, C, Ad, 2); repsv[v] = std::max(1, (int)(60e6 / (w * M * N))); }
    for (int r = 0; r < ROUNDS; r++) for (int oi = 0; oi < NV; oi++) { int v = order[oi]; res[v].push_back(run(pick(v, M, cf[best[v]][0], cf[best[v]][1]), d, C, Ad, repsv[v])); }
    printf("  %-22s MB,NR median ns/out   min..max        GMAC/s(med)  GB/s(B codes+scales,med)  runs=%d\n", "variant", ROUNDS);
    for (int oi = 0; oi < NV; oi++) {
      int v = order[oi]; auto x = res[v]; std::sort(x.begin(), x.end());
      double med = x[x.size() / 2];
      double bytes = (double)N * (K / 2 + nb) / (M * N);  // B bytes per output (amortized over M)
      printf("  %-22s %d,%d %8.1f      %8.1f..%8.1f   %7.2f     %7.1f\n", VN[v], cf[best[v]][0], cf[best[v]][1], med, x.front(), x.back(), K / med, bytes / med);
    }
    free(d.Ac); free(d.Bc); free(d.As); free(d.Bs); free(Ad); free(C);
  }
  printf("sink %g\n", g_sink);
}
