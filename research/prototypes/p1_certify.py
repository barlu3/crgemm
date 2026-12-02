# THROWAWAY prototype P1: does the prospectus's Tier-3 certifier ever fire?
# MXFP4 x MXFP4 dot products. Exact oracle = Python ints. Fast path = NEON-style
# 4-lane FP32 accumulation of exact per-lane integer partial sums (llama.cpp shape).
import math, sys
import numpy as np

rng = np.random.default_rng(0)
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
INF = float("inf")


def rn(n, e, p, emin, emax):
    """Round n*2^e (n int) to nearest-even, p-bit significand, subnormals, overflow->inf."""
    if n == 0:
        return 0.0
    s = -1.0 if n < 0 else 1.0
    m = abs(n)
    q = max(m.bit_length() - 1 + e - p + 1, emin - p + 1)  # exponent of the last kept bit
    sh = q - e
    if sh > 0:
        hi, rem, half = m >> sh, m & ((1 << sh) - 1), 1 << (sh - 1)
        if rem > half or (rem == half and hi & 1):
            hi += 1
    else:
        hi = m << -sh
    if hi.bit_length() + q - 1 > emax:
        return s * INF
    return s * math.ldexp(hi, q)


rn32 = lambda n, e: rn(n, e, 24, -126, 127)
rnbf = lambda n, e: rn(n, e, 8, -126, 127)


def _bf(x):
    """RNE of a float64 to bfloat16 (exact via integer ratio)."""
    if x == 0:
        return 0.0
    n, d = float(x).as_integer_ratio()  # d is a power of two
    return rnbf(n, -(d.bit_length() - 1))


# self-check rn32 against hardware single rounding (values exact in float64)
for _ in range(20000):
    n = int(rng.integers(-(1 << 52), 1 << 52)); e = int(rng.integers(-200, 60))
    x = math.ldexp(n, e)
    assert rn32(n, e) == float(np.float32(x)) or (math.isinf(rn32(n, e)) and np.isinf(np.float32(x))), (n, e)


def quantize(x):
    """OCP MX: shared exp = floor(log2(absmax)) - 2, elements RNE to E2M1 grid. Returns (M int, E int)."""
    R, K = x.shape
    xb = x.reshape(R, K // 32, 32)
    amax = np.abs(xb).max(-1)
    se = np.where(amax > 0, np.floor(np.log2(np.where(amax > 0, amax, 1))) - 2, -127).astype(int)
    E = np.clip(se + 127, 0, 254)
    v = np.abs(xb) / np.ldexp(1.0, E - 127)[..., None]
    idx = np.searchsorted((E2M1[1:] + E2M1[:-1]) / 2, v)  # nearest grid point (ties: lower; fine for prototype)
    M = (np.sign(xb) * E2M1[idx] * 2).astype(np.int64)  # M = 2*value in [-12, 12]
    return M, E


def gen(kind, R, K):
    nb = K // 32
    g = lambda: rng.standard_normal((R, K))
    def spread(x, s):
        return x * np.repeat(np.ldexp(1.0, rng.integers(0, s + 1, (R, nb))), 32, axis=1)
    if kind.startswith("gauss_s"):
        s = int(kind[7:]); return spread(g(), s), spread(g(), s)
    if kind == "t3_acts":  # heavy-tailed activations, gaussian weights
        return rng.standard_t(3, (R, K)), g()
    if kind == "outlier_ch":  # 0.5% of channels carry 64x activations (LLM-style outlier features)
        a = g(); ch = rng.choice(K, max(1, K // 200), replace=False); a[:, ch] *= 64
        return a, g()
    raise ValueError(kind)


def run(kind, K, R=2000):
    nb = K // 32
    a, b = gen(kind, R, K)
    Ma, Ea = quantize(a); Mb, Eb = quantize(b)
    P = Ma * Mb                                     # (R, nb, 32) exact
    t = Ea + Eb                                     # (R, nb); block value = S * 2^(t-256)
    S = P.sum(-1)
    # NEON SDOT lane j of a 32-elem block holds elems 4j..4j+3 and 16+4j..16+4j+3
    lane_idx = np.array([[4 * j + i for i in range(4)] + [16 + 4 * j + i for i in range(4)] for j in range(4)])
    SL = P[..., lane_idx].sum(-1)                   # (R, nb, 4)

    # exact results
    ex32 = np.empty(R); exbf = np.empty(R)
    for r in range(R):
        n = 0
        for bb in range(nb):
            n += int(S[r, bb]) << int(t[r, bb])
        ex32[r] = rn32(n, -256); exbf[r] = rnbf(n, -256)

    sc = np.ldexp(1.0, t - 256)
    # fast path A: sequential FP32 (one accumulator)
    acc = np.zeros(R, np.float32)
    for bb in range(nb):
        acc = acc + (S[:, bb] * sc[:, bb]).astype(np.float32)
    seq = acc.astype(np.float64)
    # fast path B: 4 FP32 lanes, vaddvq-style pairwise reduce
    L = np.zeros((R, 4), np.float32)
    for bb in range(nb):
        L = L + (SL[:, bb, :] * sc[:, bb, None]).astype(np.float32)
    lanes = ((L[:, 0] + L[:, 1]) + (L[:, 2] + L[:, 3])).astype(np.float64)

    # certifier on the lane result: |y - yhat| <= gamma_{nb+1} * sum|terms| (tightest standard bound)
    u = 2.0 ** -24; k = nb + 1
    eps = k * u / (1 - k * u) * (np.abs(SL) * sc[..., None]).sum((1, 2))
    y32 = lanes.astype(np.float32)
    lo = np.nextafter(y32, np.float32(-np.inf)).astype(np.float64)
    hi = np.nextafter(y32, np.float32(np.inf)).astype(np.float64)
    cert32 = eps < np.minimum(lanes - lo, hi - lanes) / 2
    # BF16 output: certified if both ends of [yhat-eps, yhat+eps] round to the same bf16 value
    certbf = np.array([_bf(lanes[r] - eps[r]) == _bf(lanes[r] + eps[r]) for r in range(R)])
    wrong_cert32 = int((cert32 & (lanes != ex32)).sum())
    wrong_certbf = int((certbf & (np.array([_bf(v) for v in lanes]) != exbf)).sum())

    spread = t.max(1) - t.min(1)
    budget32 = 24 - math.log2(nb * 4608)   # FP32 accumulation provably exact if spread <= this
    budget64 = 63 - math.log2(nb * 4608)   # int64 shift-accumulate exact if spread <= this
    pct = lambda m: 100.0 * np.mean(m)
    return dict(kind=kind, K=K, sp50=int(np.median(spread)), sp99=int(np.percentile(spread, 99)),
                cr_seq=pct(seq == ex32), cr_lanes=pct(lanes == ex32), seq_ne_lanes=pct(seq != lanes),
                cert32=pct(cert32), certbf=pct(certbf), exact32=pct(spread <= budget32),
                fits64=pct(spread <= budget64), bad=wrong_cert32 + wrong_certbf)


if __name__ == "__main__":
    kinds = ["gauss_s0", "gauss_s4", "gauss_s8", "gauss_s16", "t3_acts", "outlier_ch"]
    Ks = [int(k) for k in sys.argv[1:]] or [1024, 4096, 11008]
    print(f"{'data':11} {'K':>5} {'spr50':>5} {'spr99':>5} {'CR seq%':>8} {'CR lane%':>8} {'seq!=lane%':>10} "
          f"{'cert32%':>7} {'certBF%':>7} {'exact32%':>8} {'fits64%':>7} {'unsound':>7}")
    for K in Ks:
        for kd in kinds:
            r = run(kd, K)
            print(f"{r['kind']:11} {r['K']:>5} {r['sp50']:>5} {r['sp99']:>5} {r['cr_seq']:>8.1f} {r['cr_lanes']:>8.1f} "
                  f"{r['seq_ne_lanes']:>10.1f} {r['cert32']:>7.1f} {r['certbf']:>7.1f} {r['exact32']:>8.1f} "
                  f"{r['fits64']:>7.1f} {r['bad']:>7}", flush=True)
