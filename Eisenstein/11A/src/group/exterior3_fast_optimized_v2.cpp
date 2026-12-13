// Exact GF(4) Lambda^3 action. Interface-compatible optimized implementation.
// Uses alternating-tensor symmetry in the first and last contractions.
// AVX512 is optional; the scalar path has the same mathematical operations.
#include <array>
#include <cstdint>
#include <cstring>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
using U = uint64_t;
using B = uint32_t;
constexpr int N = 27, D = 2925, W = 46;
struct MatTable {
    alignas(64) U t[5][64]{};
    MatTable(const B *mat) {
        U col[N]{};
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                col[j] |= U((mat[i] >> j) & 1) << i | U((mat[N + i] >> j) & 1) << (32 + i);
        for (int k = 0; k < 5; k++)
            for (unsigned mask = 1; mask < 64; mask++) {
                int bit = __builtin_ctz(mask), j = 6 * k + bit;
                t[k][mask] = t[k][mask & (mask - 1)] ^ (j < N ? col[j] : 0);
            }
    }
    inline void apply(B &a, B &b) const {
        U p = t[0][a & 63] ^ t[1][(a >> 6) & 63] ^ t[2][(a >> 12) & 63] ^ t[3][(a >> 18) & 63] ^
              t[4][(a >> 24) & 63];
        U q = t[0][b & 63] ^ t[1][(b >> 6) & 63] ^ t[2][(b >> 12) & 63] ^ t[3][(b >> 18) & 63] ^
              t[4][(b >> 24) & 63];
        U r = p ^ (q << 32) ^ (q >> 32) ^ (q & 0xffffffff00000000ULL);
        a = B(r);
        b = B(r >> 32);
    }
#if defined(__AVX512F__)
    inline void apply8(B *a, B *b) const {
        __m256i va = _mm256_loadu_si256((const __m256i *)a),
                vb = _mm256_loadu_si256((const __m256i *)b);
        const __m256i mask = _mm256_set1_epi32(63);
        __m512i p = _mm512_i32gather_epi64(_mm256_and_si256(va, mask), t[0], 8);
        __m512i q = _mm512_i32gather_epi64(_mm256_and_si256(vb, mask), t[0], 8);
#define ADD_CHUNK(K, S)                                                                            \
    p = _mm512_xor_si512(                                                                          \
        p, _mm512_i32gather_epi64(_mm256_and_si256(_mm256_srli_epi32(va, S), mask), t[K], 8));     \
    q = _mm512_xor_si512(                                                                          \
        q, _mm512_i32gather_epi64(_mm256_and_si256(_mm256_srli_epi32(vb, S), mask), t[K], 8));
        ADD_CHUNK(1, 6)
        ADD_CHUNK(2, 12) ADD_CHUNK(3, 18) ADD_CHUNK(4, 24)
#undef ADD_CHUNK
            __m512i r = _mm512_xor_si512(
                p, _mm512_xor_si512(
                       _mm512_or_si512(_mm512_slli_epi64(q, 32), _mm512_srli_epi64(q, 32)),
                       _mm512_and_si512(q, _mm512_set1_epi64(0xffffffff00000000ULL))));
        _mm256_storeu_si256((__m256i *)a, _mm512_cvtepi64_epi32(r));
        _mm256_storeu_si256((__m256i *)b, _mm512_cvtepi64_epi32(_mm512_srli_epi64(r, 32)));
    }
#endif
    inline void apply_range(B *a, B *b, int begin, int end) const {
        int j = begin;
#if defined(__AVX512F__) && !defined(Q10_SCALAR_APPLY)
        for (; j + 8 <= end; j += 8)
            apply8(a + j, b + j);
#endif
        for (; j < end; j++)
            apply(a[j], b[j]);
    }
};

template <int S, B MASK> static inline void transpose_step(B *a) {
    for (int base = 0; base < 32; base += 2 * S)
        for (int j = 0; j < S; j++) {
            B v = ((a[base + j] >> S) ^ a[base + j + S]) & MASK;
            a[base + j] ^= v << S;
            a[base + j + S] ^= v;
        }
}
static inline void transpose32(B *a) {
#if defined(__AVX512F__)
    __m512i lo = _mm512_loadu_si512(a), hi = _mm512_loadu_si512(a + 16);
    const __m512i m16 = _mm512_set1_epi32(0xffff);
    __m512i v = _mm512_and_si512(_mm512_xor_si512(_mm512_srli_epi32(lo, 16), hi), m16);
    lo = _mm512_xor_si512(lo, _mm512_slli_epi32(v, 16));
    hi = _mm512_xor_si512(hi, v);
    const __m512i idx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#define STAGE(S, MASK, LOW)                                                                        \
    {                                                                                              \
        const __m512i ix = _mm512_xor_si512(idx, _mm512_set1_epi32(S));                            \
        const __m512i mask = _mm512_set1_epi32(MASK);                                              \
        auto step = [&](__m512i x) {                                                               \
            __m512i y = _mm512_permutexvar_epi32(ix, x);                                           \
            __m512i low = _mm512_xor_si512(                                                        \
                x, _mm512_slli_epi32(                                                              \
                       _mm512_and_si512(_mm512_xor_si512(_mm512_srli_epi32(x, S), y), mask), S));  \
            __m512i high = _mm512_xor_si512(                                                       \
                x, _mm512_and_si512(_mm512_xor_si512(_mm512_srli_epi32(y, S), x), mask));          \
            return _mm512_mask_blend_epi32(LOW, high, low);                                        \
        };                                                                                         \
        lo = step(lo);                                                                             \
        hi = step(hi);                                                                             \
    }
    STAGE(8, 0x00ff00ff, 0x00ff)
    STAGE(4, 0x0f0f0f0f, 0x0f0f)
    STAGE(2, 0x33333333, 0x3333)
    STAGE(1, 0x55555555, 0x5555)
#undef STAGE
    _mm512_storeu_si512(a, lo);
    _mm512_storeu_si512(a + 16, hi);
#else
    transpose_step<16, 0x0000ffffu>(a);
    transpose_step<8, 0x00ff00ffu>(a);
    transpose_step<4, 0x0f0f0f0fu>(a);
    transpose_step<2, 0x33333333u>(a);
    transpose_step<1, 0x55555555u>(a);
#endif
}

static inline void store_run(U *out, int index, B bits, int length) {
    if (!length)
        return;
    bits &= (B(1) << length) - 1;
    int sh = index & 63;
    out[index >> 6] |= U(bits) << sh;
    if (sh + length > 64)
        out[(index >> 6) + 1] |= U(bits) >> (64 - sh);
}
static inline B load_run(const U *in, int index, int length) {
    if (!length)
        return 0;
    int sh = index & 63;
    U x = in[index >> 6] >> sh;
    if (sh + length > 64)
        x |= in[(index >> 6) + 1] << (64 - sh);
    return B(x) & ((B(1) << length) - 1);
}

void action(const MatTable &t, const U *in, U *out) {
    alignas(64) B a[N][32]{}, b[N][32]{};
    int index = 0;
    // Read each lexicographic i<j<k run as one contiguous packed-bit segment.
    for (int i = 0; i < N; i++)
        for (int j = i + 1; j < N; j++) {
            int length = N - 1 - j;
            a[i][j] = load_run(in, index, length) << (j + 1);
            b[i][j] = load_run(in + W, index, length) << (j + 1);
            index += length;
        }
    // Add the (i,k,j) copy, still retaining only rows whose first index is smaller.
    for (int i = 0; i < N; i++) {
        alignas(64) B x[32], y[32];
        std::memcpy(x, a[i], sizeof x);
        std::memcpy(y, b[i], sizeof y);
        transpose32(x);
        transpose32(y);
        for (int j = i + 1; j < N; j++) {
            a[i][j] |= x[j];
            b[i][j] |= y[j];
        }
    }
    // Add the (j,k,i) copy. Selecting k>j discards all other transposed bits.
    for (int j = 0; j < N; j++) {
        alignas(64) B x[32]{}, y[32]{};
        for (int i = 0; i < j; i++) {
            x[i] = a[i][j];
            y[i] = b[i][j];
        }
        transpose32(x);
        transpose32(y);
        for (int k = j + 1; k < N; k++) {
            a[j][k] |= x[k];
            b[j][k] |= y[k];
        }
    }
    for (int i = 0; i < N; i++)
        t.apply_range(a[i], b[i], i + 1, N);
    for (int i = 0; i < N; i++)
        for (int j = i + 1; j < N; j++) {
            a[j][i] = a[i][j];
            b[j][i] = b[i][j];
        }
    // Transform the second tensor axis. The two transformed axes are now alternating.
    for (int i = 0; i < N; i++) {
        transpose32(a[i]);
        transpose32(b[i]);
        t.apply_range(a[i], b[i], 0, N);
    }
    std::memset(out, 0, 2 * W * sizeof(U));
    index = 0;
    for (int j = 0; j < N; j++) {
        alignas(64) B x[32]{}, y[32]{};
        for (int i = 0; i < N; i++) {
            x[i] = a[i][j];
            y[i] = b[i][j];
        }
        transpose32(x);
        transpose32(y);
        // Symmetry makes k<=j redundant; the final output needs only k>j.
        t.apply_range(x, y, j + 1, N);
        for (int k = j + 1; k < N; k++) {
            int length = N - 1 - k;
            store_run(out, index, x[k] >> (k + 1), length);
            store_run(out + W, index, y[k] >> (k + 1), length);
            index += length;
        }
    }
}
extern "C" void exterior3_apply27(const B *mat, const U *in, U *out, int count) {
    MatTable t(mat);
    for (int i = 0; i < count; i++)
        action(t, in + size_t(i) * 2 * W, out + size_t(i) * 2 * W);
}
