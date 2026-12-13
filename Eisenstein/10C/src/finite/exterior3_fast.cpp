// Exact GF(4) action on Lambda^3(F_4^27), bit planes, no floating point.
#include <array>
#include <cstdint>
#include <cstring>
using U = uint64_t;
using B = uint32_t;
constexpr int N = 27, D = 2925, W = 46;
struct MatTable {
    B t[5][64][2]{};
    MatTable(const B *mat) {
        B ca[N]{}, cb[N]{};
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) {
                ca[j] |= ((mat[i] >> j) & 1) << i;
                cb[j] |= ((mat[N + i] >> j) & 1) << i;
            }
        for (int k = 0; k < 5; k++)
            for (int mask = 1; mask < 64; mask++) {
                int bit = __builtin_ctz(unsigned(mask)), old = mask ^ (1 << bit), j = 6 * k + bit;
                t[k][mask][0] = t[k][old][0] ^ (j < N ? ca[j] : 0);
                t[k][mask][1] = t[k][old][1] ^ (j < N ? cb[j] : 0);
            }
    }
    inline void apply(B &a, B &b) const {
        B x = 0, y = 0;
        for (int k = 0; k < 5; k++) {
            auto p = t[k][(a >> (6 * k)) & 63], q = t[k][(b >> (6 * k)) & 63];
            x ^= p[0] ^ q[1];
            y ^= p[1] ^ q[0] ^ q[1];
        }
        a = x;
        b = y;
    }
};
static inline void transpose32(B *a) {
    constexpr B masks[5] = {0x0000ffffu, 0x00ff00ffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};
    for (int z = 0, sh = 16; sh; sh >>= 1, z++)
        for (int k = 0; k < 32; k++)
            if (!(k & sh)) {
                B v = ((a[k] >> sh) ^ a[k + sh]) & masks[z];
                a[k] ^= v << sh;
                a[k + sh] ^= v;
            }
}
void action(const MatTable &t, const U *in, U *out) {
    B a[N][N]{}, b[N][N]{};
    int index = 0;
    for (int i = 0; i < N; i++)
        for (int j = i + 1; j < N; j++)
            for (int k = j + 1; k < N; k++, index++) {
                B u = (in[index / 64] >> (index % 64)) & 1,
                  v = (in[W + index / 64] >> (index % 64)) & 1;
                a[i][j] |= u << k;
                a[i][k] |= u << j;
                a[j][i] |= u << k;
                a[j][k] |= u << i;
                a[k][i] |= u << j;
                a[k][j] |= u << i;
                b[i][j] |= v << k;
                b[i][k] |= v << j;
                b[j][i] |= v << k;
                b[j][k] |= v << i;
                b[k][i] |= v << j;
                b[k][j] |= v << i;
            }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            t.apply(a[i][j], b[i][j]);
    for (int i = 0; i < N; i++) {
        B x[32]{}, y[32]{};
        for (int j = 0; j < N; j++) {
            x[j] = a[i][j];
            y[j] = b[i][j];
        }
        transpose32(x);
        transpose32(y);
        for (int j = 0; j < N; j++) {
            a[i][j] = x[j];
            b[i][j] = y[j];
            t.apply(a[i][j], b[i][j]);
        }
    }
    B c[N][N], d[N][N];
    for (int j = 0; j < N; j++) {
        B x[32]{}, y[32]{};
        for (int i = 0; i < N; i++) {
            x[i] = a[i][j];
            y[i] = b[i][j];
        }
        transpose32(x);
        transpose32(y);
        for (int k = 0; k < N; k++) {
            c[j][k] = x[k];
            d[j][k] = y[k];
            t.apply(c[j][k], d[j][k]);
        }
    }
    std::memset(out, 0, 2 * W * sizeof(U));
    index = 0;
    for (int i = 0; i < N; i++)
        for (int j = i + 1; j < N; j++)
            for (int k = j + 1; k < N; k++, index++) {
                out[index / 64] |= U((c[i][j] >> k) & 1) << (index % 64);
                out[W + index / 64] |= U((d[i][j] >> k) & 1) << (index % 64);
            }
}
extern "C" void exterior3_apply27(const B *mat, const U *in, U *out, int count) {
    MatTable t(mat);
    for (int i = 0; i < count; i++)
        action(t, in + size_t(i) * 2 * W, out + size_t(i) * 2 * W);
}
