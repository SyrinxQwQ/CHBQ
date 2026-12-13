#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#ifdef Q10_OPTIMIZED_EXTERIOR
#include "exterior3_fast_optimized_v2.cpp"
#else
#include "exterior3_fast.cpp"
#endif
struct CoverMatrix {
    std::array<uint32_t, 27> a{}, b{};
};
struct CoverValue {
    CoverMatrix matrix;
    uint64_t raw_X = 0;
    std::array<uint64_t, 276> features{};
};
static_assert(sizeof(CoverMatrix) == 216);
static_assert(sizeof(CoverValue) == 2432);
inline CoverMatrix cover_identity() {
    CoverMatrix a;
    for (int i = 0; i < 27; i++)
        a.a[i] = 1u << i;
    return a;
}
inline CoverMatrix cover_multiply27(const CoverMatrix &a, const CoverMatrix &b) {
    CoverMatrix c;
    for (int i = 0; i < 27; i++) {
        unsigned x = a.a[i];
        while (x) {
            int j = __builtin_ctz(x);
            c.a[i] ^= b.a[j];
            c.b[i] ^= b.b[j];
            x &= x - 1;
        }
        x = a.b[i];
        while (x) {
            int j = __builtin_ctz(x);
            c.a[i] ^= b.b[j];
            c.b[i] ^= b.a[j] ^ b.b[j];
            x &= x - 1;
        }
    }
    return c;
}
inline CoverMatrix cover_transpose27(const CoverMatrix &a) {
    CoverMatrix b;
    for (int i = 0; i < 27; i++)
        for (int j = 0; j < 27; j++) {
            b.a[j] |= ((a.a[i] >> j) & 1) << i;
            b.b[j] |= ((a.b[i] >> j) & 1) << i;
        }
    return b;
}
inline CoverMatrix cover_inverse27(const CoverMatrix &a, const std::array<int32_t, 27> &p) {
    CoverMatrix z;
    for (int i = 0; i < 27; i++)
        for (int j = 0; j < 27; j++) {
            unsigned u = (a.a[p[j]] >> p[i]) & 1, v = (a.b[p[j]] >> p[i]) & 1;
            z.a[i] |= (u ^ v) << j;
            z.b[i] |= v << j;
        }
    return z;
}
inline CoverMatrix cover_dual27(const CoverMatrix &a, const std::array<int32_t, 27> &p) {
    CoverMatrix z;
    for (int i = 0; i < 27; i++)
        for (int j = 0; j < 27; j++) {
            unsigned u = (a.a[p[i]] >> p[j]) & 1, v = (a.b[p[i]] >> p[j]) & 1;
            z.a[i] |= (u ^ v) << j;
            z.b[i] |= v << j;
        }
    return z;
}
inline bool cover_equal27(const CoverMatrix &a, const CoverMatrix &b) {
    return a.a == b.a && a.b == b.b;
}
inline unsigned cover_scalar27(const CoverMatrix &a) {
    unsigned s = (a.a[0] & 1) | ((a.b[0] & 1) << 1);
    if (!s)
        return 0;
    for (int i = 0; i < 27; i++)
        if (a.a[i] != ((s & 1) ? 1u << i : 0) || a.b[i] != ((s & 2) ? 1u << i : 0))
            return 0;
    return s;
}
inline unsigned cover_pair4(const uint64_t *a, const uint64_t *b) {
    uint64_t r = 0, s = 0;
    for (int j = 0; j < 46; j++) {
        r ^= (a[j] & b[j]) ^ (a[46 + j] & b[46 + j]);
        s ^= (a[j] & b[46 + j]) ^ (a[46 + j] & b[j]) ^ (a[46 + j] & b[46 + j]);
    }
    return __builtin_parityll(r) | (unsigned(__builtin_parityll(s)) << 1);
}
inline unsigned cover_pair2(const uint64_t *a, const uint64_t *b) {
    unsigned x = cover_pair4(a, b);
    assert(x < 2);
    return x;
}
inline unsigned cover_self_pair(const CoverValue &a) {
    auto *f = a.features.data();
    return cover_pair2(f + 184, f) | (cover_pair2(f + 184, f + 92) << 1);
}
inline unsigned cover_A_code(unsigned x) {
    assert(x < 4);
    return (x >> 1) | ((x & 1) << 1);
}
inline CoverValue cover_inverse(const CoverValue &a, const std::array<int32_t, 27> &p) {
    CoverValue b;
    b.matrix = cover_inverse27(a.matrix, p);
    b.raw_X = a.raw_X ^ cover_self_pair(a);
    if (cover_scalar27(a.matrix)) {
        assert(!cover_self_pair(a));
        return b;
    }
    if (cover_equal27(a.matrix, b.matrix)) {
        b.features = a.features;
        return b;
    }
    MatTable ti((const uint32_t *)&b.matrix);
    action(ti, a.features.data(), b.features.data());
    action(ti, a.features.data() + 92, b.features.data() + 92);
    CoverMatrix dual = cover_transpose27(a.matrix);
    MatTable td((const uint32_t *)&dual);
    action(td, a.features.data() + 184, b.features.data() + 184);
    return b;
}
inline CoverValue cover_product(const CoverValue &a, const CoverValue &b,
                                const std::array<int32_t, 27> &p) {
    CoverValue c;
    c.matrix = cover_multiply27(a.matrix, b.matrix);
    c.raw_X = a.raw_X ^ b.raw_X;
    if (cover_scalar27(c.matrix)) {
        c.raw_X ^= cover_self_pair(a);
        return c;
    }
    if (cover_scalar27(a.matrix)) {
        c.features = b.features;
        return c;
    }
    if (cover_scalar27(b.matrix)) {
        c.features = a.features;
        return c;
    }
    auto *af = a.features.data();
    auto *bf = b.features.data();
    auto *cf = c.features.data();
    MatTable t((const uint32_t *)&a.matrix);
    action(t, bf, cf);
    action(t, bf + 92, cf + 92);
    c.raw_X ^= cover_pair2(af + 184, cf) | (cover_pair2(af + 184, cf + 92) << 1);
    for (int j = 0; j < 184; j++)
        cf[j] ^= af[j];
    CoverMatrix dual = cover_dual27(a.matrix, p);
    MatTable td((const uint32_t *)&dual);
    action(td, bf + 184, cf + 184);
    for (int j = 184; j < 276; j++)
        cf[j] ^= af[j];
    return c;
}
