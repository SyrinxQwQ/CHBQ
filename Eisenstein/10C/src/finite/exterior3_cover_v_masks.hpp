#pragma once
// Demand-driven finite-cover arithmetic in (U1,U2,V), where
// V=Lambda^3(g^T) DZ is the original bottom row, written as a column.
// X(ab)=Xa+Xb+V(a)^T U(b) needs no exterior action.
#include "exterior3_cover.hpp"
struct VCoverValue {
    CoverMatrix matrix;
    uint64_t raw_X = 0;
    std::array<uint64_t, 276> features{};
    uint8_t mask = 0;
};
inline bool vcover_zero(const uint64_t *x, int count) {
    uint64_t z = 0;
    for (int i = 0; i < count; i++)
        z |= x[i];
    return !z;
}
inline unsigned vcover_pair(const VCoverValue &a, const VCoverValue &b) {
    assert((a.mask & 2) && (b.mask & 1));
    auto *x = a.features.data() + 184;
    auto *y = b.features.data();
    return cover_pair2(x, y) | (cover_pair2(x, y + 92) << 1);
}
inline VCoverValue vcover_product(const VCoverValue &a, const VCoverValue &b,
                                  const std::array<int32_t, 27> &p, unsigned need) {
    assert(need < 4 && (a.mask & (2 | (need & 1))) == (2 | (need & 1)) &&
           (b.mask & (1 | (need & 2))) == (1 | (need & 2)));
    VCoverValue c;
    c.matrix = cover_multiply27(a.matrix, b.matrix);
    c.raw_X = a.raw_X ^ b.raw_X ^ vcover_pair(a, b);
    c.mask = need;
    if (cover_scalar27(c.matrix)) {
        c.mask = 3;
        return c;
    }
    auto *af = a.features.data();
    auto *bf = b.features.data();
    auto *cf = c.features.data();
    if (need & 1) {
        if (cover_scalar27(a.matrix))
            std::copy(bf, bf + 184, cf);
        else if (cover_scalar27(b.matrix) || vcover_zero(bf, 184))
            std::copy(af, af + 184, cf);
        else {
            MatTable t((const uint32_t *)&a.matrix);
            action(t, bf, cf);
            action(t, bf + 92, cf + 92);
            for (int j = 0; j < 184; j++)
                cf[j] ^= af[j];
        }
    }
    if (need & 2) {
        if (cover_scalar27(b.matrix))
            std::copy(af + 184, af + 276, cf + 184);
        else if (cover_scalar27(a.matrix) || vcover_zero(af + 184, 92))
            std::copy(bf + 184, bf + 276, cf + 184);
        else {
            CoverMatrix bt = cover_transpose27(b.matrix);
            MatTable t((const uint32_t *)&bt);
            action(t, af + 184, cf + 184);
            for (int j = 184; j < 276; j++)
                cf[j] ^= bf[j];
        }
    }
    return c;
}
inline VCoverValue vcover_inverse(const VCoverValue &a, const std::array<int32_t, 27> &p,
                                  unsigned need) {
    assert(a.mask == 3 && need < 4);
    VCoverValue b;
    b.matrix = cover_inverse27(a.matrix, p);
    b.raw_X = a.raw_X;
    b.mask = need;
    if (cover_scalar27(a.matrix)) {
        b.mask = 3;
        return b;
    }
    uint64_t vinv[92]{};
    CoverMatrix mt = cover_transpose27(b.matrix);
    MatTable tv((const uint32_t *)&mt);
    action(tv, a.features.data() + 184, vinv);
    b.raw_X ^=
        cover_pair2(vinv, a.features.data()) | (cover_pair2(vinv, a.features.data() + 92) << 1);
    if (need & 2)
        std::copy(vinv, vinv + 92, b.features.data() + 184);
    if (need & 1) {
        MatTable t((const uint32_t *)&b.matrix);
        action(t, a.features.data(), b.features.data());
        action(t, a.features.data() + 92, b.features.data() + 92);
    }
    return b;
}
