// Exact dense GF(2) arithmetic with 8-column Four Russians multiplication.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
extern "C" void binary_multiply(const uint64_t *a, const uint64_t *b, uint64_t *c, int n) {
    int w = (n + 63) / 64, blocks = (n + 7) / 8;
    std::vector<uint64_t> table(size_t(blocks) * 256 * w);
    for (int k = 0; k < blocks; ++k) {
        auto *tab = table.data() + size_t(k) * 256 * w;
        for (int mask = 1; mask < 256; ++mask) {
            int bit = __builtin_ctz(unsigned(mask)), old = mask ^ (1 << bit), row = 8 * k + bit;
            auto *dst = tab + size_t(mask) * w;
            auto *src = tab + size_t(old) * w;
            if (row < n) {
                auto *br = b + size_t(row) * w;
                for (int j = 0; j < w; ++j)
                    dst[j] = src[j] ^ br[j];
            } else
                std::copy(src, src + w, dst);
        }
    }
    std::fill(c, c + size_t(n) * w, 0);
    for (int i = 0; i < n; ++i) {
        auto *dst = c + size_t(i) * w;
        auto *ar = a + size_t(i) * w;
        for (int k = 0; k < blocks; ++k) {
            unsigned mask = unsigned((ar[k / 8] >> (8 * (k % 8))) & 255);
            auto *src = table.data() + (size_t(k) * 256 + mask) * w;
            for (int j = 0; j < w; ++j)
                dst[j] ^= src[j];
        }
    }
}
extern "C" int binary_inverse(const uint64_t *input, uint64_t *output, int n) {
    int w = (n + 63) / 64;
    std::vector<uint64_t> a(input, input + size_t(n) * w);
    std::fill(output, output + size_t(n) * w, 0);
    for (int i = 0; i < n; ++i)
        output[size_t(i) * w + i / 64] |= uint64_t(1) << (i % 64);
    for (int p = 0; p < n; ++p) {
        int k = p;
        while (k < n && !((a[size_t(k) * w + p / 64] >> (p % 64)) & 1))
            ++k;
        if (k == n)
            return 0;
        if (k != p)
            for (int j = 0; j < w; ++j) {
                std::swap(a[size_t(k) * w + j], a[size_t(p) * w + j]);
                std::swap(output[size_t(k) * w + j], output[size_t(p) * w + j]);
            }
        for (int i = 0; i < n; ++i)
            if (i != p && ((a[size_t(i) * w + p / 64] >> (p % 64)) & 1)) {
                for (int j = p / 64; j < w; ++j)
                    a[size_t(i) * w + j] ^= a[size_t(p) * w + j];
                for (int j = 0; j < w; ++j)
                    output[size_t(i) * w + j] ^= output[size_t(p) * w + j];
            }
    }
    return 1;
}
extern "C" int binary_rank(const uint64_t *input, int n) {
    int w = (n + 63) / 64, r = 0;
    std::vector<uint64_t> a(input, input + size_t(n) * w);
    for (int p = 0; p < n && r < n; ++p) {
        int k = r;
        while (k < n && !((a[size_t(k) * w + p / 64] >> (p % 64)) & 1))
            ++k;
        if (k == n)
            continue;
        if (k != r)
            for (int j = 0; j < w; ++j)
                std::swap(a[size_t(k) * w + j], a[size_t(r) * w + j]);
        for (int i = r + 1; i < n; ++i)
            if ((a[size_t(i) * w + p / 64] >> (p % 64)) & 1)
                for (int j = p / 64; j < w; ++j)
                    a[size_t(i) * w + j] ^= a[size_t(r) * w + j];
        ++r;
    }
    return r;
}
