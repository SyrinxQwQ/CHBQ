#define Q10_OPTIMIZED_EXTERIOR
#define Q10_SCALAR_APPLY
#include "exterior3_cover.hpp"
extern "C" {
void gc_product(const CoverValue *a, const CoverValue *b, CoverValue *c, const int32_t *hp) {
    std::array<int32_t, 27> p;
    std::copy(hp, hp + 27, p.begin());
    *c = cover_product(*a, *b, p);
}
void gc_inverse(const CoverValue *a, CoverValue *b, const int32_t *hp) {
    std::array<int32_t, 27> p;
    std::copy(hp, hp + 27, p.begin());
    *b = cover_inverse(*a, p);
}
}
