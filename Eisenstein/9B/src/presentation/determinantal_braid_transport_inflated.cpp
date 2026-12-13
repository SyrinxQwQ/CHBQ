// Certified open-path braid transport for the thirty-point polar system.
// Every elementary arithmetic enclosure uses nextafterl, without fast-math.
// A parameter-uniform Krawczyk contraction encloses each x-root in a tube
// about its affine chord.  Explicit u-error bounds then certify that all
// thirty projected strands are homotopic to their disjoint polygonal chords.
#include <cfloat>
#include <limits>
static_assert(LDBL_MANT_DIG >= 64, "Requires extended IEEE precision");
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
using Q = long double;
// Outward inflation uses two machine epsilons. Multiplication by the
// power of two is exact in the normal range; the final rounding error
// is at most half an ulp, while the displacement is at least two ulps.
// Zero, subnormal-scaled, and nonfinite cases use the exact nextafter.
Q outward(Q x, bool positive) {
    if (x == 0)
        return positive ? 0x1p-16445L : -0x1p-16445L;
    Q ax = fabsl(x);
    if (ax >= 0x1p-16320L && std::isfinite(x)) {
        Q delta = ax * 0x1p-62L;
        return positive ? x + delta : x - delta;
    }
    return nextafterl(x, positive ? HUGE_VALL : -HUGE_VALL);
}
Q down(Q x) { return outward(x, false); }
Q up(Q x) { return outward(x, true); }
Q qabs(Q x) { return fabsl(x); }
Q qmax(Q a, Q b) { return a > b ? a : b; }
struct C {
    Q r = 0, i = 0;
    C() {}
    C(Q x) : r(x) {}
    C(Q x, Q y) : r(x), i(y) {}
};
C operator+(C a, C b) { return {a.r + b.r, a.i + b.i}; }
C operator-(C a, C b) { return {a.r - b.r, a.i - b.i}; }
C operator-(C a) { return {-a.r, -a.i}; }
C operator*(C a, C b) { return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }
C operator*(C a, Q b) { return {a.r * b, a.i * b}; }
C operator*(Q a, C b) { return b * a; }
C operator/(C a, Q b) { return {a.r / b, a.i / b}; }
C operator/(C a, C b) {
    Q d = b.r * b.r + b.i * b.i;
    return {(a.r * b.r + a.i * b.i) / d, (a.i * b.r - a.r * b.i) / d};
}
Q ab(C a) { return hypotl(a.r, a.i); }
bool good(C a) {
    return !std::isnan(a.r) && !std::isnan(a.i) && !std::isinf(a.r) && !std::isinf(a.i);
}
struct I {
    Q l = 0, h = 0;
    I() {}
    I(Q a) : l(a), h(a) {}
    I(Q a, Q b) : l(a), h(b) { assert(a <= b); }
};
I operator+(I a, I b) { return {down(a.l + b.l), up(a.h + b.h)}; }
I operator-(I a, I b) { return {down(a.l - b.h), up(a.h - b.l)}; }
I operator-(I a) { return {-a.h, -a.l}; }
I operator*(I a, I b) {
    Q p[4] = {a.l * b.l, a.l * b.h, a.h * b.l, a.h * b.h};
    return {down(*std::min_element(p, p + 4)), up(*std::max_element(p, p + 4))};
}
I operator/(I a, I b) {
    assert(b.l > 0 || b.h < 0);
    return a * I(down(1 / b.h), up(1 / b.l));
}
Q hiabs(I a) { return qmax(qabs(a.l), qabs(a.h)); }
Q loabs(I a) { return a.l > 0 ? a.l : (a.h < 0 ? -a.h : 0); }
struct Z {
    I r, i;
    Z() {}
    Z(Q a) : r(a), i(0) {}
    Z(C a) : r(a.r), i(a.i) {}
    Z(I a, I b) : r(a), i(b) {}
};
Z operator+(Z a, Z b) { return {a.r + b.r, a.i + b.i}; }
Z operator-(Z a, Z b) { return {a.r - b.r, a.i - b.i}; }
Z operator-(Z a) { return {-a.r, -a.i}; }
Z operator*(Z a, Z b) { return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }
Z operator*(Z a, I b) { return {a.r * b, a.i * b}; }
Z operator/(Z a, I b) { return {a.r / b, a.i / b}; }
Q ahi(Z a) {
    Q x = hiabs(a.r), y = hiabs(a.i);
    return up(sqrtl(up(up(x * x) + up(y * y))));
}
Q alo(Z a) {
    Q x = loabs(a.r), y = loabs(a.i);
    return qmax(0, down(sqrtl(qmax(0, down(down(x * x) + down(y * y))))));
}
using X = std::array<C, 5>;
using ZX = std::array<Z, 5>;
using M = std::array<std::array<C, 5>, 5>;
using ZM = std::array<std::array<Z, 5>, 5>;
constexpr int nt = 10;
const int idx[nt][3] = {{0, 1, 2}, {0, 1, 3}, {0, 1, 4}, {0, 2, 3}, {0, 2, 4},
                        {0, 3, 4}, {1, 2, 3}, {1, 2, 4}, {1, 3, 4}, {2, 3, 4}};
const int cc[nt] = {20, 16, -25, -14, 1, 2, -22, 4, 7, 11};
const int aa[4] = {1, 3, 7, 11}, bb[4] = {2, 5, 13, 23};
template <class T> std::array<T, 5> grad(const std::array<T, 5> &x) {
    std::array<T, 5> y{};
    for (int t = 0; t < nt; t++)
        for (int j = 0; j < 3; j++)
            y[idx[t][j]] =
                y[idx[t][j]] + T(cc[t]) * x[idx[t][(j + 1) % 3]] * x[idx[t][(j + 2) % 3]];
    return y;
}
template <class T> T cubic(const std::array<T, 5> &x) {
    T y(0);
    for (int t = 0; t < nt; t++)
        y = y + T(cc[t]) * x[idx[t][0]] * x[idx[t][1]] * x[idx[t][2]];
    return y;
}
template <class T> std::array<std::array<T, 5>, 5> jac(const std::array<T, 5> &x) {
    std::array<std::array<T, 5>, 5> h{}, j{};
    for (int t = 0; t < nt; t++)
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                if (a != b)
                    h[idx[t][a]][idx[t][b]] =
                        h[idx[t][a]][idx[t][b]] + T(cc[t]) * x[idx[t][3 - a - b]];
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 5; b++)
            j[a][b] = h[a][b] - h[4][b];
    auto g = grad(x);
    for (int b = 0; b < 5; b++)
        j[4][b] = g[b];
    return j;
}
X fun(const X &x, C v) {
    auto g = grad(x);
    X y{};
    for (int i = 0; i < 4; i++)
        y[i] = g[i] - g[4] - C(3 * aa[i]) - v * Q(3 * bb[i]);
    y[4] = cubic(x) - C(1);
    return y;
}
C uvalue(const X &x) { return grad(x)[4] / Q(3) - C(2); }
Z uvalue(const ZX &x) { return grad(x)[4] / I(3) - Z(2); }
bool inverse(M a, M &out) {
    out = {};
    for (int i = 0; i < 5; i++)
        out[i][i] = C(1);
    for (int k = 0; k < 5; k++) {
        int p = k;
        for (int i = k + 1; i < 5; i++)
            if (ab(a[i][k]) > ab(a[p][k]))
                p = i;
        if (ab(a[p][k]) < 1e-60L)
            return false;
        std::swap(a[k], a[p]);
        std::swap(out[k], out[p]);
        C d = a[k][k];
        for (int j = 0; j < 5; j++) {
            a[k][j] = a[k][j] / d;
            out[k][j] = out[k][j] / d;
        }
        for (int i = 0; i < 5; i++)
            if (i != k) {
                C b = a[i][k];
                for (int j = 0; j < 5; j++) {
                    a[i][j] = a[i][j] - b * a[k][j];
                    out[i][j] = out[i][j] - b * out[k][j];
                }
            }
    }
    return true;
}
X mul(const M &a, const X &x) {
    X y{};
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++)
            y[i] = y[i] + a[i][j] * x[j];
    return y;
}
bool newton(X &x, C v) {
    for (int k = 0; k < 18; k++) {
        M a;
        if (!inverse(jac(x), a))
            return false;
        X d = mul(a, fun(x, v));
        Q err = 0, size = 1;
        for (int j = 0; j < 5; j++) {
            x[j] = x[j] - d[j];
            err = qmax(err, ab(d[j]));
            size = qmax(size, ab(x[j]));
            if (!good(x[j]))
                return false;
        }
        if (err < 1e-17L * size)
            return true;
    }
    return true; // The subsequent interval point certificate decides acceptance.
}
Q contraction(const M &A, const ZX &box) {
    auto J = jac(box);
    Q norm = 0;
    for (int i = 0; i < 5; i++) {
        Q row = 0;
        for (int j = 0; j < 5; j++) {
            Z z(i == j ? 1 : 0);
            for (int k = 0; k < 5; k++)
                z = z - Z(A[i][k]) * J[k][j];
            row = up(row + ahi(z));
        }
        norm = qmax(norm, row);
    }
    return norm;
}
using Bounds = std::array<std::array<Q, 5>, 5>;
Bounds contraction_path(const M &A, const ZX &cm, const ZX &dx, const std::array<Q, 5> &radius) {
    // Form I-A*J as a polynomial BEFORE taking interval absolute values.
    // This retains both inverse-matrix cancellation and the common path
    // parameter.  Only the independent transverse polydisc is boxed.
    int third[5][5][5] = {};
    for (int t = 0; t < nt; t++)
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                if (a != b)
                    third[idx[t][a]][idx[t][b]][idx[t][3 - a - b]] = cc[t];
    Bounds result{};
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            std::array<Z, 5> L{}, der{}, der1{};
            Z E0(i == j ? 1 : 0), E1, E2;
            Q second = 0;
            for (int l = 0; l < 5; l++) {
                for (int k = 0; k < 4; k++)
                    L[l] = L[l] - Z(A[i][k]) * Z(third[k][j][l] - third[4][j][l]);
                der[l] = L[l];
                E0 = E0 + L[l] * cm[l];
            }
            for (int t = 0; t < nt; t++)
                for (int a = 0; a < 3; a++)
                    if (idx[t][a] == j) {
                        int l = idx[t][(a + 1) % 3], m = idx[t][(a + 2) % 3];
                        Z coefficient = -Z(A[i][4]) * Z(cc[t]);
                        E0 = E0 + coefficient * cm[l] * cm[m];
                        E2 = E2 + coefficient * dx[l] * dx[m];
                        der[l] = der[l] + coefficient * cm[m];
                        der[m] = der[m] + coefficient * cm[l];
                        der1[l] = der1[l] + coefficient * dx[m];
                        der1[m] = der1[m] + coefficient * dx[l];
                        second = up(second + up(up(ahi(coefficient) * radius[l]) * radius[m]));
                    }
            Q transverse = 0;
            for (int l = 0; l < 5; l++) {
                E1 = E1 + der[l] * dx[l];
                transverse =
                    up(transverse + up(up(ahi(der[l]) + up(ahi(der1[l]) / 2)) * radius[l]));
            }
            Q bound = up(ahi(E0) + up(ahi(E1) / 2) + up(ahi(E2) / 4));
            bound = up(bound + transverse + second);
            result[i][j] = bound;
        }
    }
    return result;
}
bool pointcert(const X &x, C v, Q &rad) {
    M A;
    if (!inverse(jac(x), A))
        return false;
    ZX xx;
    for (int i = 0; i < 5; i++)
        xx[i] = Z(x[i]);
    auto g = grad(xx);
    std::array<Z, 5> f{};
    for (int i = 0; i < 4; i++)
        f[i] = g[i] - g[4] - Z(3 * aa[i]) - Z(v) * I(3 * bb[i]);
    f[4] = cubic(xx) - Z(1);
    Q res = 0;
    for (int i = 0; i < 5; i++) {
        Z z;
        for (int k = 0; k < 5; k++)
            z = z + Z(A[i][k]) * f[k];
        res = qmax(res, ahi(z));
    }
    rad = qmax(1e-24L, up(8 * res));
    ZX box = xx;
    for (int i = 0; i < 5; i++) {
        box[i].r = box[i].r + I(-rad, rad);
        box[i].i = box[i].i + I(-rad, rad);
    }
    Q k = contraction(A, box);
    return k < 0.75L && up(res + up(k * rad)) < rad;
}
using Poly = std::array<Z, 4>;
Poly pmul(const Poly &a, const Poly &b) {
    Poly c{};
    for (int i = 0; i < 4; i++)
        for (int j = 0; j + i < 4; j++)
            c[i + j] = c[i + j] + a[i] * b[j];
    return c;
}
std::array<Poly, 5> along(const X &x, const X &y, C v, C w) {
    std::array<Poly, 5> xp{}, g{}, f{};
    for (int i = 0; i < 5; i++) {
        xp[i][0] = (Z(x[i]) + Z(y[i])) / I(2);
        xp[i][1] = Z(y[i]) - Z(x[i]);
    }
    for (int t = 0; t < nt; t++) {
        for (int a = 0; a < 3; a++) {
            Poly p = pmul(xp[idx[t][(a + 1) % 3]], xp[idx[t][(a + 2) % 3]]);
            for (int k = 0; k < 4; k++)
                g[idx[t][a]][k] = g[idx[t][a]][k] + Z(cc[t]) * p[k];
        }
        Poly p = pmul(pmul(xp[idx[t][0]], xp[idx[t][1]]), xp[idx[t][2]]);
        for (int k = 0; k < 4; k++)
            f[4][k] = f[4][k] + Z(cc[t]) * p[k];
    }
    for (int i = 0; i < 4; i++) {
        for (int k = 0; k < 4; k++)
            f[i][k] = g[i][k] - g[4][k];
        f[i][0] = f[i][0] - Z(3 * aa[i]) - ((Z(v) + Z(w)) / I(2)) * I(3 * bb[i]);
        f[i][1] = f[i][1] - (Z(w) - Z(v)) * I(3 * bb[i]);
    }
    f[4][0] = f[4][0] - Z(1);
    return f;
}
bool tube(const X &x, const X &y, C v, C w, Q rstart, Q rend, Q &uerror, Q &margin) {
    X mid;
    ZX cm, dx;
    for (int i = 0; i < 5; i++) {
        mid[i] = (x[i] + y[i]) / Q(2);
        cm[i] = (Z(x[i]) + Z(y[i])) / I(2);
        dx[i] = Z(y[i]) - Z(x[i]);
    }
    M A;
    if (!inverse(jac(mid), A))
        return false;
    auto f = along(x, y, v, w);
    std::array<Q, 5> res{}, rad{};
    for (int i = 0; i < 5; i++) {
        Q bound = 0, scale = 1;
        for (int d = 0; d < 4; d++) {
            Z z;
            for (int k = 0; k < 5; k++)
                z = z + Z(A[i][k]) * f[k][d];
            bound = up(bound + up(ahi(z) * scale));
            scale /= 2;
        }
        res[i] = bound;
        rad[i] = qmax(up(8 * bound), qmax(up(4 * rstart), up(4 * rend)));
        rad[i] = qmax(rad[i], 1e-24L);
    }
    Q k = 0;
    bool certified = false;
    for (int iteration = 0; iteration < 5; iteration++) {
        auto H = contraction_path(A, cm, dx, rad);
        std::array<Q, 5> needed{};
        k = 0;
        certified = true;
        for (int i = 0; i < 5; i++) {
            Q kr = 0;
            for (int j = 0; j < 5; j++)
                kr = up(kr + up(H[i][j] * rad[j]));
            k = qmax(k, up(kr / rad[i]));
            needed[i] = up(res[i] + kr);
            if (!(needed[i] < rad[i]))
                certified = false;
        }
        if (certified && k < 0.875L)
            break;
        certified = false;
        for (int i = 0; i < 5; i++)
            rad[i] = qmax(rad[i], up(2 * needed[i]));
    }
    if (!certified)
        return false;
    ZX box = cm;
    for (int i = 0; i < 5; i++) {
        Q rr = up(ahi(dx[i]) / 2 + rad[i]);
        box[i].r = box[i].r + I(-rr, rr);
        box[i].i = box[i].i + I(-rr, rr);
    }
    margin = qmax(margin, k);
    // Uniform difference of u(x(t)) from the chord between computed endpoints.
    Q projected = 0;
    Z curvature;
    for (int t = 0; t < nt; t++)
        for (int a = 0; a < 3; a++)
            if (idx[t][a] == 4) {
                int j = idx[t][(a + 1) % 3], l = idx[t][(a + 2) % 3];
                Q coefficient = up(Q(std::abs(cc[t])) / 3);
                projected =
                    up(projected +
                       up(coefficient * up(up(ahi(box[j]) * rad[l]) + up(ahi(box[l]) * rad[j]))));
                curvature = curvature + (Z(cc[t]) * dx[j] * dx[l]) / I(3);
            }
    ZX ex, ey;
    for (int i = 0; i < 5; i++) {
        ex[i] = Z(x[i]);
        ey[i] = Z(y[i]);
    }
    Q endpoint = qmax(ahi(uvalue(ex) - Z(uvalue(x))), ahi(uvalue(ey) - Z(uvalue(y))));
    uerror = up(projected + up(ahi(curvature) / 4) + endpoint);
    // Exact polar identity: u'(v)=-sum(b_j*x_j)/sum(x_j).
    // It follows by pairing H_Q*x'=3*u'*1+3*b with x and using
    // Euler H_Q*x=2*grad Q and (grad Q)*x'=0.  Bounding this ratio
    // retains cancellations lost by a raw coordinate-wise u Lipschitz bound.
    Z S0, S1, B0, B1;
    Q transverseS = 0;
    for (int j = 0; j < 5; j++) {
        S0 = S0 + cm[j];
        S1 = S1 + dx[j];
        transverseS = up(transverseS + rad[j]);
        if (j < 4) {
            B0 = B0 + Z(bb[j]) * cm[j];
            B1 = B1 + Z(bb[j]) * dx[j];
        }
    }
    Q denominator = down(down(alo(S0) - up(ahi(S1) / 2)) - transverseS);
    if (denominator > 0) {
        Z DV = Z(w) - Z(v), DU = Z(uvalue(y)) - Z(uvalue(x));
        Z N0 = -DV * B0 - DU * S0, N1 = -DV * B1 - DU * S1;
        Q numerator = up(ahi(N0) + up(ahi(N1) / 2));
        for (int j = 0; j < 5; j++) {
            Z coefficient = -DU;
            if (j < 4)
                coefficient = coefficient - DV * I(bb[j]);
            numerator = up(numerator + up(ahi(coefficient) * rad[j]));
        }
        ZX startbox = ex, endbox = ey;
        for (int j = 0; j < 5; j++) {
            startbox[j].r = startbox[j].r + I(-rstart, rstart);
            startbox[j].i = startbox[j].i + I(-rstart, rstart);
            endbox[j].r = endbox[j].r + I(-rend, rend);
            endbox[j].i = endbox[j].i + I(-rend, rend);
        }
        Q eps = qmax(ahi(uvalue(startbox) - Z(uvalue(x))), ahi(uvalue(endbox) - Z(uvalue(y))));
        Q alternative = up(eps + up(up(numerator / denominator) / 2));
        uerror = std::min(uerror, alternative);
    }
    return true;
}
Q segment_distance(Z A, Z B) {
    Z D = B - A;
    I dd = D.r * D.r + D.i * D.i;
    if (dd.h == 0)
        return alo(A);
    if (dd.l <= 0)
        return qmax(0, down(alo(A) - ahi(D)));
    I tt = -(A.r * D.r + A.i * D.i) / dd;
    if (tt.h < 0)
        return alo(A);
    if (tt.l > 1)
        return alo(B);
    I area = A.r * D.i - A.i * D.r;
    Q numerator = loabs(area);
    return qmax(0, down(numerator / up(sqrtl(dd.h))));
}
struct State {
    std::array<X, 30> x;
    std::array<Q, 30> rad;
    std::array<C, 30> u;
    std::array<int, 30> order;
    C v;
};
const C rotate(1, 1.25L);
std::array<int, 30> ordering(const std::array<C, 30> &u) {
    std::array<int, 30> a;
    std::iota(a.begin(), a.end(), 0);
    std::sort(a.begin(), a.end(),
              [&](int i, int j) { return (rotate * u[i]).r < (rotate * u[j]).r; });
    return a;
}
struct Event {
    I t;
    int a, b;
};
bool crossings(const State &s, const State &t, std::vector<int> &word) {
    std::vector<Event> events;
    auto order = s.order;
    std::array<int, 30> ps, pt;
    for (int k = 0; k < 30; k++) {
        ps[s.order[k]] = k;
        pt[t.order[k]] = k;
    }
    for (int i = 0; i < 30; i++)
        for (int j = 0; j < i; j++) {
            Z a = Z(rotate) * (Z(s.u[i]) - Z(s.u[j])), b = Z(rotate) * (Z(t.u[i]) - Z(t.u[j]));
            int sa = a.r.l > 0 ? 1 : (a.r.h < 0 ? -1 : 0),
                sb = b.r.l > 0 ? 1 : (b.r.h < 0 ? -1 : 0);
            if (!sa || !sb)
                return false;
            if ((sa > 0) != (ps[i] > ps[j]) || (sb > 0) != (pt[i] > pt[j]))
                return false;
            if (sa == sb)
                continue;
            I ti = -a.r / (b.r - a.r);
            if (ti.l <= 0 || ti.h >= 1)
                return false;
            events.push_back({ti, i, j});
        }
    std::sort(events.begin(), events.end(),
              [](auto &a, auto &b) { return a.t.l + a.t.h < b.t.l + b.t.h; });
    // Every overlapping event pair sharing a strand must be separated.
    for (size_t k = 0; k < events.size(); k++)
        for (size_t l = k + 1; l < events.size(); l++)
            if (events[k].t.h >= events[l].t.l && events[l].t.h >= events[k].t.l) {
                auto a = events[k], b = events[l];
                if (a.a == b.a || a.a == b.b || a.b == b.a || a.b == b.b)
                    return false;
            }
    std::vector<int> letters;
    for (auto e : events) {
        int p = std::find(order.begin(), order.end(), e.a) - order.begin(),
            q = std::find(order.begin(), order.end(), e.b) - order.begin();
        if (std::abs(p - q) != 1)
            return false;
        int k = std::min(p, q), a = order[k], b = order[k + 1];
        Z z0 = Z(rotate) * (Z(s.u[a]) - Z(s.u[b])), z1 = Z(rotate) * (Z(t.u[a]) - Z(t.u[b]));
        Z crossing = z0 + (z1 - z0) * e.t;
        int sign = crossing.i.h < 0 ? 1 : (crossing.i.l > 0 ? -1 : 0);
        if (!sign)
            return false;
        letters.push_back(sign * (k + 1));
        std::swap(order[k], order[k + 1]);
    }
    if (order != t.order)
        return false;
    word.insert(word.end(), letters.begin(), letters.end());
    return true;
}
uint64_t accepted = 0, rejected = 0, newtonfails = 0, tubefails = 0, sepfails = 0, crossfails = 0;
Q max_contraction = 0, min_separation = HUGE_VALL;
bool PREVIEW = false;
bool attempt_preview(const State &s, C v, State &out, std::vector<int> &letters) {
    out = s;
    out.v = v;
    std::array<Q, 30> errors{};
    C dv = v - s.v, midv = (v + s.v) / Q(2);
    for (int i = 0; i < 30; i++) {
        M a;
        if (!inverse(jac(s.x[i]), a))
            return false;
        X rhs{};
        for (int j = 0; j < 4; j++)
            rhs[j] = dv * Q(3 * bb[j]) / Q(2);
        X pred = mul(a, rhs), mid;
        for (int j = 0; j < 5; j++)
            mid[j] = s.x[i][j] + pred[j];
        if (!newton(mid, midv)) {
            newtonfails++;
            return false;
        }
        if (!inverse(jac(mid), a))
            return false;
        pred = mul(a, rhs);
        for (int j = 0; j < 5; j++)
            out.x[i][j] = mid[j] + pred[j];
        if (!newton(out.x[i], v)) {
            newtonfails++;
            return false;
        }
        out.rad[i] = 1e-26L;
        out.u[i] = uvalue(out.x[i]);
        errors[i] = 8 * ab(uvalue(mid) - (s.u[i] + out.u[i]) / Q(2)) + 1e-24L;
    }
    for (int i = 0; i < 30; i++)
        for (int j = 0; j < i; j++)
            if (segment_distance(Z(s.u[i]) - Z(s.u[j]), Z(out.u[i]) - Z(out.u[j])) <=
                errors[i] + errors[j]) {
                sepfails++;
                return false;
            }
    out.order = ordering(out.u);
    if (!crossings(s, out, letters)) {
        crossfails++;
        return false;
    }
    return true;
}
bool attempt(const State &s, C v, State &out, std::vector<int> &letters) {
    if (PREVIEW)
        return attempt_preview(s, v, out, letters);
    out = s;
    out.v = v;
    std::array<Q, 30> errors{};
    C dv = v - s.v;
    Q localmargin = 0;
    for (int i = 0; i < 30; i++) {
        M a;
        if (!inverse(jac(s.x[i]), a)) {
            newtonfails++;
            return false;
        }
        X rhs{};
        for (int j = 0; j < 4; j++)
            rhs[j] = dv * Q(3 * bb[j]);
        X pred = mul(a, rhs);
        for (int j = 0; j < 5; j++)
            out.x[i][j] = s.x[i][j] + pred[j];
        if (!newton(out.x[i], v) || !pointcert(out.x[i], v, out.rad[i])) {
            newtonfails++;
            return false;
        }
        if (!tube(s.x[i], out.x[i], s.v, v, s.rad[i], out.rad[i], errors[i], localmargin)) {
            tubefails++;
            return false;
        }
        out.u[i] = uvalue(out.x[i]);
    }
    Q localmin = HUGE_VALL;
    for (int i = 0; i < 30; i++)
        for (int j = 0; j < i; j++) {
            Q distance = segment_distance(Z(s.u[i]) - Z(s.u[j]), Z(out.u[i]) - Z(out.u[j]));
            if (!(distance > up(errors[i] + errors[j]))) {
                sepfails++;
                return false;
            }
            localmin = std::min(localmin, distance);
        }
    out.order = ordering(out.u);
    if (!crossings(s, out, letters)) {
        crossfails++;
        return false;
    }
    max_contraction = qmax(max_contraction, localmargin);
    min_separation = std::min(min_separation, localmin);
    return true;
}
bool transport(State &s, C goal, std::vector<int> &word, int limit = 20000) {
    C origin = s.v;
    Q t = 0, h = 0.0625L;
    int steps = 0;
    while (t < 1) {
        if (++steps > limit)
            return false;
        Q nt = std::min(Q(1), t + h);
        C v = nt == 1 ? goal : origin + (goal - origin) * nt;
        State next;
        std::vector<int> letters;
        if (attempt(s, v, next, letters)) {
            s = next;
            word.insert(word.end(), letters.begin(), letters.end());
            t = nt;
            accepted++;
            h = std::min(Q(0.125L), h * 1.4L);
            if (accepted % 100 == 0)
                std::cerr << "progress " << accepted << " t " << (double)t << " h " << (double)h
                          << " rejects " << rejected << " failures " << newtonfails << ","
                          << tubefails << "," << sepfails << "," << crossfails << std::endl;
        } else {
            rejected++;
            h /= 2;
            if (h < 1e-30L)
                return false;
        }
    }
    return true;
}
Q parse(const std::string &s) { return strtold(s.c_str(), nullptr); }
C readc(std::istream &in) {
    std::string a, b;
    in >> a >> b;
    return {parse(a), parse(b)};
}
std::string qs(Q q) {
    char b[160];
    snprintf(b, sizeof(b), "%.21Lg", q);
    return b;
}
struct Branch {
    int id, e;
    C v;
    Q vr;
    C u;
    Q ur;
};
Q center_rounding_margin(C z) {
    Q er = qmax(qabs(nextafterl(z.r, HUGE_VALL) - z.r), qabs(z.r - nextafterl(z.r, -HUGE_VALL)));
    Q ei = qmax(qabs(nextafterl(z.i, HUGE_VALL) - z.i), qabs(z.i - nextafterl(z.i, -HUGE_VALL)));
    return up(up(2 * er) + up(2 * ei));
}

Z endpoint_u(const X &x, Q rad) {
    ZX b;
    for (int j = 0; j < 5; j++) {
        b[j] = Z(x[j]);
        b[j].r = b[j].r + I(-rad, rad);
        b[j].i = b[j].i + I(-rad, rad);
    }
    return uvalue(b);
}
int main(int argc, char **argv) {
    assert(argc >= 3);
    std::ifstream in(argv[1]);
    assert(in);
    int n, m;
    in >> n >> m;
    assert(n == 30 && m == 387);
    State seed;
    seed.v = readc(in);
    for (int i = 0; i < 30; i++) {
        for (int j = 0; j < 5; j++)
            seed.x[i][j] = readc(in);
        assert(newton(seed.x[i], seed.v));
        assert(pointcert(seed.x[i], seed.v, seed.rad[i]));
        seed.u[i] = uvalue(seed.x[i]);
    }
    seed.order = ordering(seed.u);
    for (int i = 0; i < 30; i++)
        for (int j = 0; j < i; j++)
            assert(alo(endpoint_u(seed.x[i], seed.rad[i]) - endpoint_u(seed.x[j], seed.rad[j])) >
                   0);
    std::vector<Branch> branches;
    for (int i = 0; i < m; i++) {
        Branch b;
        std::string s;
        in >> b.id >> b.e;
        b.v = readc(in);
        in >> s;
        b.vr = parse(s);
        b.u = readc(in);
        in >> s;
        b.ur = parse(s);
        b.vr = down(down(b.vr) - center_rounding_margin(b.v));
        b.ur = down(down(b.ur) - center_rounding_margin(b.u));
        assert(b.vr > 0 && b.ur > 0);
        branches.push_back(b);
    }
    assert(in);
    int first = argc > 3 ? std::atoi(argv[3]) : 0, last = argc > 4 ? std::atoi(argv[4]) : m;
    assert(0 <= first && first <= last && last <= m);
    PREVIEW = argc > 5 && std::string(argv[5]) == "--preview";
    std::cerr << "Initial thirty Krawczyk roots PASS" << std::endl;
    std::vector<int> ignored;
    C base(-0.5L, 0.015625L);
    assert(transport(seed, base, ignored));
    // Relabel the fibre by its real order in the fixed rotated u-coordinate.
    State base_state = seed;
    for (int i = 0; i < 30; i++) {
        base_state.x[i] = seed.x[seed.order[i]];
        base_state.rad[i] = seed.rad[seed.order[i]];
        base_state.u[i] = seed.u[seed.order[i]];
        base_state.order[i] = i;
    }
    std::ofstream out(argv[2]);
    assert(out);
    out << "{\n\"verified\":" << (PREVIEW ? "false" : "true")
        << ",\"preview_only\":" << (PREVIEW ? "true" : "false")
        << ",\"arithmetic\":\"outward extended-precision intervals with conservative relative "
           "inflation\",\"base_v\":[-0.5,0.015625],\"projection_rotation\":[1,1.25],\n\"first\":"
        << first << ",\"last\":" << last << ",\"branches\":[\n";
    for (int ii = first; ii < last; ii++) {
        Branch b = branches[ii];
        State state = base_state;
        std::vector<int> word;
        Q rho = b.vr / 2;
        bool done = false;
        int pair_a = -1, pair_b = -1;
        for (int retry = 0; retry < 10; retry++) {
            state = base_state;
            word.clear();
            C end = b.v + (base - b.v) * (rho / ab(base - b.v));
            assert(ahi(Z(end) - Z(b.v)) < b.vr);
            assert(alo(Z(end) - Z(b.v)) > ldexpl(1, -48));
            assert(transport(state, end, word));
            std::vector<int> inside;
            bool clear = true;
            std::array<Z, 30> endpoint{};
            for (int i = 0; i < 30; i++) {
                endpoint[i] = endpoint_u(state.x[i], state.rad[i]);
                Z difference = endpoint[i] - Z(b.u);
                if (ahi(difference) < b.ur)
                    inside.push_back(i);
                else if (alo(difference) <= b.ur)
                    clear = false;
            }
            for (int i = 1; i < 30; i++)
                if (!((Z(rotate) * endpoint[state.order[i - 1]]).r.h <
                      (Z(rotate) * endpoint[state.order[i]]).r.l))
                    clear = false;
            if (clear && inside.size() == 2) {
                int pa = std::find(state.order.begin(), state.order.end(), inside[0]) -
                         state.order.begin(),
                    pb = std::find(state.order.begin(), state.order.end(), inside[1]) -
                         state.order.begin();
                if (std::abs(pa - pb) == 1) {
                    pair_a = std::min(pa, pb) + 1;
                    pair_b = pair_a + 1;
                    done = true;
                    break;
                }
            }
            rho /= 4;
        }
        assert(done);
        if (ii > first)
            out << ",\n";
        out << "{\"id\":" << b.id << ",\"exponent\":" << b.e << ",\"adjacent_pair\":[" << pair_a
            << "," << pair_b << "],\"end_v\":[\"" << qs(state.v.r) << "\",\"" << qs(state.v.i)
            << "\"],\"braid\":[";
        for (size_t j = 0; j < word.size(); j++) {
            if (j)
                out << ",";
            out << word[j];
        }
        out << "]}";
        out.flush();
        std::cout << "PASS branch " << b.id << " exponent " << b.e << " braid " << word.size()
                  << " steps " << accepted << " rejects " << rejected << " failures " << newtonfails
                  << "," << tubefails << "," << sepfails << "," << crossfails << std::endl;
    }
    out << "\n],\"accepted_segments\":" << accepted << ",\"rejected_trials\":" << rejected
        << ",\"max_contraction\":\"" << qs(max_contraction) << "\",\"min_polygon_separation\":\""
        << qs(min_separation) << "\"}\n";
    return 0;
}
