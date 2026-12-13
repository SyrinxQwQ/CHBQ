// Strict Q-changing seventh-node wall transport. No candidate word is assumed.
#define main old_polar_main
#include "determinantal_braid_transport.cpp"
#undef main
std::array<int, 10> deltaC;
struct QP {
    std::array<Z, 5> a{};
    QP() {}
    QP(int c) { a[0] = Z(c); }
    QP(Z c) { a[0] = c; }
};
QP operator+(QP a, QP b) {
    for (int i = 0; i < 5; i++)
        a.a[i] = a.a[i] + b.a[i];
    return a;
}
QP operator-(QP a, QP b) {
    for (int i = 0; i < 5; i++)
        a.a[i] = a.a[i] - b.a[i];
    return a;
}
QP operator-(QP a) {
    for (int i = 0; i < 5; i++)
        a.a[i] = -a.a[i];
    return a;
}
QP operator*(const QP &a, const QP &b) {
    QP c;
    for (int i = 0; i < 5; i++)
        for (int j = 0; i + j < 5; j++)
            c.a[i + j] = c.a[i + j] + a.a[i] * b.a[j];
    return c;
}
template <class T> std::array<T, 5> qY(const std::array<T, 5> &x) {
    std::array<T, 5> y = x;
    y[4] = T(1);
    for (int i = 0; i < 4; i++)
        y[4] = y[4] - x[i];
    return y;
}
template <class T> std::array<T, 5> qgrad(const std::array<T, 5> &y, T z, bool derivative = false) {
    std::array<T, 5> g{};
    for (int t = 0; t < 10; t++) {
        T cf = derivative ? T(deltaC[t]) : T(cc[t]) + T(deltaC[t]) * z;
        for (int a = 0; a < 3; a++)
            g[idx[t][a]] = g[idx[t][a]] + cf * y[idx[t][(a + 1) % 3]] * y[idx[t][(a + 2) % 3]];
    }
    return g;
}
template <class T> T qcubic(const std::array<T, 5> &y, T z, bool derivative = false) {
    T f(0);
    for (int t = 0; t < 10; t++) {
        T cf = derivative ? T(deltaC[t]) : T(cc[t]) + T(deltaC[t]) * z;
        f = f + cf * y[idx[t][0]] * y[idx[t][1]] * y[idx[t][2]];
    }
    return f;
}
template <class T> std::array<T, 5> qfun(const std::array<T, 5> &x, T z, bool derivative = false) {
    auto y = qY(x), g = qgrad(y, z, derivative);
    std::array<T, 5> f{};
    for (int i = 0; i < 4; i++)
        f[i] = g[i] - g[4];
    f[4] = qcubic(y, z, derivative);
    if (!derivative)
        f[4] = f[4] - x[4] * x[4] * x[4];
    return f;
}
template <class T> std::array<std::array<T, 5>, 5> qjac(const std::array<T, 5> &x, T z) {
    auto y = qY(x), g = qgrad(y, z);
    std::array<std::array<T, 5>, 5> H{}, J{};
    for (int t = 0; t < 10; t++) {
        T cf = T(cc[t]) + T(deltaC[t]) * z;
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                if (a != b)
                    H[idx[t][a]][idx[t][b]] = H[idx[t][a]][idx[t][b]] + cf * y[idx[t][3 - a - b]];
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            J[i][j] = H[i][j] - H[i][4] - H[4][j] + H[4][4];
    for (int j = 0; j < 4; j++)
        J[4][j] = g[j] - g[4];
    J[4][4] = -T(3) * x[4] * x[4];
    return J;
}
bool qnewton(X &x, C z) {
    for (int k = 0; k < 24; k++) {
        M A;
        if (!inverse(qjac(x, z), A))
            return false;
        X d = mul(A, qfun(x, z));
        Q err = 0, size = 1;
        for (int j = 0; j < 5; j++) {
            x[j] = x[j] - d[j];
            err = qmax(err, ab(d[j]));
            size = qmax(size, ab(x[j]));
            if (!good(x[j]))
                return false;
        }
        if (err < 1e-28Q * size)
            return true;
    }
    return false;
}
bool qpoint(const X &x, C z, Q &rad, bool large = false) {
    M A;
    if (!inverse(qjac(x, z), A))
        return false;
    ZX xx;
    for (int i = 0; i < 5; i++)
        xx[i] = Z(x[i]);
    auto f = qfun(xx, Z(z));
    Q res = 0;
    for (int i = 0; i < 5; i++) {
        Z v;
        for (int j = 0; j < 5; j++)
            v = v + Z(A[i][j]) * f[j];
        res = qmax(res, ahi(v));
    }
    if (!large)
        rad = qmax(1e-28Q, up(8 * res));
    ZX box = xx;
    for (int j = 0; j < 5; j++) {
        box[j].r = box[j].r + I(-rad, rad);
        box[j].i = box[j].i + I(-rad, rad);
    }
    auto J = qjac(box, Z(z));
    Q kk = 0;
    for (int i = 0; i < 5; i++) {
        Q row = 0;
        for (int j = 0; j < 5; j++) {
            Z v(i == j ? 1 : 0);
            for (int k = 0; k < 5; k++)
                v = v - Z(A[i][k]) * J[k][j];
            row = up(row + ahi(v));
        }
        kk = qmax(kk, row);
    }
    return kk < .75Q && up(res + up(kk * rad)) < rad;
}
Q pbound(const QP &p) {
    Q out = 0, scale = 1;
    for (int d = 0; d < 5; d++) {
        out = up(out + up(ahi(p.a[d]) * scale));
        scale /= 2;
    }
    return out;
}
QP linepoly(C a, C b) {
    QP p;
    p.a[0] = (Z(a) + Z(b)) / I(2);
    p.a[1] = Z(b) - Z(a);
    return p;
}
std::array<std::array<std::array<Z, 4>, 4>, 4> third_bound(C z, C w) {
    Z zz = (Z(z) + Z(w)) / I(2);
    Z dz = Z(w) - Z(z);
    zz.r = zz.r + I(-hiabs(dz.r) / 2, hiabs(dz.r) / 2);
    zz.i = zz.i + I(-hiabs(dz.i) / 2, hiabs(dz.i) / 2);
    std::array<std::array<std::array<Z, 5>, 5>, 5> C3{};
    for (int t = 0; t < 10; t++) {
        Z cf = Z(cc[t]) + Z(deltaC[t]) * zz;
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                if (a != b)
                    C3[idx[t][a]][idx[t][b]][idx[t][3 - a - b]] = cf;
    }
    std::array<std::array<std::array<Z, 4>, 4>, 4> K{};
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++)
                for (int ai = 0; ai < 2; ai++)
                    for (int aj = 0; aj < 2; aj++)
                        for (int ak = 0; ak < 2; ak++) {
                            int a = ai ? 4 : i, b = aj ? 4 : j, c = ak ? 4 : k;
                            K[i][j][k] = K[i][j][k] + Z((ai + aj + ak) % 2 ? -1 : 1) * C3[a][b][c];
                        }
    return K;
}
Q qmaxcontract = 0;
bool qtube(const X &x, const X &y, C z, C w, Q r0, Q r1, Q &serr) {
    std::array<QP, 5> xp;
    X mid;
    for (int j = 0; j < 5; j++) {
        xp[j] = linepoly(x[j], y[j]);
        mid[j] = (x[j] + y[j]) / Q(2);
    }
    QP zp = linepoly(z, w);
    auto f = qfun(xp, zp);
    auto J = qjac(xp, zp);
    M A;
    if (!inverse(qjac(mid, (z + w) / Q(2)), A))
        return false;
    std::array<Q, 5> res{}, rad{};
    Bounds base{};
    for (int i = 0; i < 5; i++) {
        QP v;
        for (int k = 0; k < 5; k++)
            v = v + QP(Z(A[i][k])) * f[k];
        res[i] = pbound(v);
        rad[i] = qmax(1e-28Q, qmax(up(8 * res[i]), qmax(up(4 * r0), up(4 * r1))));
        for (int j = 0; j < 5; j++) {
            QP e(i == j ? 1 : 0);
            for (int k = 0; k < 5; k++)
                e = e - QP(Z(A[i][k])) * J[k][j];
            base[i][j] = pbound(e);
        }
    }
    auto K = third_bound(z, w);
    Q worst = 0;
    for (int trial = 0; trial < 6; trial++) {
        Bounds err{};
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    err[i][j] = up(err[i][j] + up(ahi(K[i][j][k]) * rad[k]));
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++)
                err[4][j] = up(err[4][j] + up(pbound(J[j][k]) * rad[k]));
            for (int k = 0; k < 4; k++)
                for (int l = 0; l < 4; l++)
                    err[4][j] = up(err[4][j] + up(up(up(ahi(K[j][k][l]) * rad[k]) * rad[l]) / 2));
        }
        err[4][4] = up(up(up(6 * pbound(xp[4])) * rad[4]) + up(up(3 * rad[4]) * rad[4]));
        std::array<Q, 5> needed{};
        bool good = true;
        worst = 0;
        for (int i = 0; i < 5; i++) {
            Q kr = 0;
            for (int j = 0; j < 5; j++) {
                Q e = base[i][j];
                for (int k = 0; k < 5; k++)
                    e = up(e + up(ahi(Z(A[i][k])) * err[k][j]));
                kr = up(kr + up(e * rad[j]));
            }
            needed[i] = up(res[i] + kr);
            worst = qmax(worst, up(kr / rad[i]));
            if (!(needed[i] < rad[i]))
                good = false;
        }
        if (good && worst < .875Q) {
            serr = rad[4];
            qmaxcontract = qmax(qmaxcontract, worst);
            return true;
        }
        for (int i = 0; i < 5; i++)
            rad[i] = qmax(rad[i], up(2 * needed[i]));
    }
    return false;
}
struct QState {
    std::array<X, 10> x;
    std::array<Q, 10> rad;
    std::array<C, 31> s;
    std::array<int, 31> order;
    C z;
};
std::array<int, 30> rootid, phaseid;
std::array<C, 3> phase;
std::array<Z, 3> phasebox;
std::array<int, 31> qorder(const std::array<C, 31> &s) {
    std::array<int, 31> o;
    std::iota(o.begin(), o.end(), 0);
    std::sort(o.begin(), o.end(),
              [&](int i, int j) { return (rotate * s[i]).r < (rotate * s[j]).r; });
    return o;
}
void projections(QState &s) {
    for (int j = 0; j < 30; j++)
        s.s[j] = phase[phaseid[j]] * s.x[rootid[j]][4];
    s.s[30] = C(0);
    s.order = qorder(s.s);
}
bool qcross(const QState &s, const QState &t, std::vector<int> &word) {
    std::vector<Event> ev;
    auto order = s.order;
    std::array<int, 31> ps, pt;
    for (int i = 0; i < 31; i++) {
        ps[s.order[i]] = i;
        pt[t.order[i]] = i;
    }
    for (int i = 0; i < 31; i++)
        for (int j = 0; j < i; j++) {
            Z a = Z(rotate) * (Z(s.s[i]) - Z(s.s[j])), b = Z(rotate) * (Z(t.s[i]) - Z(t.s[j]));
            int sa = a.r.l > 0 ? 1 : (a.r.h < 0 ? -1 : 0),
                sb = b.r.l > 0 ? 1 : (b.r.h < 0 ? -1 : 0);
            if (!sa || !sb)
                return false;
            if ((sa > 0) != (ps[i] > ps[j]) || (sb > 0) != (pt[i] > pt[j]))
                return false;
            if (sa == sb)
                continue;
            I tt = -a.r / (b.r - a.r);
            if (tt.l <= 0 || tt.h >= 1)
                return false;
            ev.push_back({tt, i, j});
        }
    std::sort(ev.begin(), ev.end(), [](auto &a, auto &b) { return a.t.l + a.t.h < b.t.l + b.t.h; });
    for (size_t k = 0; k < ev.size(); k++)
        for (size_t l = k + 1; l < ev.size(); l++)
            if (ev[k].t.h >= ev[l].t.l && ev[l].t.h >= ev[k].t.l) {
                auto a = ev[k], b = ev[l];
                if (a.a == b.a || a.a == b.b || a.b == b.a || a.b == b.b)
                    return false;
            }
    std::vector<int> letters;
    for (auto e : ev) {
        int p = std::find(order.begin(), order.end(), e.a) - order.begin(),
            q = std::find(order.begin(), order.end(), e.b) - order.begin();
        if (std::abs(p - q) != 1)
            return false;
        int k = std::min(p, q), a = order[k], b = order[k + 1];
        Z u = Z(rotate) * (Z(s.s[a]) - Z(s.s[b])), v = Z(rotate) * (Z(t.s[a]) - Z(t.s[b]));
        Z at = u + (v - u) * e.t;
        int sign = at.i.h < 0 ? 1 : (at.i.l > 0 ? -1 : 0);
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
uint64_t qa = 0, qr = 0, qnf = 0, qtf = 0, qsf = 0, qcf = 0;
Q qminsep = HUGE_VALQ;
bool qattempt(const QState &s, C goal, QState &out, std::vector<int> &letters) {
    out = s;
    out.z = goal;
    C dz = goal - s.z;
    std::array<Q, 10> err{};
    for (int i = 0; i < 10; i++) {
        M A;
        if (!inverse(qjac(s.x[i], s.z), A)) {
            qnf++;
            return false;
        }
        X rhs = qfun(s.x[i], s.z, true);
        for (int j = 0; j < 5; j++)
            rhs[j] = -rhs[j] * dz;
        X d = mul(A, rhs);
        for (int j = 0; j < 5; j++)
            out.x[i][j] = s.x[i][j] + d[j];
        if (!qnewton(out.x[i], goal) || !qpoint(out.x[i], goal, out.rad[i])) {
            qnf++;
            return false;
        }
        if (!qtube(s.x[i], out.x[i], s.z, goal, s.rad[i], out.rad[i], err[i])) {
            qtf++;
            return false;
        }
    }
    projections(out);
    std::array<Q, 31> errors{};
    for (int j = 0; j < 30; j++) {
        int i = rootid[j], p = phaseid[j];
        Q round0 = ahi(phasebox[p] * Z(s.x[i][4]) - Z(s.s[j])),
          round1 = ahi(phasebox[p] * Z(out.x[i][4]) - Z(out.s[j]));
        errors[j] = up(up(ahi(phasebox[p]) * err[i]) + qmax(round0, round1));
    }
    Q local = HUGE_VALQ;
    for (int i = 0; i < 31; i++)
        for (int j = 0; j < i; j++) {
            Q d = segment_distance(Z(s.s[i]) - Z(s.s[j]), Z(out.s[i]) - Z(out.s[j]));
            if (!(d > up(errors[i] + errors[j]))) {
                qsf++;
                return false;
            }
            local = std::min(local, d);
        }
    if (!qcross(s, out, letters)) {
        qcf++;
        return false;
    }
    qminsep = std::min(qminsep, local);
    return true;
}
bool qtransport(QState &s, C goal, std::vector<int> &word) {
    C origin = s.z;
    Q t = 0, h = .03125Q;
    int tries = 0;
    while (t < 1) {
        if (++tries > 50000)
            return false;
        Q nt = std::min(Q(1), t + h);
        C z = nt == 1 ? goal : origin + (goal - origin) * nt;
        QState out;
        std::vector<int> letters;
        if (qattempt(s, z, out, letters)) {
            s = out;
            t = nt;
            word.insert(word.end(), letters.begin(), letters.end());
            qa++;
            h = std::min(.1Q, h * 1.4Q);
            if (qa % 100 == 0)
                std::cerr << "Qprogress " << qa << " t " << (double)t << " failures " << qnf << ","
                          << qtf << "," << qsf << "," << qcf << std::endl;
        } else {
            qr++;
            h /= 2;
            if (h < 1e-28Q)
                return false;
        }
    }
    return true;
}
void qword(std::ostream &o, const std::vector<int> &w) {
    o << "[";
    for (size_t i = 0; i < w.size(); i++) {
        if (i)
            o << ",";
        o << w[i];
    }
    o << "]";
}
int main(int argc, char **argv) {
    assert(argc >= 3);
    std::ifstream in(argv[1]);
    int n, m, walls;
    in >> n >> m >> walls;
    assert(n == 10 && m == 30 && walls == 10);
    QState seed;
    seed.z = C(0);
    for (int i = 0; i < 10; i++)
        for (int j = 0; j < 5; j++)
            seed.x[i][j] = readc(in);
    for (int j = 0; j < 30; j++)
        in >> rootid[j] >> phaseid[j];
    Q sq = sqrtq(3);
    phase = {C(1), C(-.5Q, sq / 2), C(-.5Q, -sq / 2)};
    phasebox = {Z(1), Z(I(-.5Q), I(down(sq), up(sq)) / I(2)),
                Z(I(-.5Q), -I(down(sq), up(sq)) / I(2))};
    int first = argc > 3 ? atoi(argv[3]) : 0, last = argc > 4 ? atoi(argv[4]) : 10;
    std::ofstream out(argv[2]);
    out << "{\"verified_transport\":true,\"rho_is_killed\":false,\"first\":" << first
        << ",\"last\":" << last << ",\"walls\":[\n";
    for (int wall = 0; wall < 10; wall++) {
        int id;
        in >> id;
        assert(id == wall);
        std::array<int, 10> target;
        for (int j = 0; j < 10; j++) {
            in >> target[j];
            deltaC[j] = target[j] - cc[j];
        }
        std::array<C, 3> goals;
        for (auto &z : goals)
            z = readc(in);
        if (wall < first || wall >= last)
            continue;
        QState state = seed;
        for (int i = 0; i < 10; i++) {
            Q large = 1e-7Q;
            assert(qpoint(state.x[i], state.z, large, true));
            X initial = state.x[i];
            assert(qnewton(state.x[i], state.z));
            assert(qpoint(state.x[i], state.z, state.rad[i]));
            for (int j = 0; j < 5; j++)
                assert(ab(state.x[i][j] - initial[j]) + state.rad[i] < large / 2);
        }
        projections(state);
        std::vector<int> word;
        for (C z : goals)
            assert(qtransport(state, z, word));
        if (wall > first)
            out << ",\n";
        out << "{\"wall\":" << wall << ",\"braid\":";
        qword(out, word);
        out << ",\"end_s\":[";
        for (int j = 0; j < 30; j++) {
            if (j)
                out << ",";
            out << "[\"" << qs(state.s[j].r) << "\",\"" << qs(state.s[j].i) << "\"]";
        }
        out << "],\"end_x\":[";
        for (int i = 0; i < 10; i++) {
            if (i)
                out << ",";
            out << "[";
            for (int j = 0; j < 5; j++) {
                if (j)
                    out << ",";
                out << "[\"" << qs(state.x[i][j].r) << "\",\"" << qs(state.x[i][j].i) << "\"]";
            }
            out << "]";
        }
        out << "],\"end_radii\":[";
        for (int i = 0; i < 10; i++) {
            if (i)
                out << ",";
            out << "\"" << qs(state.rad[i]) << "\"";
        }
        out << "]}";
        out.flush();
        std::cout << "PASS Qwall " << wall << " braid " << word.size() << " segments " << qa
                  << " failures " << qnf << "," << qtf << "," << qsf << "," << qcf << std::endl;
    }
    out << "\n],\"accepted_segments\":" << qa << ",\"rejected_trials\":" << qr
        << ",\"max_contraction\":\"" << qs(qmaxcontract) << "\",\"min_separation\":\""
        << qs(qminsep) << "\"}\n";
}
