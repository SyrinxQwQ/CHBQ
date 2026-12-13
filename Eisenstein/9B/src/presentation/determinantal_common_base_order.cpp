// Independent actual-root standard-cut ordering at the common v basepoint.
#define main main_unused
#include "determinantal_braid_transport_strict.cpp"
#undef main
int main(int argc, char **argv) {
    assert(argc == 3);
    std::ifstream in(argv[1]);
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
    std::vector<int> word;
    assert(transport(seed, C(-.5Q, .015625Q), word));
    Q gap = HUGE_VALQ;
    std::array<Z, 30> u;
    for (int i = 0; i < 30; i++)
        u[i] = Z(rotate) * endpoint_u(seed.x[i], seed.rad[i]);
    for (int i = 1; i < 30; i++) {
        Q d = down(u[seed.order[i]].r.l - u[seed.order[i - 1]].r.h);
        assert(d > 0);
        gap = std::min(gap, d);
    }
    std::ofstream out(argv[2]);
    out << "{\"verified\":true,\"v\":[-0.5,0.015625],\"projection\":[1,1.25],\"all_thirty_root_"
           "boxes_ordered\":true,\"minimum_projected_gap\":\""
        << qs(gap) << "\"}\n";
    std::cout << "COMMON BASE ORDER PASS gap " << qs(gap) << std::endl;
}
