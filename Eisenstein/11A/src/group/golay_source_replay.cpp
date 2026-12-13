// Exact finite evaluation of the frozen selected source DAG.
#define Q10_OPTIMIZED_EXTERIOR
#define Q10_SCALAR_APPLY
#include "exterior3_cover.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
using namespace std;
struct Node {
    int32_t left, right, corner, old;
};
struct Query {
    int correction;
    vector<int32_t> parts;
};
int main(int argc, char **argv) {
    assert(argc == 3);
    auto start = chrono::steady_clock::now();
    ifstream in(argv[1], ios::binary);
    int32_t n, nq;
    in.read((char *)&n, 4);
    in.read((char *)&nq, 4);
    array<int32_t, 27> hp;
    in.read((char *)hp.data(), 108);
    array<CoverValue, 12> seeds;
    in.read((char *)seeds.data(), sizeof(seeds));
    vector<Node> nodes(n);
    in.read((char *)nodes.data(), sizeof(Node) * n);
    vector<Query> queries(nq);
    vector<int> use(n), pos(n, -1), neg(n, -1);
    for (int i = 13; i < n; i++) {
        use[abs(nodes[i].left)]++;
        use[abs(nodes[i].right)]++;
    }
    for (auto &q : queries) {
        int32_t k;
        in.read((char *)&k, 4);
        in.read((char *)&q.correction, 4);
        q.parts.resize(k);
        in.read((char *)q.parts.data(), 4 * k);
        for (int w : q.parts)
            use[abs(w)]++;
    }
    assert(in.good());
    vector<CoverValue> pool;
    vector<int> free;
    pool.reserve(100000);
    size_t peak = 0;
    uint64_t inversions = 0;
    auto put = [&](const CoverValue &v) {
        int k;
        if (free.empty()) {
            k = pool.size();
            pool.push_back(v);
        } else {
            k = free.back();
            free.pop_back();
            pool[k] = v;
        }
        peak = max(peak, pool.size() - free.size());
        return k;
    };
    auto get = [&](int w) -> const CoverValue & {
        int i = abs(w);
        assert(pos[i] >= 0);
        if (w >= 0)
            return pool[pos[i]];
        if (neg[i] < 0) {
            auto v = cover_inverse(pool[pos[i]], hp);
            neg[i] = put(v);
            inversions++;
        }
        return pool[neg[i]];
    };
    auto release = [&](int w) {
        int i = abs(w);
        assert(use[i] > 0);
        if (--use[i] == 0) {
            if (pos[i] >= 0) {
                free.push_back(pos[i]);
                pos[i] = -1;
            }
            if (neg[i] >= 0) {
                free.push_back(neg[i]);
                neg[i] = -1;
            }
        }
    };
    CoverValue identity;
    identity.matrix = cover_identity();
    pos[0] = put(identity);
    for (int i = 1; i <= 12; i++) {
        assert(seeds[i - 1].raw_X == unsigned(nodes[i].corner));
        pos[i] = put(seeds[i - 1]);
    }
    for (int i = 13; i < n; i++) {
        int a = nodes[i].left, b = nodes[i].right;
        // Copy before the second get can reallocate the pool.
        CoverValue av = get(a), bv = get(b), v = cover_product(av, bv, hp);
        assert(v.raw_X == unsigned(nodes[i].corner));
        release(a);
        release(b);
        pos[i] = put(v);
        if (use[i] == 0) {
            free.push_back(pos[i]);
            pos[i] = -1;
        }
        if (i % 100000 == 0)
            cerr << "exact cover nodes " << i << " / " << n << " live " << pool.size() - free.size()
                 << endl;
    }
    vector<CoverValue> out;
    for (auto &q : queries) {
        CoverValue v = identity;
        for (int w : q.parts) {
            auto z = get(w);
            v = cover_product(v, z, hp);
            release(w);
        }
        v.raw_X ^= cover_A_code(q.correction);
        out.push_back(v);
    }
    ofstream f(argv[2], ios::binary);
    f.write((char *)&nq, 4);
    f.write((char *)hp.data(), 108);
    f.write((char *)out.data(), out.size() * sizeof(CoverValue));
    assert(f.good());
    cout << "PASS all " << n << " inherited-corner comparisons; outputs " << nq << " peak live "
         << peak << " inversions " << inversions << " seconds "
         << chrono::duration<double>(chrono::steady_clock::now() - start).count() << endl;
}
