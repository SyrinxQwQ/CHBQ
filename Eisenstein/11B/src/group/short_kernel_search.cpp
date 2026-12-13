#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
int main() {
    const int n = 920808;
    vector<vector<int>> g(11, vector<int>(n));
    vector<int> z(n);
    ifstream fi("eleven_b/group/gens.bin", ios::binary), fz("eleven_b/group/z.bin", ios::binary);
    for (auto &x : g)
        fi.read((char *)x.data(), 4 * n);
    fz.read((char *)z.data(), 4 * n);
    mt19937 rng(12541);
    int best = 100;
    vector<int> w(12);
    array<int, 4> st = {0, 17, 781, 82345};
    for (int trial = 0; trial < 200000; trial++) {
        iota(w.begin(), w.begin() + 11, 0);
        w[11] = rng() % 11;
        shuffle(w.begin(), w.end(), rng);
        bool bad = false;
        for (int j = 0; j < 12; j++)
            if (w[j] == w[(j + 1) % 12])
                bad = true;
        if (bad)
            continue;
        auto x = st;
        for (int k = 1; k < best; k++) {
            for (int a : w)
                for (auto &v : x)
                    v = g[a][v];
            if (x[0] == st[0])
                break;
            if (x[0] != z[st[0]] && x[0] != z[z[st[0]]])
                continue;
            int e = x[0] == z[st[0]] ? 1 : 2;
            bool pass = true;
            for (int j = 1; j < 4; j++)
                if (x[j] != (e == 1 ? z[st[j]] : z[z[st[j]]]))
                    pass = false;
            if (!pass)
                continue;
            vector<int> p(n);
            iota(p.begin(), p.end(), 0);
            for (int a : w)
                for (auto &v : p)
                    v = g[a][v];
            for (int i = 0; i < n && pass; i++) {
                int v = i;
                for (int t = 0; t < k; t++)
                    v = p[v];
                if (v != (e == 1 ? z[i] : z[z[i]]))
                    pass = false;
            }
            if (pass) {
                best = k;
                printf("FOUND trial=%d power=%d zexp=%d word=", trial, k, e);
                for (int a : w)
                    printf("%d,", a + 1);
                printf("\n");
                fflush(stdout);
            }
            break;
        }
    }
}
