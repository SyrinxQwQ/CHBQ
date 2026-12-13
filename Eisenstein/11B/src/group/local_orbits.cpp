#include <cstdio>
#include <fstream>
#include <numeric>
#include <vector>
using namespace std;
int main() {
    const int n = 920808;
    vector<vector<int>> g(11, vector<int>(n));
    ifstream fi("eleven_b/group/gens.bin", ios::binary);
    for (auto &x : g)
        fi.read((char *)x.data(), 4 * n);
    vector<int> tw, uw;
    for (int j = 0; j < 9; j++) {
        for (int k : {1, 6, 7, 8, 2, 3, 10})
            tw.push_back(k);
        for (int k : {1, 2, 3, 4, 6, 7, 10})
            uw.push_back(k);
    }
    auto eval = [&](int p, const vector<int> &w) {
        for (int a : w)
            p = g[a - 1][p];
        return p;
    };
    vector<int> e2w = {9};
    e2w.insert(e2w.end(), tw.begin(), tw.end());
    int p = eval(0, e2w);
    vector<int> h = {5};
    h.insert(h.end(), uw.begin(), uw.end());
    for (int a : {4, 5, 3, 4, 2, 3, 1, 2, 6, 1, 7, 6, 8, 7})
        h.push_back(a);
    vector<int> hi(h.rbegin(), h.rend());
    int q = eval(p, hi);
    auto orbit = [&](int start, const vector<int> &inds) {
        vector<char> vis(n);
        vector<int> todo = {start};
        vis[start] = 1;
        for (size_t i = 0; i < todo.size(); i++)
            for (int a : inds) {
                int v = g[a - 1][todo[i]];
                if (!vis[v]) {
                    vis[v] = 1;
                    todo.push_back(v);
                }
            }
        return todo.size();
    };
    printf("e2_label=%d H_orbit=%zu\n", p + 1, orbit(p, {1, 2, 3, 4, 5, 6, 7, 8, 10, 11}));
    printf("e2_conjugated_label=%d C_u_orbit=%zu\n", q + 1,
           orbit(q, {1, 2, 3, 4, 6, 7, 8, 10, 11}));
}
