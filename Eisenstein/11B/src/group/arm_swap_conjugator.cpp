#include <algorithm>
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
    vector<vector<int>> chain = {tw, {9}, {8}, {7}, {6}, {1}, {2}, {3}, {4}, {5}, uw};
    vector<int> path;
    for (int i = 1; i < (int)chain.size(); i++) {
        path.insert(path.end(), chain[i].begin(), chain[i].end());
        path.insert(path.end(), chain[i - 1].begin(), chain[i - 1].end());
    }
    int ulabel = 0;
    for (int a : path)
        ulabel = g[a - 1][ulabel];
    vector<int> sigma = {0, 5, 6, 7, 8, 1, 2, 3, 4, 9, 10};
    vector<int> f(n, -1), queue = {0};
    f[0] = ulabel;
    long long checked = 0;
    for (size_t i = 0; i < queue.size(); i++)
        for (int a = 0; a < 11; a++) {
            int v = queue[i], w = g[a][v], y = g[sigma[a]][f[v]];
            if (f[w] < 0) {
                f[w] = y;
                queue.push_back(w);
            } else if (f[w] != y) {
                fprintf(stderr, "INCONSISTENT %d %d\n", v, a);
                return 1;
            }
            checked++;
        }
    if ((int)queue.size() != n)
        return 2;
    vector<int> inv(n, -1);
    for (int i = 0; i < n; i++) {
        if (inv[f[i]] >= 0)
            return 3;
        inv[f[i]] = i;
    }
    for (int i = 0; i < n; i++)
        if (f[f[i]] != i)
            return 4;
    ofstream fo("eleven_b/group/arm_swap_conjugator.bin", ios::binary);
    fo.write((char *)f.data(), 4 * n);
    printf("degree=%d u_label=%d edges_checked=%lld involution=true bijection=true\n", n,
           ulabel + 1, checked);
    printf("t_to_u_word=");
    for (int a : path)
        printf("%d,", a);
    printf("\n");
}
