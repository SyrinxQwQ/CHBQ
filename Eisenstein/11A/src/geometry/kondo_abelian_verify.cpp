// Independent verifier of the scalar-F2 Schreier cochain certificate.
// Each record is checked against its actual marked source cell, before
// updating union-find. No finite-group values or expected ranks are inputs.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
using namespace std;
int main(int argc, char **argv) {
    assert(argc == 2);
    string name = argv[1];
    ifstream f(name, ios::binary);
    uint32_t n, m, nr;
    f.read((char *)&n, 4);
    f.read((char *)&m, 4);
    f.read((char *)&nr, 4);
    vector<vector<int>> act(m, vector<int>(n)), back = act;
    for (auto &x : act)
        f.read((char *)x.data(), 4 * n);
    for (int g = 0; g < int(m); g++)
        for (int x = 0; x < int(n); x++)
            back[g][act[g][x]] = x;
    vector<vector<int>> rels(nr);
    for (auto &r : rels) {
        uint32_t k;
        f.read((char *)&k, 4);
        r.resize(k);
        f.read((char *)r.data(), 4 * k);
    }
    assert(f.good());
    ifstream sf(name + ".seeds", ios::binary);
    uint32_t ns;
    sf.read((char *)&ns, 4);
    vector<int> seeds(ns);
    sf.read((char *)seeds.data(), 4 * ns);
    assert(sf.good());
    const int total = 1 + n * m;
    vector<int> parent(total), size(total, 1);
    iota(parent.begin(), parent.end(), 0);
    auto root = [&](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto join = [&](int a, int b) {
        assert(parent[a] == a && parent[b] == b && a != b);
        if (a == 0 || b == 0) {
            if (b == 0)
                swap(a, b);
        } else if (size[a] < size[b])
            swap(a, b);
        parent[b] = a;
        size[a] += size[b];
    };
    ifstream proof(name + ".abelian_proof", ios::binary);
    assert(proof.good());
    uint64_t records = 0;
    auto read = [&](int &x, int &y, int &r, int &s) {
        int row[4];
        proof.read((char *)row, 16);
        assert(proof.good());
        x = row[0];
        y = row[1];
        r = row[2];
        s = row[3];
        records++;
        assert(x >= 0 && x < total && y >= 0 && y < total);
        assert(parent[x] == x && parent[y] == y && x != y);
    };
    vector<int> seen(n), queue{0};
    seen[0] = 1;
    for (size_t k = 0; k < queue.size(); k++)
        for (int g = 0; g < int(m); g++) {
            int state = queue[k], next = act[g][state];
            if (seen[next])
                continue;
            seen[next] = 1;
            queue.push_back(next);
            int a, b, r, s;
            read(a, b, r, s);
            assert(a == 1 + g * int(n) + state && b == 0 && r == -1 && s == state);
            join(a, b);
        }
    assert(queue.size() == n);
    for (int g : seeds) {
        assert(act[g][0] == 0);
        int a, b, r, s;
        read(a, b, r, s);
        assert(a == 1 + g * int(n) && b == 0 && r == -2 && s == 0);
        join(a, b);
    }
    vector<int> vars, odd;
    uint64_t cells = 0, local = 0;
    while (proof.peek() != EOF) {
        int a, b, r, start;
        read(a, b, r, start);
        assert(start >= 0 && start < int(n));
        vector<int> word;
        if (r >= 0) {
            assert(r < int(nr));
            word = rels[r];
            cells++;
        } else {
            int g = -3 - r;
            assert(g >= 0 && g < int(m) && act[g][start] != start);
            word = vector<int>(3, g + 1);
            local++;
        }
        int state = start;
        vars.clear();
        for (int x : word) {
            int g = abs(x) - 1;
            assert(g >= 0 && g < int(m));
            int edge;
            if (x > 0) {
                edge = 1 + g * int(n) + state;
                state = act[g][state];
            } else {
                state = back[g][state];
                edge = 1 + g * int(n) + state;
            }
            int value = root(edge);
            if (value)
                vars.push_back(value);
        }
        assert(state == start);
        sort(vars.begin(), vars.end());
        odd.clear();
        for (size_t i = 0; i < vars.size();) {
            size_t j = i + 1;
            while (j < vars.size() && vars[j] == vars[i])
                j++;
            if ((j - i) & 1)
                odd.push_back(vars[i]);
            i = j;
        }
        vector<int> expected;
        if (a)
            expected.push_back(a);
        if (b)
            expected.push_back(b);
        sort(expected.begin(), expected.end());
        assert(odd == expected);
        join(a, b);
    }
    assert(records == uint64_t(n) * m);
    for (int i = 0; i < total; i++)
        assert(root(i) == 0);
    ofstream out(name + ".abelian_verified.json");
    out << "{\"verified\":true,\"states\":" << n
        << ",\"directed_positive_edges\":" << uint64_t(n) * m << ",\"seed_classes\":" << ns
        << ",\"independently_checked_records\":" << records
        << ",\"global_cell_deductions\":" << cells << ",\"local_three_cycle_deductions\":" << local
        << ",\"all_scalar_F2_cochains_zero\":true,\"scope\":\"H1 detection by the twelve seed "
           "classes; NOT nonabelian geometric generation.\"}\n";
    cout << "PASS all " << records
         << " independently checked scalar-F2 deductions; every cochain vanishing on twelve seed "
            "classes is zero."
         << endl;
}
