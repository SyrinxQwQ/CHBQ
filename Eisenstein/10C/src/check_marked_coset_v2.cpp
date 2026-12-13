// Independent proof replay. No relator search, Todd--Coxeter enumeration,
// target group representation, or target-mark identifications are used.
// The prover supplies only fresh edge definitions and applications of actual
// defining relators with at most one unfilled edge.  All forced equivalences
// are independently recomputed, eagerly, with union by size.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>
using namespace std;

struct Checker {
    int n, m;
    vector<vector<int>> marks, base_relators;
    vector<uint8_t> special;
    vector<array<int, 32>> table;
    vector<int> parent, size, mark;
    deque<pair<int, int>> pending;
    set<vector<int>> allowed;
    uint64_t applications = 0, definitions = 0, coincidences = 0, records = 0;
    int live = 0;
    int op(int x) const { return x < m ? x + m : x - m; }
    int root(int x) {
        assert(x >= 0 && x < (int)parent.size());
        int y = x;
        while (parent[y] != y)
            y = parent[y];
        while (parent[x] != x) {
            int z = parent[x];
            parent[x] = y;
            x = z;
        }
        return y;
    }
    int get(int c, int g) {
        assert(g >= 0 && g < 2 * m);
        c = root(c);
        int x = table[c][g];
        return x < 0 ? -1 : root(x);
    }
    int fresh(int label) {
        array<int, 32> a;
        a.fill(-1);
        int x = table.size();
        table.push_back(a);
        parent.push_back(x);
        size.push_back(1);
        mark.push_back(label);
        live++;
        return x;
    }
    vector<int> canonical(const vector<int> &r) const {
        vector<int> best;
        for (int e = 0; e < 2; e++) {
            vector<int> s = r;
            if (e) {
                reverse(s.begin(), s.end());
                for (int &g : s)
                    g = op(g);
            }
            for (size_t k = 0; k < s.size(); k++) {
                vector<int> t(s.begin() + k, s.end());
                t.insert(t.end(), s.begin(), s.begin() + k);
                if (best.empty() || t < best)
                    best = move(t);
            }
        }
        return best;
    }
    void link(int c, int g, int d) {
        c = root(c);
        d = root(d);
        assert(marks[g][mark[c]] == mark[d]);
        int old = get(c, g);
        if (old < 0)
            table[c][g] = d;
        else if (old != d)
            pending.push_back({old, d});
        old = get(d, op(g));
        if (old < 0)
            table[d][op(g)] = c;
        else if (old != c)
            pending.push_back({old, c});
    }
    void close() {
        while (!pending.empty()) {
            auto [a, b] = pending.front();
            pending.pop_front();
            a = root(a);
            b = root(b);
            if (a == b)
                continue;
            assert(mark[a] == mark[b]);
            if (size[a] < size[b])
                swap(a, b);
            auto row = table[b];
            parent[b] = a;
            size[a] += size[b];
            live--;
            coincidences++;
            for (int g = 0; g < 2 * m; g++)
                if (row[g] >= 0)
                    link(a, g, root(row[g]));
        }
    }
    int order(int label, int g) const {
        g %= m;
        if (!special.empty() && special[g * n + label])
            return 1;
        return marks[g][label] == label ? 2 : 3;
    }
    explicit Checker(string file) {
        ifstream f(file, ios::binary);
        uint32_t nn, mm, nr;
        f.read((char *)&nn, 4);
        f.read((char *)&mm, 4);
        f.read((char *)&nr, 4);
        n = nn;
        m = mm;
        assert(m <= 16);
        marks.resize(2 * m, vector<int>(n));
        for (int g = 0; g < m; g++)
            f.read((char *)marks[g].data(), 4 * n);
        for (int g = 0; g < m; g++) {
            vector<int> seen(n, 0);
            for (int i = 0; i < n; i++) {
                assert(marks[g][i] >= 0 && marks[g][i] < n);
                assert(++seen[marks[g][i]] == 1);
                marks[op(g)][marks[g][i]] = i;
            }
            for (int i = 0; i < n; i++)
                assert(marks[g][marks[g][marks[g][i]]] == i);
        }
        for (int i = 0; i < (int)nr; i++) {
            uint32_t length;
            f.read((char *)&length, 4);
            vector<int> r(length);
            for (int &g : r) {
                int x;
                f.read((char *)&x, 4);
                g = x > 0 ? x - 1 : m - x - 1;
            }
            allowed.insert(canonical(r));
            base_relators.push_back(r);
        }
        assert(f.good());
        ifstream s(file + ".special", ios::binary);
        if (s) {
            special.resize(n * m);
            s.read((char *)special.data(), special.size());
            assert(s.good());
            for (int g = 0; g < m; g++)
                for (int i = 0; i < n; i++) {
                    assert(special[g * n + i] <= 1);
                    if (special[g * n + i])
                        assert(marks[g][i] == i);
                }
        }
        fresh(0);
        for (int g = 0; g < m; g++)
            if (marks[g][0] == 0)
                link(0, g, 0);
        close();
    }
    bool valid(int c, const vector<int> &r) {
        if (r.empty())
            return false;
        if (all_of(r.begin(), r.end(), [&](int x) { return x == r[0]; }) &&
            r.size() == (size_t)order(mark[root(c)], r[0]))
            return true;
        return allowed.count(canonical(r));
    }
    void relator(int c, const vector<int> &r) {
        assert(valid(c, r));
        applications++;
        c = root(c);
        int a = c, b = c, first = 0, last = r.size() - 1;
        while (first <= last) {
            int d = get(a, r[first]);
            if (d < 0)
                break;
            a = d;
            first++;
        }
        while (last >= first) {
            int d = get(b, op(r[last]));
            if (d < 0)
                break;
            b = d;
            last--;
        }
        assert(last - first <= 0); // This is the entire independently checked rule.
        if (first > last) {
            if (a != b)
                pending.push_back({a, b});
        } else
            link(a, r[first], b);
        close();
    }
    void replay(string file) {
        ifstream f(file + ".tc_certificate", ios::binary);
        int h[3];
        f.read((char *)h, sizeof(h));
        assert(h[0] == n && h[1] == m && h[2] == (int)base_relators.size());
        bool finished = false;
        while (f) {
            int kind = -99;
            f.read((char *)&kind, 4);
            if (!f)
                break;
            records++;
            if (kind == 0) {
                int rec[3];
                f.read((char *)rec, sizeof(rec));
                int c = rec[0], g = rec[1], d = rec[2];
                assert(d == (int)table.size());
                fresh(marks[g][mark[root(c)]]);
                link(c, g, d);
                close();
                definitions++;
            } else if (kind == 1) {
                int c, len;
                f.read((char *)&c, 4);
                f.read((char *)&len, 4);
                assert(len > 0 && len < 10000);
                vector<int> r(len);
                f.read((char *)r.data(), 4 * len);
                relator(c, r);
            } else if (kind == 2) {
                int raw, claimed;
                f.read((char *)&raw, 4);
                f.read((char *)&claimed, 4);
                assert(raw == (int)table.size() && claimed == live);
                finished = true;
                break;
            } else
                assert(false);
            assert(f.good());
        }
        assert(finished);
        int extra;
        f.read((char *)&extra, 4);
        assert(!f);
    }
    void verify() {
        vector<int> frequency(n, 0);
        for (int c = 0; c < (int)table.size(); c++)
            if (root(c) == c) {
                frequency[mark[c]]++;
                for (int g = 0; g < 2 * m; g++) {
                    int d = get(c, g);
                    assert(d >= 0 && get(d, op(g)) == c && marks[g][mark[c]] == mark[d]);
                }
                for (auto &r : base_relators) {
                    int d = c;
                    for (int g : r)
                        d = get(d, g);
                    assert(d == c);
                }
                for (int g = 0; g < m; g++) {
                    int d = c;
                    for (int j = 0; j < order(mark[c], g); j++)
                        d = get(d, g);
                    assert(d == c);
                }
            }
        assert(
            all_of(frequency.begin(), frequency.end(), [&](int x) { return x == frequency[0]; }));
        cout << "{\"verified\":true,\"marks\":" << n << ",\"index\":" << frequency[0]
             << ",\"raw_cosets\":" << table.size() << ",\"live_cosets\":" << live
             << ",\"edge_definitions\":" << definitions
             << ",\"relator_applications\":" << applications
             << ",\"independent_unions\":" << coincidences << ",\"records\":" << records << "}"
             << endl;
    }
};
int main(int argc, char **argv) {
    assert(argc == 2);
    Checker c(argv[1]);
    c.replay(argv[1]);
    c.verify();
}
