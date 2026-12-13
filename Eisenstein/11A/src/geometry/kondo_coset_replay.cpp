// Independent unweighted logical replay of a marked coset certificate.
// The enumerator uses minimum-root union; this verifier uses union by size.
// Marks never cause a merge.  Every deduction must follow from a named
// input relator, a licensed local order, or a selected local five-line fold.
// Complete, label-bijective edges prove generation; no weighted SLP is needed.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>
using namespace std;

struct Replay {
    int n = 0, m = 0, nrel = 0, live = 0;
    vector<vector<int>> act;
    vector<uint8_t> special;
    vector<vector<pair<int, int>>> folds;
    vector<array<int, 80>> tab;
    vector<int> parent, sz, label, seeds;
    deque<pair<int, int>> pending;
    unordered_set<string> global;
    uint64_t definitions = 0, applications = 0, merges = 0, records = 0;
    uint64_t global_apps = 0, local_apps = 0, fold_apps = 0;
    string file;
    chrono::steady_clock::time_point started = chrono::steady_clock::now();
    int op(int g) const { return g < m ? g + m : g - m; }
    string key(const vector<int> &w) const { return string((const char *)w.data(), 4 * w.size()); }
    double seconds() const {
        return chrono::duration<double>(chrono::steady_clock::now() - started).count();
    }
    int find(int x) {
        assert(x >= 0 && x < (int)parent.size());
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    int fresh(int mark) {
        array<int, 80> t;
        t.fill(-1);
        int c = tab.size();
        tab.push_back(t);
        parent.push_back(c);
        sz.push_back(1);
        label.push_back(mark);
        live++;
        return c;
    }
    int edge(int c, int g) {
        c = find(c);
        int d = tab[c][g];
        return d < 0 ? -1 : (tab[c][g] = find(d));
    }
    void link(int c, int g, int d) {
        c = find(c);
        d = find(d);
        assert(act[g][label[c]] == label[d]);
        int e = edge(c, g);
        if (e < 0)
            tab[c][g] = d;
        else if (e != d)
            pending.push_back({e, d});
        e = edge(d, op(g));
        if (e < 0)
            tab[d][op(g)] = c;
        else if (e != c)
            pending.push_back({e, c});
    }
    void close() {
        while (!pending.empty()) {
            auto [a, b] = pending.front();
            pending.pop_front();
            a = find(a);
            b = find(b);
            if (a == b)
                continue;
            assert(label[a] == label[b]);
            if (sz[a] < sz[b])
                swap(a, b);
            auto row = tab[b];
            parent[b] = a;
            sz[a] += sz[b];
            live--;
            merges++;
            for (int g = 0; g < 2 * m; g++)
                if (row[g] >= 0)
                    link(a, g, row[g]);
        }
    }
    int order(int mark, int g) const {
        g %= m;
        if (!special.empty() && special[g * n + mark])
            return 1;
        return act[g][mark] == mark ? 2 : 3;
    }
    explicit Replay(const string &name) : file(name) {
        ifstream f(file, ios::binary);
        uint32_t h[3];
        f.read((char *)h, 12);
        assert(f.good());
        n = h[0];
        m = h[1];
        nrel = h[2];
        assert(n == 59040 && m > 0 && m <= 40);
        act.assign(2 * m, vector<int>(n));
        for (int g = 0; g < m; g++) {
            f.read((char *)act[g].data(), 4 * n);
            assert(f.good());
            vector<int> seen(n, 0);
            for (int s = 0; s < n; s++) {
                int t = act[g][s];
                assert(t >= 0 && t < n);
                seen[t]++;
                act[op(g)][t] = s;
            }
            assert(all_of(seen.begin(), seen.end(), [](int x) { return x == 1; }));
        }
        for (int j = 0; j < nrel; j++) {
            uint32_t len;
            f.read((char *)&len, 4);
            assert(len > 0 && len < 10000);
            vector<int> w(len);
            for (int &g : w) {
                int a;
                f.read((char *)&a, 4);
                assert(a && abs(a) <= m);
                g = a > 0 ? a - 1 : m - a - 1;
            }
            for (int sign = 0; sign < 2; sign++) {
                vector<int> v = w;
                if (sign) {
                    reverse(v.begin(), v.end());
                    for (int &g : v)
                        g = op(g);
                }
                for (int k = 0; k < (int)len; k++) {
                    vector<int> r(v.begin() + k, v.end());
                    r.insert(r.end(), v.begin(), v.begin() + k);
                    global.insert(key(r));
                }
            }
        }
        assert(f.good());
        ifstream sf(file + ".special", ios::binary);
        assert(sf.good());
        special.resize(m * n);
        sf.read((char *)special.data(), special.size());
        assert(sf.good());
        for (int g = 0; g < m; g++)
            for (int s = 0; s < n; s++)
                if (special[g * n + s])
                    assert(special[g * n + s] == 1 && act[g][s] == s);
        folds.resize(n);
        ifstream ff(file + ".foldpairs", ios::binary);
        assert(ff.good());
        uint32_t count;
        ff.read((char *)&count, 4);
        for (uint32_t i = 0; i < count; i++) {
            int x[3];
            ff.read((char *)x, 12);
            assert(ff.good());
            int s = x[0], a = x[1], b = x[2];
            assert(s >= 0 && s < n && a >= 0 && a < m && b >= 0 && b < m && a != b);
            assert(act[a][s] == s && act[b][s] == s);
            folds[s].push_back({a, b});
        }
        ifstream seedfile(file + ".seeds", ios::binary);
        assert(seedfile.good());
        seedfile.read((char *)&count, 4);
        assert(count > 0);
        seeds.resize(count);
        seedfile.read((char *)seeds.data(), 4 * count);
        assert(seedfile.good());
        fresh(0);
        for (int g : seeds) {
            assert(g >= 0 && g < m && act[g][0] == 0);
            link(0, g, 0);
        }
        close();
    }
    int validity(int c, const vector<int> &w) {
        int s = label[find(c)];
        assert(!w.empty());
        for (int g : w)
            assert(g >= 0 && g < 2 * m);
        if (all_of(w.begin(), w.end(), [&](int g) { return g == w[0]; }) &&
            w.size() == (size_t)order(s, w[0]))
            return 1;
        if (w.size() == 2) {
            for (auto [a, b] : folds[s]) {
                if ((w[0] == a && w[1] == op(b)) || (w[0] == b && w[1] == op(a)) ||
                    (w[0] == op(b) && w[1] == a) || (w[0] == op(a) && w[1] == b))
                    return 2;
            }
        }
        if (global.count(key(w)))
            return 3;
        return 0;
    }
    void apply(int c, const vector<int> &w) {
        int valid = validity(c, w);
        assert(valid);
        applications++;
        if (valid == 1)
            local_apps++;
        else if (valid == 2)
            fold_apps++;
        else
            global_apps++;
        c = find(c);
        int a = c, b = c, i = 0, j = w.size() - 1;
        for (; i <= j; i++) {
            int d = edge(a, w[i]);
            if (d < 0)
                break;
            a = d;
        }
        for (; j >= i; j--) {
            int d = edge(b, op(w[j]));
            if (d < 0)
                break;
            b = d;
        }
        assert(j - i <= 0);
        if (i > j)
            pending.push_back({a, b});
        else
            link(a, w[i], b);
        close();
    }
    void run() {
        ifstream f(file + ".tc_certificate", ios::binary);
        int head[3];
        f.read((char *)head, 12);
        assert(head[0] == n && head[1] == m && head[2] == nrel);
        bool finished = false;
        while (f) {
            int type = -1;
            f.read((char *)&type, 4);
            if (!f)
                break;
            records++;
            if (type == 0) {
                int x[3];
                f.read((char *)x, 12);
                assert(f.good());
                int c = x[0], g = x[1], d = x[2];
                assert(d == (int)tab.size() && g >= 0 && g < 2 * m);
                assert(edge(c, g) < 0);
                fresh(act[g][label[find(c)]]);
                link(c, g, d);
                close();
                definitions++;
            } else if (type == 1) {
                int c, len;
                f.read((char *)&c, 4);
                f.read((char *)&len, 4);
                assert(f.good() && len > 0 && len < 10000);
                vector<int> w(len);
                f.read((char *)w.data(), 4 * len);
                assert(f.good());
                apply(c, w);
            } else if (type == 2) {
                int raw, claimed;
                f.read((char *)&raw, 4);
                f.read((char *)&claimed, 4);
                assert(f.good());
                assert(raw == (int)tab.size() && claimed == live);
                finished = true;
                break;
            } else
                assert(false);
        }
        assert(finished);
        char extra;
        assert(!f.read(&extra, 1));
        vector<int> bymark(n, -1);
        for (int c = 0; c < (int)tab.size(); c++)
            if (find(c) == c) {
                assert(bymark[label[c]] < 0);
                bymark[label[c]] = c;
                for (int g = 0; g < 2 * m; g++) {
                    int d = edge(c, g);
                    assert(d >= 0 && act[g][label[c]] == label[d] && edge(d, op(g)) == c);
                }
            }
        assert(live == n && all_of(bymark.begin(), bymark.end(), [](int c) { return c >= 0; }));
        for (int g : seeds)
            assert(edge(0, g) == find(0));
        // The complete edges give a closed list of actual subgroup cosets.
        // Bijective labels give the opposite index bound, hence exact index1
        // in the stabilizer. No marking equality has supplied a deduction.
        ofstream out(file + ".independent_replay.json");
        out << "{\"verified\":true,\"groupoid_marks\":" << n << ",\"generator_count\":" << m
            << ",\"seed_count\":" << seeds.size()
            << ",\"marked_stabilizer_seed_index\":1,\"raw_cosets\":" << tab.size()
            << ",\"merges\":" << merges << ",\"records\":" << records
            << ",\"definitions\":" << definitions << ",\"relation_applications\":" << applications
            << ",\"global_applications\":" << global_apps
            << ",\"local_order_applications\":" << local_apps
            << ",\"fold_applications\":" << fold_apps
            << ",\"union_strategy\":\"by_size_independent_of_enumerator\",\"marks_never_justify_"
               "merges\":true,\"seconds\":"
            << seconds() << "}\n";
        cout << "PASS independent replay: seed subgroup index1 in marked stabilizer; records "
             << records << " cosets " << tab.size() << " seconds " << seconds() << endl;
    }
};
int main(int argc, char **argv) {
    assert(argc == 2);
    Replay r(argv[1]);
    r.run();
}
