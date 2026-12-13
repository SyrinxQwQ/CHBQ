// Weighted independent replay of a marked Todd--Coxeter certificate.
// A node c has a representative w_c.  Parent weights satisfy
// w_c = P_c w_parent(c); an edge weight satisfies w_c g = H(c,g) w_d.
// Uses the completed physical-frame110 comparison modulo T4; twelve
// actual involutory seeds, 34 arbitrary source arrows and local fold cells.
// Weights are free-group SLPs in the actual pencil nooses, never numerical target
// group elements.  Every closed weighted coincidence is a genuine H relator.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;

struct Words {
    struct Node {
        int a = 0, b = 0;
        uint64_t length = 0;
        int16_t first = 0, last = 0;
        uint8_t parity = 0, pad = 0;
    };
    vector<Node> nodes;
    unordered_map<uint64_t, int> index;
    int leaves;
    explicit Words(int k = 0) : leaves(k) {
        nodes.push_back({});
        for (int i = 1; i <= k; i++) {
            Node n;
            n.length = 1;
            n.first = n.last = i;
            n.parity = 1;
            nodes.push_back(n);
        }
        index.reserve(1000000);
    }
    int inverse(int x) const { return -x; }
    uint64_t length(int x) const { return nodes[abs(x)].length; }
    int parity(int x) const { return nodes[abs(x)].parity; }
    int first(int x) const { return x < 0 ? -nodes[-x].last : nodes[x].first; }
    int last(int x) const { return x < 0 ? -nodes[-x].first : nodes[x].last; }
    pair<int, int> children(int x) const {
        auto &n = nodes[abs(x)];
        return x < 0 ? make_pair(inverse(n.b), inverse(n.a)) : make_pair(n.a, n.b);
    }
    int raw(int a, int b) {
        if (!a)
            return b;
        if (!b)
            return a;
        if (a == inverse(b))
            return 0;
        pair<int, int> p = {a, b}, q = {inverse(b), inverse(a)};
        bool flip = q < p;
        if (flip)
            p = q;
        uint64_t key = (uint64_t(uint32_t(p.first)) << 32) | uint32_t(p.second);
        auto it = index.find(key);
        if (it != index.end())
            return flip ? inverse(it->second) : it->second;
        assert(nodes.size() < size_t(numeric_limits<int>::max()));
        Node n;
        n.a = p.first;
        n.b = p.second;
        n.length = min(uint64_t(1) << 60, length(n.a) + length(n.b));
        n.first = first(n.a);
        n.last = last(n.b);
        n.parity = parity(n.a) ^ parity(n.b);
        int id = nodes.size();
        nodes.push_back(n);
        index.emplace(key, id);
        return flip ? inverse(id) : id;
    }
    void expand(int x, vector<int> &out, uint64_t cap = 100000) const {
        vector<int> todo = {x};
        while (!todo.empty()) {
            int z = todo.back();
            todo.pop_back();
            if (!z)
                continue;
            if (abs(z) <= leaves) {
                if (!out.empty() && out.back() == -z)
                    out.pop_back();
                else
                    out.push_back(z);
                assert(out.size() <= cap);
            } else {
                auto [a, b] = children(z);
                todo.push_back(b);
                todo.push_back(a);
            }
        }
    }
    int build(const vector<int> &v, int lo, int hi) {
        if (lo == hi)
            return 0;
        if (hi == lo + 1)
            return v[lo];
        int mid = (lo + hi) / 2;
        return raw(build(v, lo, mid), build(v, mid, hi));
    }
    int cat(int a, int b) {
        if (!a)
            return b;
        if (!b)
            return a;
        if (a == inverse(b))
            return 0;
        if (length(a) + length(b) <= 64) {
            vector<int> v;
            expand(a, v);
            expand(b, v);
            return build(v, 0, v.size());
        }
        if (abs(a) > leaves) {
            auto [x, y] = children(a);
            if (y == inverse(b))
                return x;
            if (abs(b) > leaves) {
                auto [z, t] = children(b);
                if (y == inverse(z))
                    return cat(x, t);
            }
        }
        if (abs(b) > leaves) {
            auto [x, y] = children(b);
            if (a == inverse(x))
                return y;
        }
        return raw(a, b);
    }
};

struct WeightedReplay {
    bool min_root = false;
    int n, m, live = 0;
    vector<vector<int>> marks, rels;
    vector<uint8_t> special;
    vector<vector<pair<int, int>>> folds;
    vector<array<int, 80>> tab, weight;
    vector<int> parent, size, mark, pweight, seeds;
    vector<vector<int>> seedwords;
    struct Coincidence {
        int a, b, k;
    };
    deque<Coincidence> pending;
    unordered_set<string> allowed;
    Words W;
    uint64_t records = 0, apps = 0, defs = 0, merges = 0, cycles = 0, odd_cycles = 0,
             best_odd = uint64_t(1) << 60;
    ofstream relation_file, odd_file;
    string prefix;
    chrono::steady_clock::time_point started = chrono::steady_clock::now();
    int op(int g) const { return g < m ? g + m : g - m; }
    double seconds() const {
        return chrono::duration<double>(chrono::steady_clock::now() - started).count();
    }
    string key(const vector<int> &v) const {
        return string(reinterpret_cast<const char *>(v.data()), 4 * v.size());
    }
    pair<int, int> find(int c) {
        assert(c >= 0 && c < (int)parent.size());
        if (parent[c] == c)
            return {c, 0};
        auto [r, q] = find(parent[c]);
        pweight[c] = W.cat(pweight[c], q);
        parent[c] = r;
        return {r, pweight[c]};
    }
    int fresh(int label) {
        array<int, 80> a;
        a.fill(-1);
        array<int, 80> b;
        b.fill(0);
        int c = tab.size();
        tab.push_back(a);
        weight.push_back(b);
        parent.push_back(c);
        size.push_back(1);
        mark.push_back(label);
        pweight.push_back(0);
        live++;
        return c;
    }
    pair<int, int> edge(int c, int g) {
        auto [r, qc] = find(c);
        int d = tab[r][g];
        if (d < 0)
            return {-1, 0};
        auto [s, qd] = find(d);
        tab[r][g] = s;
        weight[r][g] = W.cat(weight[r][g], qd);
        return {s, W.cat(qc, weight[r][g])};
    }
    void cycle(int word) {
        if (!word)
            return;
        cycles++;
        int record[3] = {word, int(records & 0x7fffffff), 0};
        relation_file.write((char *)record, sizeof(record));
        if (W.parity(word)) {
            odd_cycles++;
            uint64_t len = W.length(word);
            if (len < best_odd) {
                best_odd = len;
                odd_file << "record " << records << " SLP " << word << " upper_length " << len
                         << "\n";
                if (len <= 200000) {
                    vector<int> v;
                    W.expand(word, v, 200000);
                    odd_file << "word";
                    for (int x : v)
                        odd_file << " " << x;
                    odd_file << "\n";
                    cout << "new odd relator record " << records << " length " << v.size()
                         << " SLP " << word << endl;
                } else
                    cout << "new odd relator record " << records << " SLP length bound " << len
                         << endl;
                odd_file.flush();
            }
        }
    }
    void queue(int a, int b, int k) {
        if (a == b) {
            cycle(k);
            return;
        }
        pending.push_back({a, b, k});
    }
    void link(int c, int g, int d, int h) {
        auto [a, qc] = find(c);
        auto [b, qd] = find(d);
        h = W.cat(W.inverse(qc), W.cat(h, qd));
        assert(marks[g][mark[a]] == mark[b]);
        auto [x, hx] = edge(a, g);
        if (x < 0) {
            tab[a][g] = b;
            weight[a][g] = h;
        } else
            queue(x, b, W.cat(W.inverse(hx), h));
        auto [y, hy] = edge(b, op(g));
        int ih = W.inverse(h);
        if (y < 0) {
            tab[b][op(g)] = a;
            weight[b][op(g)] = ih;
        } else
            queue(y, a, W.cat(W.inverse(hy), ih));
    }
    void close() {
        while (!pending.empty()) {
            auto t = pending.front();
            pending.pop_front();
            auto [a, qa] = find(t.a);
            auto [b, qb] = find(t.b);
            int k = W.cat(W.inverse(qa), W.cat(t.k, qb));
            if (a == b) {
                cycle(k);
                continue;
            }
            assert(mark[a] == mark[b]);
            // w_a = k w_b; keep the larger component's representative.
            if (min_root ? a > b : size[a] < size[b]) {
                swap(a, b);
                k = W.inverse(k);
            }
            int child_weight = W.inverse(k);
            auto oldtab = tab[b], oldweight = weight[b];
            parent[b] = a;
            pweight[b] = child_weight;
            size[a] += size[b];
            live--;
            merges++;
            for (int g = 0; g < 2 * m; g++)
                if (oldtab[g] >= 0)
                    link(a, g, oldtab[g], W.cat(W.inverse(child_weight), oldweight[g]));
        }
    }
    int order(int label, int g) const {
        g %= m;
        if (!special.empty() && special[g * n + label])
            return 1;
        return marks[g][label] == label ? 2 : 3;
    }
    explicit WeightedReplay(const string &file, const string &out, bool use_minimum = false)
        : min_root(use_minimum), prefix(out) {
        ifstream f(file, ios::binary);
        uint32_t nn, mm, nr;
        f.read((char *)&nn, 4);
        f.read((char *)&mm, 4);
        f.read((char *)&nr, 4);
        n = nn;
        m = mm;
        assert(m <= 40);
        marks.resize(2 * m, vector<int>(n));
        for (int g = 0; g < m; g++)
            f.read((char *)marks[g].data(), 4 * n);
        for (int g = 0; g < m; g++)
            for (int x = 0; x < n; x++)
                marks[op(g)][marks[g][x]] = x;
        for (unsigned j = 0; j < nr; j++) {
            uint32_t len;
            f.read((char *)&len, 4);
            vector<int> r(len);
            for (int &g : r) {
                int z;
                f.read((char *)&z, 4);
                g = z > 0 ? z - 1 : m - z - 1;
            }
            rels.push_back(r);
            for (int e = 0; e < 2; e++) {
                vector<int> s = r;
                if (e) {
                    reverse(s.begin(), s.end());
                    for (int &g : s)
                        g = op(g);
                }
                for (unsigned k = 0; k < len; k++) {
                    vector<int> v(s.begin() + k, s.end());
                    v.insert(v.end(), s.begin(), s.begin() + k);
                    allowed.insert(key(v));
                }
            }
        }
        assert(f.good());
        ifstream sf(file + ".special", ios::binary);
        if (sf) {
            special.resize(n * m);
            sf.read((char *)special.data(), special.size());
            assert(sf.good());
        }
        folds.resize(n);
        ifstream ff(file + ".foldpairs", ios::binary);
        assert(ff.good());
        uint32_t count;
        ff.read((char *)&count, 4);
        for (uint32_t i = 0; i < count; i++) {
            int x[3];
            ff.read((char *)x, 12);
            assert(ff.good());
            folds[x[0]].push_back({x[1], x[2]});
        }
        ifstream seedfile(file + ".seeds", ios::binary);
        assert(seedfile.good());
        seedfile.read((char *)&count, 4);
        seeds.resize(count);
        seedfile.read((char *)seeds.data(), 4 * count);
        assert(seedfile.good());
        for (int g : seeds) {
            assert(marks[g][0] == 0);
            seedwords.push_back({g});
        }
        W = Words(seeds.size());
        relation_file.open(prefix + ".event_relators", ios::binary);
        odd_file.open(prefix + ".odd_relators.txt");
        fresh(0);
        for (int i = 0; i < int(seeds.size()); i++)
            link(0, seeds[i], 0, i + 1);
        close();
    }
    bool valid(int c, const vector<int> &r) {
        if (r.empty())
            return false;
        int label = mark[find(c).first];
        if (all_of(r.begin(), r.end(), [&](int g) { return g == r[0]; }) &&
            r.size() == size_t(order(label, r[0])))
            return true;
        if (r.size() == 2) {
            for (auto [a, b] : folds[label]) {
                if ((r[0] == a && r[1] == op(b)) || (r[0] == b && r[1] == op(a)) ||
                    (r[0] == op(b) && r[1] == a) || (r[0] == op(a) && r[1] == b))
                    return true;
            }
        }
        return allowed.count(key(r));
    }
    void relator(int c, const vector<int> &r, int seed = -1) {
        if (seed < 0)
            assert(valid(c, r));
        else {
            assert(seed < int(seedwords.size()) && r == seedwords[seed]);
            assert(c == 0);
        }
        apps++;
        auto [croot, qc] = find(c);
        int expected = seed < 0 ? 0 : W.cat(W.inverse(qc), W.cat(seed + 1, qc));
        c = croot;
        int a = c, b = c, A = 0, B = expected, i = 0, j = r.size() - 1;
        for (; i <= j; i++) {
            auto [d, h] = edge(a, r[i]);
            if (d < 0)
                break;
            A = W.cat(A, h);
            a = d;
        }
        for (; j >= i; j--) {
            auto [d, h] = edge(b, op(r[j]));
            if (d < 0)
                break;
            B = W.cat(B, h);
            b = d;
        }
        assert(j - i <= 0);
        int h = W.cat(W.inverse(A), B);
        if (i > j)
            queue(a, b, h);
        else
            link(a, r[i], b, h);
        close();
    }
    void replay(const string &file, uint64_t limit) {
        ifstream f(file + ".tc_certificate", ios::binary);
        int header[3];
        f.read((char *)header, sizeof(header));
        assert(header[0] == n && header[1] == m && header[2] == (int)rels.size());
        bool finished = false;
        while (f) {
            int kind = -99;
            f.read((char *)&kind, 4);
            if (!f)
                break;
            records++;
            if (kind == 0) {
                int x[3];
                f.read((char *)x, sizeof(x));
                assert(x[2] == (int)tab.size());
                fresh(marks[x[1]][mark[find(x[0]).first]]);
                link(x[0], x[1], x[2], 0);
                close();
                defs++;
            } else if (kind == 1 || kind == 3) {
                int c, len;
                f.read((char *)&c, 4);
                f.read((char *)&len, 4);
                assert(len > 0 && len < 10000);
                vector<int> r(len);
                f.read((char *)r.data(), 4 * len);
                int seed = -1;
                if (kind == 3)
                    f.read((char *)&seed, 4);
                relator(c, r, seed);
            } else if (kind == 2) {
                int raw, claimed;
                f.read((char *)&raw, 4);
                f.read((char *)&claimed, 4);
                assert(raw == (int)tab.size() && claimed == live);
                finished = true;
                break;
            } else
                assert(false);
            assert(f.good());
            if (records % 100000 == 0)
                cout << "records " << records << " nodes " << W.nodes.size() << " cosets "
                     << tab.size() << " live " << live << " cycles " << cycles << " odd "
                     << odd_cycles << " seconds " << seconds() << endl;
            if (limit && records >= limit)
                break;
        }
        save(finished);
        if (!limit)
            assert(finished);
    }
    void save(bool complete) {
        relation_file.flush();
        odd_file.flush();
        ofstream slp(prefix + ".slp", ios::binary);
        uint64_t head[3] = {0x515750534c503032ULL, uint64_t(W.leaves), W.nodes.size()};
        slp.write((char *)head, sizeof(head));
        for (auto &x : W.nodes) {
            slp.write((char *)&x.a, 4);
            slp.write((char *)&x.b, 4);
            slp.write((char *)&x.length, 8);
            int pp = x.parity;
            slp.write((char *)&pp, 4);
        }
        slp.close();
        if (complete) {
            vector<int> by_mark(n, -1);
            for (int c = 0; c < (int)tab.size(); c++)
                if (find(c).first == c) {
                    assert(by_mark[mark[c]] < 0);
                    by_mark[mark[c]] = c;
                }
            assert(live == n &&
                   all_of(by_mark.begin(), by_mark.end(), [](int x) { return x >= 0; }));
            auto base = find(0);
            // w_0=1=q w_base.  The image of a loop based at mark zero is
            // therefore q * (product of stored edge weights) * q^{-1}.
            ofstream representatives(prefix + ".representatives", ios::binary);
            int representative_header[3] = {n, base.first, base.second};
            representatives.write((char *)representative_header, sizeof(representative_header));
            representatives.write((char *)by_mark.data(), 4 * by_mark.size());
            representatives.close();
            ofstream tablefile(prefix + ".weighted_edges", ios::binary);
            int h[3] = {n, 2 * m, (int)seeds.size()};
            tablefile.write((char *)h, sizeof(h));
            tablefile.write((char *)seeds.data(), 4 * seeds.size());
            for (int label = 0; label < n; label++) {
                int c = by_mark[label];
                for (int g = 0; g < 2 * m; g++) {
                    auto [d, w] = edge(c, g);
                    assert(d >= 0 && mark[d] == marks[g][label]);
                    tablefile.write((char *)&w, 4);
                }
            }
            // edge() above can hash-cons additional concatenations, so rewrite the
            // final SLP after the table normalization.
            tablefile.close();
            // This replay extracts certified edge rewrites only; generation is
            // independently certified by kondo_coset_replay.cpp.
            ofstream finalslp(prefix + ".slp", ios::binary);
            head[2] = W.nodes.size();
            finalslp.write((char *)head, sizeof(head));
            for (auto &x : W.nodes) {
                finalslp.write((char *)&x.a, 4);
                finalslp.write((char *)&x.b, 4);
                finalslp.write((char *)&x.length, 8);
                int pp = x.parity;
                finalslp.write((char *)&pp, 4);
            }
        }
        ofstream summary(prefix + ".summary.json");
        summary << "{\"complete\":" << (complete ? "true" : "false") << ",\"marks\":" << n
                << ",\"seed_count\":" << seeds.size() << ",\"records\":" << records
                << ",\"applications\":" << apps << ",\"definitions\":" << defs
                << ",\"raw_cosets\":" << tab.size() << ",\"live\":" << live
                << ",\"merges\":" << merges << ",\"SLP_nodes\":" << W.nodes.size()
                << ",\"event_relators\":" << cycles << ",\"odd_event_relators\":" << odd_cycles
                << ",\"best_odd_raw_length_bound\":" << best_odd << ",\"seconds\":" << seconds()
                << "}\n";
        cout << "saved complete " << complete << " SLP nodes " << W.nodes.size()
             << " best odd bound " << best_odd << " seconds " << seconds() << endl;
    }
};

int main(int argc, char **argv) {
    assert(argc >= 3 && argc <= 5);
    bool use_minimum = argc == 5 && string(argv[4]) == "min";
    WeightedReplay r(argv[1], argv[2], use_minimum);
    r.replay(argv[1], argc >= 4 ? stoull(argv[3]) : 0);
}
