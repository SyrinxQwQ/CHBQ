// Central-defect provenance for the weighted marked TC proof.
// The ordinary H words use exactly the same free-product-of-C2 SLP code.
// Independently, each edge carries an XOR circuit in ORIGINAL2-cell defects.
// This is valid for any central extension with exponent-two kernel.
#define main weighted_replay_original_main
#include "weighted_marked_replay_v2.cpp"
#undef main
#include <map>
#include <sstream>

struct XorCircuit {
    int add(int a, int b) const {
        assert(a >= 0 && a < 4 && b >= 0 && b < 4);
        return a ^ b;
    }
};

struct TwoCellReplay {
    struct Pot {
        int root, word, defect;
    };
    struct Edge {
        int target, word, defect;
    };
    struct Coin {
        int a, b, word, defect;
    };
    struct Descriptor {
        int rel;
        vector<int> back;
    };
    struct Cell {
        int kind, mark, first_record, source_root;
        vector<int> back;
    };
    struct Found {
        int word, event, record, defect;
    };
    int n, m, live = 0;
    vector<vector<int>> marks, rels;
    vector<uint8_t> special;
    vector<array<int, 32>> tab, weight, error;
    vector<int> parent, size, mark, pweight, perror, def_parent, def_generator, seeds;
    deque<Coin> pending;
    unordered_map<string, vector<Descriptor>> allowed;
    unordered_map<uint64_t, int> cell_index;
    vector<Cell> cells;
    unordered_set<int> selected;
    map<int, Found> found;
    vector<uint8_t> geo, seen_value;
    ofstream event_file;
    string reference;
    uint64_t empty_cycles = 0, empty_nonzero = 0, repeated_events = 0, conflicting_events = 0;
    array<uint64_t, 4> event_hist{};
    vector<array<int, 4>> conflicts;
    Words W;
    XorCircuit X;
    uint64_t records = 0, events = 0, apps = 0, merges = 0;
    string input, prefix;
    chrono::steady_clock::time_point start = chrono::steady_clock::now();
    int op(int g) const { return g < m ? g + m : g - m; }
    string key(const vector<int> &v) const { return string((const char *)v.data(), 4 * v.size()); }
    double seconds() const {
        return chrono::duration<double>(chrono::steady_clock::now() - start).count();
    }
    Pot find(int c) {
        if (parent[c] == c)
            return {c, 0, 0};
        auto q = find(parent[c]);
        pweight[c] = W.cat(pweight[c], q.word);
        perror[c] = X.add(perror[c], q.defect);
        parent[c] = q.root;
        return {q.root, pweight[c], perror[c]};
    }
    int fresh(int label, int dp = -1, int dg = -1) {
        array<int, 32> a;
        a.fill(-1);
        array<int, 32> z;
        z.fill(0);
        int c = tab.size();
        tab.push_back(a);
        weight.push_back(z);
        error.push_back(z);
        parent.push_back(c);
        size.push_back(1);
        mark.push_back(label);
        pweight.push_back(0);
        perror.push_back(0);
        def_parent.push_back(dp);
        def_generator.push_back(dg);
        live++;
        return c;
    }
    Edge edge(int c, int g) {
        auto p = find(c);
        int d = tab[p.root][g];
        if (d < 0)
            return {-1, 0, 0};
        auto q = find(d);
        tab[p.root][g] = q.root;
        weight[p.root][g] = W.cat(weight[p.root][g], q.word);
        error[p.root][g] = X.add(error[p.root][g], q.defect);
        return {q.root, W.cat(p.word, weight[p.root][g]), X.add(p.defect, error[p.root][g])};
    }
    void cycle(int w, int d) {
        assert(d >= 0 && d < 4);
        if (!w) {
            empty_cycles++;
            if (d) {
                empty_nonzero++;
                if (conflicts.size() < 32)
                    conflicts.push_back({0, int(records), 0, d});
            }
            return;
        }
        int event = events++;
        event_hist[d]++;
        int record[3] = {w, int(records), d};
        event_file.write((char *)record, 12);
        if (seen_value.size() <= size_t(abs(w)))
            seen_value.resize(size_t(abs(w)) + 1, 255);
        auto &old = seen_value[abs(w)];
        if (old == 255)
            old = d;
        else {
            repeated_events++;
            if (old != d) {
                conflicting_events++;
                if (conflicts.size() < 32)
                    conflicts.push_back({w, int(records), old, d});
            }
        }
    }

    void queue(int a, int b, int w, int d) {
        if (a == b)
            cycle(w, d);
        else
            pending.push_back({a, b, w, d});
    }
    void link(int c, int g, int d, int h, int e) {
        auto p = find(c), q = find(d);
        int a = p.root, b = q.root;
        h = W.cat(W.inverse(p.word), W.cat(h, q.word));
        e = X.add(p.defect, X.add(e, q.defect));
        assert(marks[g][mark[a]] == mark[b]);
        auto x = edge(a, g);
        if (x.target < 0) {
            tab[a][g] = b;
            weight[a][g] = h;
            error[a][g] = e;
        } else
            queue(x.target, b, W.cat(W.inverse(x.word), h), X.add(x.defect, e));
        auto y = edge(b, op(g));
        int ih = W.inverse(h);
        if (y.target < 0) {
            tab[b][op(g)] = a;
            weight[b][op(g)] = ih;
            error[b][op(g)] = e;
        } else
            queue(y.target, a, W.cat(W.inverse(y.word), ih), X.add(y.defect, e));
    }
    void close() {
        while (!pending.empty()) {
            auto t = pending.front();
            pending.pop_front();
            auto p = find(t.a), q = find(t.b);
            int a = p.root, b = q.root;
            int w = W.cat(W.inverse(p.word), W.cat(t.word, q.word)),
                d = X.add(p.defect, X.add(t.defect, q.defect));
            if (a == b) {
                cycle(w, d);
                continue;
            }
            assert(mark[a] == mark[b]);
            if (size[a] < size[b]) {
                swap(a, b);
                w = W.inverse(w);
            }
            int child = W.inverse(w);
            auto ot = tab[b], ow = weight[b], oe = error[b];
            parent[b] = a;
            pweight[b] = child;
            perror[b] = d;
            size[a] += size[b];
            live--;
            merges++;
            for (int g = 0; g < 2 * m; g++)
                if (ot[g] >= 0)
                    link(a, g, ot[g], W.cat(W.inverse(child), ow[g]), X.add(d, oe[g]));
        }
    }
    int order(int label, int g) const {
        g %= m;
        if (!special.empty() && special[g * n + label])
            return 1;
        return marks[g][label] == label ? 2 : 3;
    }
    int cell(int source, const vector<int> &r) {
        int label = mark[source], kind = -1, bestmark = -1;
        vector<int> back;
        if (all_of(r.begin(), r.end(), [&](int g) { return g == r[0]; }) &&
            r.size() == size_t(order(label, r[0]))) {
            int g = r[0] % m, k = r.size();
            kind = rels.size() + 3 * g + k - 1;
            bestmark = label;
            if (k == 3) {
                int cur = label;
                vector<int> path;
                for (int t = 1; t < 3; t++) {
                    cur = marks[g][cur];
                    path.push_back(g);
                    if (cur < bestmark) {
                        bestmark = cur;
                        back = path;
                    }
                }
            }
        } else {
            auto it = allowed.find(key(r));
            assert(it != allowed.end());
            for (auto &desc : it->second) {
                int x = label;
                for (int g : desc.back)
                    x = marks[g][x];
                if (kind < 0 || make_pair(desc.rel, x) < make_pair(kind, bestmark)) {
                    kind = desc.rel;
                    bestmark = x;
                    back = desc.back;
                }
            }
        }
        uint64_t k = uint64_t(kind) * n + bestmark;
        auto it = cell_index.find(k);
        if (it != cell_index.end()) {
            assert(geo[k] < 4);
            return geo[k];
        }
        int i = cells.size();
        cells.push_back({kind, bestmark, int(records), source, back});
        cell_index[k] = i;
        assert(geo[k] < 4);
        return geo[k];
    }
    void relator(int c, const vector<int> &r) {
        apps++;
        c = find(c).root;
        int leaf = cell(c, r);
        int a = c, b = c, A = 0, B = 0, EA = 0, EB = 0, i = 0, j = r.size() - 1;
        for (; i <= j; i++) {
            auto z = edge(a, r[i]);
            if (z.target < 0)
                break;
            A = W.cat(A, z.word);
            EA = X.add(EA, z.defect);
            a = z.target;
        }
        for (; j >= i; j--) {
            auto z = edge(b, op(r[j]));
            if (z.target < 0)
                break;
            B = W.cat(B, z.word);
            EB = X.add(EB, z.defect);
            b = z.target;
        }
        assert(j - i <= 0);
        int h = W.cat(W.inverse(A), B), e = X.add(X.add(EA, EB), leaf);
        if (i > j)
            queue(a, b, h, e);
        else
            link(a, r[i], b, h, e);
        close();
    }
    explicit TwoCellReplay(string file, string out, string geometry, string ref)
        : input(file), prefix(out), reference(ref) {
        event_file.open(prefix + ".events.bin", ios::binary);
        ifstream gt(geometry, ios::binary);
        uint64_t gh[4];
        gt.read((char *)gh, 32);
        assert(gt && gh[0] == 0x5147454f434f4348ULL && gh[1] == 296 && gh[2] == 177144 &&
               gh[3] == 2);
        geo.resize(gh[1] * gh[2]);
        gt.read((char *)geo.data(), geo.size());
        assert(gt);

        ifstream f(file, ios::binary);
        uint32_t nh, mh, nr;
        f.read((char *)&nh, 4);
        f.read((char *)&mh, 4);
        f.read((char *)&nr, 4);
        n = nh;
        m = mh;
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
            for (int inv = 0; inv < 2; inv++) {
                vector<int> s = r;
                if (inv) {
                    reverse(s.begin(), s.end());
                    for (int &g : s)
                        g = op(g);
                }
                for (unsigned k = 0; k < len; k++) {
                    vector<int> v(s.begin() + k, s.end());
                    v.insert(v.end(), s.begin(), s.begin() + k);
                    vector<int> back(s.begin(), s.begin() + k);
                    reverse(back.begin(), back.end());
                    for (int &g : back)
                        g = op(g);
                    allowed[key(v)].push_back({int(j), back});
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
        for (int g = 0; g < m; g++)
            if (marks[g][0] == 0)
                seeds.push_back(g);
        W = Words(seeds.size());
        fresh(0);
        for (int i = 0; i < int(seeds.size()); i++)
            link(0, seeds[i], 0, i + 1, 0);
        close();
    }
    void replay() {
        ifstream f(input + ".tc_certificate", ios::binary);
        int h[3];
        f.read((char *)h, 12);
        assert(h[0] == n && h[1] == m && h[2] == int(rels.size()));
        bool done = false;
        while (f) {
            int kind;
            f.read((char *)&kind, 4);
            if (!f)
                break;
            records++;
            if (kind == 0) {
                int z[3];
                f.read((char *)z, 12);
                assert(z[2] == int(tab.size()));
                fresh(marks[z[1]][mark[find(z[0]).root]], z[0], z[1]);
                link(z[0], z[1], z[2], 0, 0);
                close();
            } else if (kind == 1) {
                int c, len;
                f.read((char *)&c, 4);
                f.read((char *)&len, 4);
                vector<int> r(len);
                f.read((char *)r.data(), 4 * len);
                relator(c, r);
            } else if (kind == 2) {
                int raw, claimed;
                f.read((char *)&raw, 4);
                f.read((char *)&claimed, 4);
                assert(raw == int(tab.size()) && claimed == live);
                done = true;
                break;
            } else
                assert(false);
            if (records % 500000 == 0)
                cout << "records " << records << " W nodes " << W.nodes.size() << " cells "
                     << cells.size() << " seconds " << seconds() << endl;
        }
        assert(done && live == n);
        save();
    }
    vector<int> representative(int c) const {
        vector<int> w;
        for (; def_parent[c] >= 0; c = def_parent[c])
            w.push_back(def_generator[c]);
        reverse(w.begin(), w.end());
        return w;
    }
    void json_word(ostream &o, const vector<int> &w) const {
        o << "[";
        for (size_t i = 0; i < w.size(); i++) {
            if (i)
                o << ",";
            int g = w[i];
            o << (g < m ? g + 1 : -(g - m + 1));
        }
        o << "]";
    }
    void save() {
        event_file.close();
        vector<int> by_mark(n, -1);
        for (int c = 0; c < int(tab.size()); c++)
            if (find(c).root == c) {
                assert(by_mark[mark[c]] < 0);
                by_mark[mark[c]] = c;
            }
        assert(live == n && all_of(by_mark.begin(), by_mark.end(), [](int x) { return x >= 0; }));
        auto base = find(0);
        ifstream original_edges(reference + ".weighted_edges", ios::binary);
        int eh[3];
        original_edges.read((char *)eh, 12);
        assert(eh[0] == n && eh[1] == 2 * m && eh[2] == int(seeds.size()));
        vector<int> oseeds(seeds.size());
        original_edges.read((char *)oseeds.data(), 4 * oseeds.size());
        assert(oseeds == seeds);
        ofstream ew(prefix + ".edge_corrections.bin", ios::binary);
        uint64_t wh[4] = {0x5147454f45444745ULL, uint64_t(n), uint64_t(2 * m),
                          uint64_t(base.defect)};
        ew.write((char *)wh, 32);
        array<uint64_t, 4> edge_hist{};
        for (int label = 0; label < n; label++) {
            int c = by_mark[label];
            for (int g = 0; g < 2 * m; g++) {
                auto e = edge(c, g);
                assert(e.target >= 0 && mark[e.target] == marks[g][label]);
                int expected;
                original_edges.read((char *)&expected, 4);
                assert(expected == e.word);
                uint8_t value = e.defect;
                ew.write((char *)&value, 1);
                edge_hist[value]++;
            }
        }
        ew.close();
        assert(original_edges.good());
        ifstream sf(reference + ".slp", ios::binary);
        uint64_t sh[3];
        sf.read((char *)sh, 24);
        assert(sh[0] == 0x515750534c503032ULL && sh[1] == uint64_t(W.leaves) &&
               sh[2] == W.nodes.size());
        for (auto &node : W.nodes) {
            int a, b, parity;
            uint64_t length;
            sf.read((char *)&a, 4);
            sf.read((char *)&b, 4);
            sf.read((char *)&length, 8);
            sf.read((char *)&parity, 4);
            assert(a == node.a && b == node.b && length == node.length && parity == node.parity);
        }
        assert(sf.good());
        ifstream of(reference + ".event_relators", ios::binary),
            ef(prefix + ".events.bin", ios::binary);
        for (uint64_t j = 0; j < events; j++) {
            int a[3], b[3];
            of.read((char *)a, 12);
            ef.read((char *)b, 12);
            assert(of && ef && a[0] == b[0] && a[1] == b[1]);
        }
        char extra;
        assert(!of.read(&extra, 1) && !ef.read(&extra, 1));
        seen_value.resize(W.nodes.size(), 255);
        ofstream sv(prefix + ".event_values.bin", ios::binary);
        sv.write((char *)seen_value.data(), seen_value.size());
        sv.close();
        ofstream out(prefix + ".json");
        out << "{\"records\":" << records << ",\"events\":" << events
            << ",\"raw_cosets\":" << tab.size() << ",\"live\":" << live << ",\"merges\":" << merges
            << ",\"original_cells_seen\":" << cells.size() << ",\"SLP_nodes\":" << W.nodes.size()
            << ",\"empty_cycles\":" << empty_cycles << ",\"empty_nonzero_cycles\":" << empty_nonzero
            << ",\"repeated_events\":" << repeated_events
            << ",\"conflicting_event_values\":" << conflicting_events
            << ",\"all_event_words_and_records_match\":true,\"all_final_edge_SLPs_match\":true,"
               "\"all_final_SLP_nodes_match\":true,\"base_conjugator_word\":"
            << base.word << ",\"base_conjugator_defect\":" << base.defect
            << ",\"event_histogram\":[";
        for (int j = 0; j < 4; j++) {
            if (j)
                out << ",";
            out << event_hist[j];
        }
        out << "],\"edge_histogram\":[";
        for (int j = 0; j < 4; j++) {
            if (j)
                out << ",";
            out << edge_hist[j];
        }
        out << "],\"conflicts\":[";
        for (size_t i = 0; i < conflicts.size(); i++) {
            if (i)
                out << ",";
            out << "[";
            for (int j = 0; j < 4; j++) {
                if (j)
                    out << ",";
                out << conflicts[i][j];
            }
            out << "]";
        }
        out << "],\"seconds\":" << seconds()
            << ",\"scope\":\"Full actual geometric A-valued TC replay. This does not replace "
               "independent verification of the finite4.G values or of unused source "
               "relators.\"}\n";
        cout << "DONE events " << events << " empty cycles " << empty_cycles << " empty nonzero "
             << empty_nonzero << " repeated conflicts " << conflicting_events << " seconds "
             << seconds() << endl;
    }
};
int main(int argc, char **argv) {
    assert(argc == 5);
    TwoCellReplay p(argv[1], argv[2], argv[3], argv[4]);
    p.replay();
    return 0;
}
