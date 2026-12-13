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
    vector<pair<int, int>> nodes = {{0, 0}};
    unordered_map<uint64_t, int> index;
    int add(int a, int b) {
        if (!a)
            return b;
        if (!b)
            return a;
        if (a == b)
            return 0;
        if (a > b)
            swap(a, b);
        if (a > 0) {
            auto [x, y] = nodes[a];
            if (x == b)
                return y;
            if (y == b)
                return x;
        }
        if (b > 0) {
            auto [x, y] = nodes[b];
            if (x == a)
                return y;
            if (y == a)
                return x;
        }
        uint64_t k = (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
        auto it = index.find(k);
        if (it != index.end())
            return it->second;
        int i = nodes.size();
        nodes.push_back({a, b});
        index[k] = i;
        return i;
    }
    vector<int> leaves(int root, int count) const {
        vector<uint8_t> on(nodes.size()), leaf(count);
        if (root > 0)
            on[root] = 1;
        else if (root < 0)
            leaf[-root - 1] = 1;
        for (int i = int(nodes.size()) - 1; i > 0; i--)
            if (on[i])
                for (int x : {nodes[i].first, nodes[i].second}) {
                    if (x > 0)
                        on[x] ^= 1;
                    else if (x < 0)
                        leaf[-x - 1] ^= 1;
                }
        vector<int> out;
        for (int i = 0; i < count; i++)
            if (leaf[i])
                out.push_back(i);
        return out;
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
    Words W;
    XorCircuit X;
    uint64_t records = 0, events = 0, apps = 0, merges = 0;
    string input, prefix, reference_prefix;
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
        if (!w)
            return;
        int event = events++;
        if (selected.count(abs(w)) && !found.count(abs(w))) {
            found[abs(w)] = {w, event, int(records), d};
            cout << "FOUND word " << w << " event " << event << " record " << records
                 << " XOR root " << d << endl;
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
        if (it != cell_index.end())
            return -it->second - 1;
        int i = cells.size();
        cells.push_back({kind, bestmark, int(records), source, back});
        cell_index[k] = i;
        return -i - 1;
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
    explicit TwoCellReplay(string file, string out, string targets) : input(file), prefix(out) {
        ifstream tf(targets);
        for (int x; tf >> x;)
            selected.insert(abs(x));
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
                cout << "records " << records << " W nodes " << W.nodes.size() << " XOR nodes "
                     << X.nodes.size() << " cells " << cells.size() << " seconds " << seconds()
                     << endl;
        }
        assert(done && live == n);
        final_special_relations();
        save();
    }

    void final_special_relations() {
        vector<int> by_mark(n, -1);
        for (int c = 0; c < int(tab.size()); c++)
            if (find(c).root == c) {
                assert(by_mark[mark[c]] < 0);
                by_mark[mark[c]] = c;
            }
        assert(all_of(by_mark.begin(), by_mark.end(), [](int x) { return x >= 0; }));
        auto base = find(0);
        (void)base;
        ifstream f(reference_prefix + ".weighted_edges", ios::binary);
        int h[3];
        f.read((char *)h, 12);
        assert(h[0] == n && h[1] == 2 * m && h[2] == int(seeds.size()));
        vector<int> rs(seeds.size());
        f.read((char *)rs.data(), 4 * rs.size());
        assert(rs == seeds);
        for (int label = 0; label < n; label++)
            for (int g = 0; g < 2 * m; g++) {
                auto e = edge(by_mark[label], g);
                int expected;
                f.read((char *)&expected, 4);
                assert(f.good() && e.word == expected);
            }
        ifstream sf(reference_prefix + ".slp", ios::binary);
        uint64_t sh[3];
        sf.read((char *)sh, 24);
        assert(sh[2] == W.nodes.size());
        cout << "ALL final weighted edges and SLP node count MATCH " << W.nodes.size() << endl;
        for (int g = 0; g < m; g++)
            for (int label = 0; label < n; label++)
                if (special[g * n + label]) {
                    int c = by_mark[label];
                    auto e = edge(c, g);
                    assert(e.target == c);
                    if (selected.count(abs(e.word)) && !found.count(abs(e.word))) {
                        int local = cell(c, vector<int>{g});
                        int defect = X.add(e.defect, local);
                        found[abs(e.word)] = {e.word, -1, int(records), defect};
                        cout << "FINAL SPECIAL word " << e.word << " generator " << g + 1
                             << " mark " << label << " XOR root " << defect << endl;
                    }
                }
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
        ofstream out(prefix + ".json");
        out << "{\"records\":" << records << ",\"events\":" << events
            << ",\"raw_cosets\":" << tab.size() << ",\"live\":" << live << ",\"merges\":" << merges
            << ",\"original_cells_seen\":" << cells.size() << ",\"XOR_nodes\":" << X.nodes.size()
            << ",\"targets\":[";
        bool comma = false;
        for (auto &[id, v] : found) {
            if (comma)
                out << ",";
            comma = true;
            auto leaf = X.leaves(v.defect, cells.size());
            map<int, int> hist;
            out << "{\"SLP_word\":" << v.word << ",\"event\":" << v.event
                << ",\"trigger_record\":" << v.record << ",\"XOR_root\":" << v.defect
                << ",\"odd_two_cell_count\":" << leaf.size() << ",\"two_cells\":[";
            for (size_t k = 0; k < leaf.size(); k++) {
                if (k)
                    out << ",";
                int j = leaf[k];
                auto &c = cells[j];
                hist[c.kind]++;
                auto path = representative(c.source_root);
                path.insert(path.end(), c.back.begin(), c.back.end());
                int endpoint = 0;
                for (int g : path)
                    endpoint = marks[g][endpoint];
                assert(endpoint == c.mark);
                out << "{\"cell_id\":" << j << ",\"kind\":" << c.kind << ",\"mark\":" << c.mark
                    << ",\"first_application_record\":" << c.first_record
                    << ",\"first_source_root\":" << c.source_root << ",\"base_to_cell_word\":";
                json_word(out, path);
                out << ",\"original_word\":";
                if (c.kind < int(rels.size()))
                    json_word(out, rels[c.kind]);
                else {
                    int d = c.kind - rels.size(), g = d / 3, k = d % 3 + 1;
                    json_word(out, vector<int>(k, g));
                }
                out << "}";
            }
            out << "],\"kind_counts\":{";
            bool cc = false;
            for (auto &[kind, count] : hist) {
                if (cc)
                    out << ",";
                cc = true;
                out << "\"" << kind << "\":" << count;
            }
            out << "}}";
            cout << "PROVENANCE " << v.word << " cells " << leaf.size() << " kinds";
            for (auto &[kind, count] : hist)
                cout << " " << kind << ":" << count;
            cout << endl;
        }
        out << "],\"seconds\":" << seconds()
            << ",\"scope\":\"Exact mod2 central-defect2-cell cochain. Cyclic and inverse copies "
               "are identified by transport; no geometric normal residue is guessed.\"}\n";
        cout << "DONE events " << events << " targets " << found.size() << " seconds " << seconds()
             << endl;
    }
};
int main(int argc, char **argv) {
    assert(argc == 5);
    TwoCellReplay p(argv[1], argv[2], argv[3]);
    p.reference_prefix = argv[4];
    p.replay();
    return 0;
}
