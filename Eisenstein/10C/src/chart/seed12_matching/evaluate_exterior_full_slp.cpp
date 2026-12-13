#include "../../finite/exterior3_cover.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
using namespace std;
struct __attribute__((packed)) SNode {
    int32_t a, b;
    uint64_t length;
    int32_t parity;
};
struct Pool {
    static constexpr size_t BLOCK = 4096;
    vector<unique_ptr<CoverValue[]>> blocks;
    vector<int> free;
    size_t count = 0, active = 0, peak = 0;
    CoverValue &at(int i) {
        assert(i >= 0 && size_t(i) < count);
        return blocks[i / BLOCK][i % BLOCK];
    }
    int put(const CoverValue &v) {
        int i;
        if (free.empty()) {
            i = count++;
            if (size_t(i) % BLOCK == 0)
                blocks.emplace_back(new CoverValue[BLOCK]);
        } else {
            i = free.back();
            free.pop_back();
        }
        at(i) = v;
        active++;
        peak = max(peak, active);
        return i;
    }
    void release(int i) {
        assert(i >= 0 && active);
        free.push_back(i);
        active--;
    }
};
int main(int argc, char **argv) {
    try {
        if (argc < 6 || argc > 7)
            throw runtime_error("usage: evaluator slp_prefix seed_file geometry_event_values "
                                "output_prefix input_groupoid [limit]");
        string prefix = argv[1], seedfile = argv[2], geometry = argv[3], output = argv[4],
               input = argv[5];
        uint64_t limit = argc == 7 ? stoull(argv[6]) : 0;
        auto start = chrono::steady_clock::now();
        auto sec = [&]() {
            return chrono::duration<double>(chrono::steady_clock::now() - start).count();
        };
        ifstream nf(prefix + ".slp", ios::binary);
        uint64_t nh[3];
        nf.read((char *)nh, 24);
        assert(nh[0] == 0x515750534c503032ULL && nh[1] == 12);
        vector<SNode> nodes(nh[2]);
        nf.read((char *)nodes.data(), nodes.size() * 20);
        assert(nf);
        size_t last = limit ? min(limit, nodes.size() - 1) : nodes.size() - 1;
        vector<uint32_t> uses(nodes.size()), freq(nodes.size());
        for (size_t i = 13; i <= last; i++) {
            auto [a, b, l, par] = nodes[i];
            assert(a && b && size_t(abs(a)) < i && size_t(abs(b)) < i);
            uses[abs(a)]++;
            uses[abs(b)]++;
        }
        ifstream ev(prefix + ".event_relators", ios::binary);
        int e[3];
        uint64_t expected_events = 0;
        while (ev.read((char *)e, 12)) {
            if (size_t(abs(e[0])) <= last) {
                freq[abs(e[0])]++;
                expected_events++;
            }
        }
        ifstream gf(geometry, ios::binary);
        vector<uint8_t> geocode(nodes.size());
        gf.read((char *)geocode.data(), geocode.size());
        assert(gf);
        vector<int32_t> recordindex(nodes.size(), -1);
        recordindex[0] = 0;
        for (int i = 1; i <= 12; i++)
            recordindex[i] = 0;
        ifstream ef(prefix + ".weighted_edges", ios::binary);
        int eh[3];
        ef.read((char *)eh, 12);
        assert(eh[1] == 32 && eh[2] == 12);
        vector<int> labels(12);
        ef.read((char *)labels.data(), 48);
        for (size_t i = 0; i < size_t(eh[0]) * 32; i++) {
            int w;
            ef.read((char *)&w, 4);
            if (i % 32 < 16 && size_t(abs(w)) <= last)
                recordindex[abs(w)] = 0;
        }
        assert(ef);
        ifstream rf(prefix + ".representatives", ios::binary);
        int rh[3];
        rf.read((char *)rh, 12);
        assert(rh[0] == eh[0]);
        if (size_t(abs(rh[2])) <= last)
            recordindex[abs(rh[2])] = 0;
        size_t recordcount = 0;
        for (size_t i = 0; i < recordindex.size(); i++)
            if (recordindex[i] >= 0)
                recordindex[i] = recordcount++;
        ofstream mf(output + ".node_to_record.bin", ios::binary);
        mf.write((char *)recordindex.data(), recordindex.size() * 4);
        mf.close();
        ifstream si(seedfile, ios::binary);
        uint64_t sh[8];
        si.read((char *)sh, 64);
        assert(sh[0] == 0x51455854434f5631ULL && sh[1] == 12 && sh[6] == sizeof(CoverValue));
        int32_t p32[32];
        si.read((char *)p32, 128);
        array<int32_t, 27> p;
        copy(p32, p32 + 27, p.begin());
        array<CoverValue, 12> seeds;
        si.read((char *)seeds.data(), sizeof(seeds));
        assert(si);
        ofstream records(output + ".records.bin", ios::binary);
        uint64_t oh[8] = {
            0x5145585441525231ULL, recordcount, uint64_t(nodes.size()), 27, 2925, 46, 3,
            sizeof(CoverValue)};
        records.write((char *)oh, 64);
        CoverValue identity;
        identity.matrix = cover_identity();
        records.write((char *)&identity, sizeof identity);
        size_t written = 1;
        ofstream vout(output + ".V.bin", ios::binary);
        uint64_t vh[8] = {
            0x5145585456524f57ULL, recordcount, uint64_t(nodes.size()), 2925, 46, 2, 736, 0};
        vout.write((char *)vh, 64);
        array<uint64_t, 92> vv{};
        vout.write((char *)vv.data(), 736);
        vector<int32_t> fslot(nodes.size(), -1), bslot(nodes.size(), -1);
        vector<uint8_t> scalarvalue(nodes.size()), x(nodes.size()), xi(nodes.size());
        scalarvalue[0] = 1;
        Pool pool;
        uint64_t inverse_computations = 0, products = 0, central_products = 0,
                 central_child_products = 0, checked_events = 0;
        array<uint64_t, 4> eventhist{};
        vector<array<uint64_t, 4>> mismatches;
        auto get = [&](int w) -> CoverValue {
            int k = abs(w);
            if (scalarvalue[k]) {
                CoverValue v;
                unsigned s = scalarvalue[k];
                if (w < 0 && s > 1)
                    s ^= 1;
                for (int j = 0; j < 27; j++) {
                    v.matrix.a[j] = (s & 1) ? 1u << j : 0;
                    v.matrix.b[j] = (s & 2) ? 1u << j : 0;
                }
                v.raw_X = x[k];
                return v;
            }
            assert(fslot[k] >= 0);
            if (w > 0 || k <= 12)
                return pool.at(fslot[k]);
            if (bslot[k] < 0) {
                CoverValue v = cover_inverse(pool.at(fslot[k]), p);
                assert(v.raw_X == xi[k]);
                bslot[k] = pool.put(v);
                inverse_computations++;
            }
            return pool.at(bslot[k]);
        };
        auto release = [&](int k) {
            assert(uses[k]);
            if (--uses[k] || k <= 12)
                return;
            if (fslot[k] >= 0) {
                pool.release(fslot[k]);
                fslot[k] = -1;
            }
            if (bslot[k] >= 0) {
                pool.release(bslot[k]);
                bslot[k] = -1;
            }
        };
        auto save = [&](size_t k, const CoverValue &v) {
            if (recordindex[k] >= 0) {
                assert(size_t(recordindex[k]) == written);
                records.write((char *)&v, sizeof v);
                if (cover_scalar27(v.matrix))
                    vv.fill(0);
                else {
                    CoverMatrix transpose = cover_transpose27(v.matrix);
                    MatTable vt((const uint32_t *)&transpose);
                    action(vt, v.features.data() + 184, vv.data());
                }
                vout.write((char *)vv.data(), 736);
                written++;
            }
        };
        for (int k = 1; k <= 12; k++) {
            auto v = seeds[k - 1];
            assert(cover_equal27(cover_multiply27(v.matrix, v.matrix), cover_identity()));
            assert(cover_self_pair(v) == 0);
            fslot[k] = pool.put(v);
            x[k] = xi[k] = v.raw_X;
            save(k, v);
        }
        for (size_t i = 13; i <= last; i++) {
            auto n = nodes[i];
            CoverValue a = get(n.a), b = get(n.b);
            CoverValue c = cover_product(a, b, p);
            products++;
            unsigned sc = cover_scalar27(c.matrix);
            if (sc)
                central_products++;
            else if (scalarvalue[abs(n.a)] || scalarvalue[abs(n.b)])
                central_child_products++;
            x[i] = c.raw_X;
            xi[i] = c.raw_X ^ cover_self_pair(c);
            scalarvalue[i] = sc;
            if (!sc && uses[i])
                fslot[i] = pool.put(c);
            save(i, c);
            if (freq[i]) {
                assert(sc && geocode[i] < 4);
                unsigned acode = cover_A_code(c.raw_X);
                eventhist[acode] += freq[i];
                checked_events += freq[i];
                if (acode != geocode[i] && mismatches.size() < 32)
                    mismatches.push_back({i, freq[i], acode, geocode[i]});
            }
            release(abs(n.a));
            release(abs(n.b));
            if (i % 100000 == 0) {
                records.flush();
                cout << "nodes " << i << " / " << last << " events " << checked_events
                     << " central " << central_products << " inverse " << inverse_computations
                     << " active " << pool.active << " slots " << pool.count << " mismatches "
                     << mismatches.size() << " seconds " << sec() << endl;
            }
        }
        assert(checked_events == expected_events && written == recordcount);
        records.close();
        vout.close();
        ofstream xf(output + ".raw_X.bin", ios::binary);
        xf.write((char *)x.data(), x.size());
        xf.close();
        ofstream out(output + ".json");
        out << "{\"complete\":" << (last + 1 == nodes.size() ? "true" : "false")
            << ",\"SLP_nodes\":" << nodes.size() << ",\"evaluated_through\":" << last
            << ",\"records\":" << recordcount << ",\"record_size\":" << sizeof(CoverValue)
            << ",\"products\":" << products << ",\"central_products\":" << central_products
            << ",\"central_child_products\":" << central_child_products
            << ",\"inverse_computations\":" << inverse_computations
            << ",\"peak_live_values\":" << pool.peak << ",\"allocated_pool_slots\":" << pool.count
            << ",\"events_checked\":" << checked_events << ",\"event_histogram\":[";
        for (int j = 0; j < 4; j++) {
            if (j)
                out << ",";
            out << eventhist[j];
        }
        out << "],\"mismatches\":[";
        for (size_t i = 0; i < mismatches.size(); i++) {
            if (i)
                out << ",";
            out << "[";
            for (int j = 0; j < 4; j++) {
                if (j)
                    out << ",";
                out << mismatches[i][j];
            }
            out << "]";
        }
        out << "],\"all_event_central_values_match\":" << (mismatches.empty() ? "true" : "false")
            << ",\"seconds\":" << sec()
            << ",\"scope\":\"Independent exact finite4.G values of the full original SLP and all "
               "forced event relators; source/local final relations are checked by a separate "
               "verifier.\"}\n";
        cout << "DONE records " << recordcount << " events " << checked_events << " mismatches "
             << mismatches.size() << " seconds " << sec() << endl;
        return mismatches.empty() ? 0 : 3;
    } catch (const exception &e) {
        cerr << "ERROR " << e.what() << endl;
        return 2;
    }
}
