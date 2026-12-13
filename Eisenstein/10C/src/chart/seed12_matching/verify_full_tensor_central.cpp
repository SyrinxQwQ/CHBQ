// Full source/local marked-groupoid comparison in the actual finite4.G model.
// The source-mark-specialized grammar records every right-factor destination.
// Tensor arithmetic is the separately certified 1702-quotient exterior model.
#include "../../finite/exterior3_cover_v_masks.hpp"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
using namespace std;
struct MMap {
    int fd = -1;
    size_t size = 0;
    void *data = nullptr;
    explicit MMap(const string &p) {
        fd = open(p.c_str(), O_RDONLY);
        if (fd < 0)
            throw runtime_error("open " + p);
        struct stat st;
        assert(!fstat(fd, &st));
        size = st.st_size;
        data = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        assert(data != MAP_FAILED);
    }
    ~MMap() {
        if (data && data != MAP_FAILED)
            munmap(data, size);
        if (fd >= 0)
            close(fd);
    }
    template <class T> const T *at(size_t offset = 0) const {
        assert(offset <= size);
        return reinterpret_cast<const T *>(static_cast<const char *>(data) + offset);
    }
};
struct Request {
    int32_t original, prefix, left, right;
};
struct InverseRecord {
    CoverMatrix matrix;
    std::array<uint64_t, 184> U;
};
static_assert(sizeof(InverseRecord) == 1688);
struct Check {
    int kind, a, b;
};
struct Value {
    VCoverValue forward, backward;
    bool has_inverse = false;
};
struct StateVerifier {
    string Q, outfile;
    int first, last, stride;
    int n = 177144, m = 16, nr = 248;
    MMap records, mapfile, vfile, edges, geocells, geoedges, grammar, seedfile;
    unique_ptr<MMap> inversefile, compactindexfile;
    const int32_t *compactindex = nullptr;
    const uint64_t *maskedoffset = nullptr;
    const uint64_t *compactvectors = nullptr;
    uint64_t compactcount = 0;
    const InverseRecord *inverse_record = nullptr;
    const CoverValue *record = nullptr;
    const uint64_t *storedV = nullptr;
    vector<unsigned> need, backneed;
    const int32_t *node_record = nullptr, *edgeword = nullptr;
    const uint8_t *geo = nullptr, *edge_error = nullptr, *prefixes = nullptr, *states = nullptr;
    const int32_t *lookup = nullptr;
    const Request *requests = nullptr;
    const int32_t *comparisons = nullptr, *local = nullptr;
    array<int32_t, 27> Hperm{};
    vector<int32_t> seedlabels;
    array<CoverValue, 12> seeds;
    vector<vector<Check>> checks;
    int request_count = 0, prefix_count = 0;
    uint64_t record_count = 0, node_count = 0;
    uint64_t source_checks = 0, local_checks = 0, products = 0, inversions = 0, leaf_loads = 0,
             aliases = 0, finished_marks = 0;
    array<uint64_t, 4> expected_hist{}, finite_hist{};
    array<uint64_t, 296> counts{};
    chrono::steady_clock::time_point start = chrono::steady_clock::now();
    double seconds() const {
        return chrono::duration<double>(chrono::steady_clock::now() - start).count();
    }
    StateVerifier(string q, string r, string mp, string vp, string sd, string out, int a, int b,
                  int step, string invpath = "")
        : Q(q), outfile(out), first(a), last(b), stride(step), records(r), mapfile(mp), vfile(vp),
          edges(Q + "/chart/weighted_replay/complete.weighted_edges"),
          geocells(Q + "/chart/seed12_matching/full_geometric_cochain.bin"),
          geoedges(Q + "/chart/seed12_matching/full_geometric_replay.edge_corrections.bin"),
          grammar(Q + "/chart/seed12_matching/full_tensor_grammar.bin"), seedfile(sd) {
        assert(first >= 0 && last <= n && first < last && stride > 0);
        auto *h = records.at<uint64_t>();
        assert(h[0] == 0x5145585441525231ULL && h[2] == 6981258 && h[3] == 27 && h[4] == 2925 &&
               h[5] == 46 && h[6] == 3 && h[7] == 2432);
        record_count = h[1];
        node_count = h[2];
        assert(records.size == 64 + record_count * sizeof(CoverValue));
        record = records.at<CoverValue>(64);
        auto *vh = vfile.at<uint64_t>();
        if (vh[0] == 0x514558544d534b31ULL) {
            assert(vh[1] == record_count && vh[2] == node_count && vh[3] == 2925 && vh[4] == 46 &&
                   vh[5] == 2 && vh[7] == 1 && !invpath.empty());
            assert(vfile.size == 64 + vh[6]);
            compactvectors = vfile.at<uint64_t>(64);
            compactindexfile = make_unique<MMap>(invpath);
            auto *mh = compactindexfile->at<uint64_t>();
            assert(mh[0] == 0x514558544d534931ULL && mh[1] == record_count && mh[2] == node_count &&
                   mh[4] == 8 && mh[5] == 1);
            assert(compactindexfile->size == 64 + record_count * 8);
            maskedoffset = compactindexfile->at<uint64_t>(64);
        } else if (vh[0] == 0x51455854434d5031ULL) {
            assert(vh[2] == record_count && vh[3] == node_count && vh[4] == 2925 && vh[5] == 46 &&
                   vh[6] == 3 && vh[7] == 2208 && !invpath.empty());
            compactcount = vh[1];
            assert(vfile.size == 64 + compactcount * 2208);
            compactvectors = vfile.at<uint64_t>(64);
            compactindexfile = make_unique<MMap>(invpath);
            assert(compactindexfile->size == record_count * 4);
            compactindex = compactindexfile->at<int32_t>();
        } else {
            assert(vh[0] == 0x5145585456524f57ULL && vh[1] == record_count && vh[2] == node_count &&
                   vh[3] == 2925 && vh[4] == 46 && vh[5] == 2 && vh[6] == 736);
            assert(vfile.size == 64 + record_count * 736);
            storedV = vfile.at<uint64_t>(64);
            if (!invpath.empty()) {
                inversefile = make_unique<MMap>(invpath);
                auto *ih = inversefile->at<uint64_t>();
                assert(ih[0] == 0x51455854494e5655ULL && ih[1] == record_count &&
                       ih[2] == node_count && ih[3] == 27 && ih[4] == 2925 && ih[5] == 46 &&
                       ih[6] == 2 && ih[7] == 1688);
                assert(inversefile->size == 64 + record_count * sizeof(InverseRecord));
                inverse_record = inversefile->at<InverseRecord>(64);
            }
        }

        assert(mapfile.size == 4 * node_count);
        node_record = mapfile.at<int32_t>();
        assert(node_record[0] == 0 && record[0].raw_X == 0 &&
               cover_scalar27(record[0].matrix) == 1);
        auto *eh = edges.at<int32_t>();
        assert(eh[0] == n && eh[1] == 32 && eh[2] == 12);
        seedlabels.assign(eh + 3, eh + 15);
        edgeword = eh + 15;
        assert(edges.size == 60 + size_t(n) * 32 * 4);
        auto *gh = geocells.at<uint64_t>();
        assert(gh[0] == 0x5147454f434f4348ULL && gh[1] == 296 && gh[2] == uint64_t(n) &&
               gh[3] == 2);
        geo = geocells.at<uint8_t>(32);
        assert(geocells.size == 32 + size_t(n) * 296);
        auto *ee = geoedges.at<uint64_t>();
        assert(ee[0] == 0x5147454f45444745ULL && ee[1] == uint64_t(n) && ee[2] == 32 && ee[3] < 4);
        edge_error = geoedges.at<uint8_t>(32);
        assert(geoedges.size == 32 + size_t(n) * 32);
        auto *gr = grammar.at<uint32_t>(8);
        assert(!memcmp(grammar.data, "Q10TGRA1", 8) && gr[0] == uint32_t(n) && gr[1] == 16 &&
               gr[2] == 248 && gr[5] == 11 && gr[6] == 177147);
        request_count = gr[3];
        prefix_count = gr[4];
        size_t offset = 40;
        requests = grammar.at<Request>(offset);
        offset += size_t(request_count) * 16;
        comparisons = grammar.at<int32_t>(offset);
        offset += 248 * 8;
        local = grammar.at<int32_t>(offset);
        offset += 16 * 3 * 4;
        prefixes = grammar.at<uint8_t>(offset);
        offset += size_t(prefix_count) * 121;
        states = grammar.at<uint8_t>(offset);
        offset += size_t(n) * 11;
        lookup = grammar.at<int32_t>(offset);
        offset += 177147 * 4;
        assert(offset == grammar.size);
        const int32_t *hp = seedfile.at<int32_t>(64);
        for (int i = 0; i < 27; i++) {
            Hperm[i] = hp[i];
            assert(hp[i] >= 0 && hp[i] < 27);
        }
        assert(seedfile.size == 64 + 128 + 12 * sizeof(CoverValue));
        for (int i = 0; i < 12; i++)
            seeds[i] = seedfile.at<CoverValue>(192)[i];
        checks.resize(request_count);
        for (int k = 0; k < 248; k++) {
            int a = comparisons[2 * k], b = comparisons[2 * k + 1];
            checks[max(abs(a), abs(b))].push_back({k, a, b});
        }
        for (int g = 0; g < 16; g++)
            for (int p = 0; p < 3; p++) {
                int a = local[3 * g + p];
                checks[abs(a)].push_back({248 + 3 * g + p, a, 0});
            }
        need.resize(request_count);
        backneed.resize(request_count);
        auto require = [&](int t, unsigned mask) {
            if (t < 0) {
                backneed[-t] |= mask;
                need[-t] |= 3;
            } else
                need[t] |= mask;
        };
        for (auto &list : checks)
            for (auto &c : list) {
                require(c.a, 0);
                require(c.b, 0);
            }
        for (int i = request_count - 1; i > 0; i--)
            if (requests[i].original > 16) {
                require(requests[i].left, 2 | (need[i] & 1));
                require(requests[i].right, 1 | (need[i] & 2));
            }
        array<int, 4> stat{};
        for (int i = 1; i < request_count; i++)
            if (requests[i].original > 16)
                stat[need[i]]++;
        assert((stat == array<int, 4>{481, 298, 86, 942}));
    }
    const CoverValue &get_record(int id) const {
        assert(id >= 0 && uint64_t(id) < node_count);
        int ix = node_record[id];
        assert(ix >= 0 && uint64_t(ix) < record_count);
        return record[ix];
    }
    VCoverValue word_value(int id, unsigned wanted) {
        int absid = abs(id);
        const auto &r = get_record(absid);
        int ri = node_record[absid];
        int ci = compactindex ? compactindex[ri] : -2;
        assert(!compactindex || (ci >= -1 && uint64_t(ci + 1) <= compactcount));
        VCoverValue v;
        v.mask = wanted;
        v.raw_X = r.raw_X;
        if (id >= 0) {
            v.matrix = r.matrix;
            if (wanted & 1)
                std::copy(r.features.begin(), r.features.begin() + 184, v.features.begin());
            if (wanted & 2) {
                const uint64_t *src;
                if (maskedoffset) {
                    uint64_t off = maskedoffset[ri];
                    if (off == ~uint64_t(0))
                        src = r.features.data() + 184;
                    else {
                        assert(off & 1);
                        src = compactvectors + (off & ~uint64_t(7)) / 8;
                    }
                } else
                    src = compactindex ? (ci < 0 ? r.features.data() + 184
                                                 : compactvectors + size_t(ci) * 276)
                                       : storedV + size_t(ri) * 92;
                std::copy(src, src + 92, v.features.begin() + 184);
            }
        } else {
            inversions++;
            v.matrix =
                inverse_record ? inverse_record[ri].matrix : cover_inverse27(r.matrix, Hperm);
            v.raw_X ^= cover_self_pair(r);
            if (wanted & 2)
                std::copy(r.features.begin() + 184, r.features.end(), v.features.begin() + 184);
            if (wanted & 1) {
                // For a projective involution U(g^-1)=U(g) and V(g)=DZ(g)
                // in the certified1702 quotient. Their raw2925 representatives may differ
                // by the radical, which pairs to zero. The inverse corner is NOT dropped.
                if (maskedoffset) {
                    uint64_t off = maskedoffset[ri];
                    const uint64_t *src;
                    if (off == ~uint64_t(0))
                        src = r.features.data();
                    else {
                        assert(off & 2);
                        src = compactvectors + (off & ~uint64_t(7)) / 8 + ((off & 1) ? 92 : 0);
                    }
                    std::copy(src, src + 184, v.features.begin());
                } else if (compactindex) {
                    const uint64_t *src =
                        ci < 0 ? r.features.data() : compactvectors + size_t(ci) * 276 + 92;
                    std::copy(src, src + 184, v.features.begin());
                } else if (inverse_record)
                    std::copy(inverse_record[ri].U.begin(), inverse_record[ri].U.end(),
                              v.features.begin());
                else if (cover_scalar27(cover_multiply27(r.matrix, r.matrix)))
                    std::copy(r.features.begin(), r.features.begin() + 184, v.features.begin());
                else {
                    MatTable t((const uint32_t *)&v.matrix);
                    action(t, r.features.data(), v.features.data());
                    action(t, r.features.data() + 92, v.features.data() + 92);
                }
            }
        }
        if (cover_scalar27(v.matrix)) {
            v.features.fill(0);
            v.mask = 3;
        }
        return v;
    }
    VCoverValue leaf(int state, int gen, unsigned wanted) {
        leaf_loads++;
        int id = edgeword[size_t(state) * 32 + gen];
        auto x = word_value(id, wanted);
        unsigned e = edge_error[size_t(state) * 32 + gen];
        assert(e < 4);
        x.raw_X ^= cover_A_code(e);
        assert(x.raw_X < 4);
        return x;
    }
    void failure(int mark, int kind, unsigned expected, unsigned observed, const string &message) {
        ofstream o(outfile);
        o << "{\"passed\":false,\"first_mark\":" << first << ",\"last_mark\":" << last
          << ",\"stride\":" << stride << ",\"failed_mark\":" << mark << ",\"failed_kind\":" << kind
          << ",\"expected_geometric_A\":" << expected << ",\"finite_A\":" << observed
          << ",\"message\":\"" << message << "\",\"finished_marks\":" << finished_marks
          << ",\"source_checks\":" << source_checks << ",\"local_checks\":" << local_checks
          << ",\"seconds\":" << seconds() << "}\n";
        cerr << "FAIL mark " << mark << " kind " << kind << " geometry " << expected << " finite "
             << observed << " " << message << endl;
        throw runtime_error(message);
    }
    void seed_check() {
        ifstream f(Q + "/chart/weighted_replay/complete.representatives", ios::binary);
        int32_t h[3];
        f.read(reinterpret_cast<char *>(h), 12);
        assert(f && h[0] == n);
        auto q = word_value(h[2], 3), qi = vcover_inverse(q, Hperm, 3);
        for (int j = 0; j < 12; j++) {
            auto x = vcover_product(q, leaf(0, seedlabels[j], 3), Hperm, 3);
            x = vcover_product(x, qi, Hperm, 0);
            auto diff = cover_multiply27(x.matrix, cover_inverse27(seeds[j].matrix, Hperm));
            assert(cover_scalar27(diff) && x.raw_X == seeds[j].raw_X);
        }
        cout << "PASS all12 corrected original-seed normalization identities" << endl;
    }
    void run() {
        seed_check();
        vector<int> source(prefix_count), alias(request_count);
        vector<unsigned> runneed(request_count), runback(request_count);
        vector<Value> values(request_count);
        unordered_map<uint64_t, int> memo;
        memo.reserve(request_count * 2);
        values[0].forward.matrix = cover_identity();
        values[0].backward = values[0].forward;
        values[0].has_inverse = true;
        values[0].forward.mask = values[0].backward.mask = 3;
        alias[0] = 0;
        const uint32_t pow3[11] = {1, 3, 9, 27, 81, 243, 729, 2187, 6561, 19683, 59049};
        for (int mark = first; mark < last; mark += stride) {
            const uint8_t *state = states + 11 * mark;
            for (int j = 0; j < prefix_count; j++) {
                const uint8_t *p = prefixes + 121 * j;
                uint32_t code = 0;
                for (int i = 0; i < 11; i++) {
                    int v = 0;
                    for (int k = 0; k < 11; k++)
                        v += p[11 * i + k] * state[k];
                    code += (v % 3) * pow3[i];
                }
                source[j] = lookup[code];
                assert(source[j] >= 0 && source[j] < n);
            }
            memo.clear();
            std::fill(runneed.begin(), runneed.end(), 0);
            std::fill(runback.begin(), runback.end(), 0);
            for (int i = 1; i < request_count; i++) {
                const auto &r = requests[i];
                uint64_t key = uint64_t(uint32_t(r.original)) * n + source[r.prefix];
                auto it = memo.find(key);
                if (it == memo.end()) {
                    alias[i] = i;
                    memo[key] = i;
                } else {
                    alias[i] = it->second;
                    aliases++;
                }
                runneed[alias[i]] |= need[i];
                runback[alias[i]] |= backneed[i];
            }
            auto oriented = [&](int t, unsigned wanted) -> const VCoverValue & {
                int ix = alias[abs(t)];
                auto &v = values[ix];
                if (t >= 0) {
                    assert((v.forward.mask & wanted) == wanted);
                    return v.forward;
                }
                if (!v.has_inverse) {
                    v.backward = vcover_inverse(v.forward, Hperm, runback[ix]);
                    v.has_inverse = true;
                    inversions++;
                }
                assert((v.backward.mask & wanted) == wanted);
                return v.backward;
            };
            auto compare = [&](const Check &c) {
                unsigned e = geo[size_t(c.kind) * n + mark];
                if (e == 255) {
                    assert(c.kind >= 248);
                    return;
                }
                assert(e < 4);
                const auto &a = oriented(c.a, 0);
                const auto &b = oriented(c.b, 0);
                CoverMatrix diff = cover_multiply27(a.matrix, cover_inverse27(b.matrix, Hperm));
                if (!cover_scalar27(diff))
                    failure(mark, c.kind, e, 255, "projective27 equality failed");
                unsigned f = cover_A_code(unsigned(a.raw_X ^ b.raw_X));
                if (f != e)
                    failure(mark, c.kind, e, f,
                            "finite central defect differs from actual geometric cocycle");
                expected_hist[e]++;
                finite_hist[f]++;
                counts[c.kind]++;
                if (c.kind < 248)
                    source_checks++;
                else
                    local_checks++;
            };
            for (auto &c : checks[0])
                compare(c);
            for (int i = 1; i < request_count; i++) {
                const auto &r = requests[i];
                int current = source[r.prefix];
                if (alias[i] == i) {
                    auto &v = values[i];
                    v.has_inverse = false;
                    unsigned wanted = runneed[i];
                    if (r.original <= 16)
                        v.forward = leaf(current, r.original - 1, wanted);
                    else {
                        v.forward =
                            vcover_product(oriented(r.left, 2 | (wanted & 1)),
                                           oriented(r.right, 1 | (wanted & 2)), Hperm, wanted);
                        products++;
                    }
                    assert(v.forward.raw_X < 4);
                }
                for (auto &c : checks[i])
                    compare(c);
            }
            finished_marks++;
            if (finished_marks % 50 == 0)
                cout << "marks " << finished_marks << " last " << mark << " source "
                     << source_checks << " local " << local_checks << " products " << products
                     << " seconds " << seconds() << endl;
        }
        uint64_t wanted = (last - first + stride - 1) / stride;
        assert(finished_marks == wanted && source_checks == wanted * 248 &&
               local_checks == wanted * 16);
        for (int k = 0; k < 248; k++)
            assert(counts[k] == wanted);
        ofstream o(outfile);
        o << "{\"passed\":true,\"first_mark\":" << first << ",\"last_mark\":" << last
          << ",\"stride\":" << stride << ",\"marks_checked\":" << finished_marks
          << ",\"source_relations_per_mark\":248,\"local_relations_per_mark\":16,\"source_"
             "instances_checked\":"
          << source_checks << ",\"local_instances_checked\":" << local_checks
          << ",\"total_instances_checked\":" << source_checks + local_checks
          << ",\"finite_geometric_mismatches\":0,\"projective27_failures\":0,\"seed_normalization_"
             "checks\":12,\"tensor_products\":"
          << products << ",\"tensor_inversions\":" << inversions << ",\"leaf_loads\":" << leaf_loads
          << ",\"exact_dynamic_aliases\":" << aliases << ",\"normal_code_histogram\":[";
        for (int i = 0; i < 4; i++) {
            if (i)
                o << ",";
            o << finite_hist[i];
        }
        o << "],\"kind_counts\":[";
        for (int i = 0; i < 296; i++) {
            if (i)
                o << ",";
            o << counts[i];
        }
        o << "],\"seconds\":" << seconds()
          << ",\"scope\":\"All supplied source and applicable local marked-groupoid cells in this "
             "exact mark range were compared in the certified finite4.G exterior/Hermitian model "
             "against the actual geometric central cochain. The geometric gerbe identification is "
             "supplied by its separate proof.\"}\n";
        cout << "PASS FULL TENSOR RANGE " << first << " " << last << " stride " << stride
             << " marks " << finished_marks << " cells " << source_checks + local_checks
             << " seconds " << seconds() << endl;
    }
};
int main(int argc, char **argv) {
    assert(argc == 10 || argc == 11);
    StateVerifier v(argv[1], argv[2], argv[3], argv[4], argv[5], argv[6], stoi(argv[7]),
                    stoi(argv[8]), stoi(argv[9]), argc == 11 ? argv[10] : "");
    v.run();
}
