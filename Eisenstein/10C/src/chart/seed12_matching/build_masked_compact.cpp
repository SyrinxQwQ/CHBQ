// Lossless selection of the compact fields actually read by word_value.
// All original arithmetic inputs remain unchanged.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
using namespace std;
constexpr uint64_t DATA_MAGIC = 0x514558544d534b31ULL;
constexpr uint64_t INDEX_MAGIC = 0x514558544d534931ULL;
constexpr uint64_t NONE = ~uint64_t(0);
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
int main(int argc, char **argv) {
    assert(argc == 9);
    auto start = chrono::steady_clock::now();
    MMap records(argv[1]), oldcompact(argv[2]), oldindex(argv[3]), nodemap(argv[4]), edges(argv[5]),
        representatives(argv[6]);
    string output = argv[7], reportfile = argv[8];
    assert(access(output.c_str(), F_OK) != 0 && access((output + ".index").c_str(), F_OK) != 0);
    const auto *r = records.at<uint64_t>();
    assert(r[0] == 0x5145585441525231ULL && r[2] == 6981258 && r[3] == 27 && r[4] == 2925 &&
           r[5] == 46 && r[6] == 3 && r[7] == 2432);
    uint64_t nr = r[1], nn = r[2];
    assert(records.size == 64 + nr * 2432);
    const auto *c = oldcompact.at<uint64_t>();
    assert(c[0] == 0x51455854434d5031ULL && c[2] == nr && c[3] == nn && c[4] == 2925 &&
           c[5] == 46 && c[6] == 3 && c[7] == 2208);
    uint64_t nc = c[1];
    assert(oldcompact.size == 64 + nc * 2208);
    assert(oldindex.size == nr * 4 && nodemap.size == nn * 4);
    const int32_t *ci = oldindex.at<int32_t>(), *mp = nodemap.at<int32_t>();
    const int32_t *eh = edges.at<int32_t>();
    const int32_t *rh = representatives.at<int32_t>();
    assert(eh[0] == 177144 && eh[1] == 32 && eh[2] == 12 && rh[0] == 177144);
    assert(edges.size == 60 + uint64_t(177144) * 32 * 4);
    const int32_t *ew = eh + 15;
    vector<uint8_t> use(nr);
    uint64_t positive_edges = 0, negative_edges = 0;
    auto mark = [&](int32_t id) {
        int64_t aid = id < 0 ? -int64_t(id) : id;
        assert(aid >= 0 && uint64_t(aid) < nn);
        int32_t ix = mp[aid];
        assert(ix >= 0 && uint64_t(ix) < nr);
        use[ix] |= id < 0 ? 2 : 1;
    };
    for (int state = 0; state < 177144; state++)
        for (int g = 0; g < 16; g++) {
            int32_t id = ew[size_t(state) * 32 + g];
            mark(id);
            if (id < 0)
                negative_edges++;
            else
                positive_edges++;
        }
    mark(rh[2]);
    uint64_t pos = 0, neg = 0, both = 0, poscompact = 0, negcompact = 0, bothcompact = 0,
             unused = 0, bytes = 0;
    for (uint64_t ix = 0; ix < nr; ix++) {
        pos += (use[ix] & 1) != 0;
        neg += (use[ix] & 2) != 0;
        both += use[ix] == 3;
        unused += use[ix] == 0;
        assert(ci[ix] >= -1 && uint64_t(ci[ix] + 1) <= nc);
        if (ci[ix] >= 0) {
            poscompact += (use[ix] & 1) != 0;
            negcompact += (use[ix] & 2) != 0;
            bothcompact += use[ix] == 3;
            if (use[ix] & 1)
                bytes += 736;
            if (use[ix] & 2)
                bytes += 1472;
        }
    }
    assert(!unused);
    vector<uint64_t> offsets(nr, NONE);
    array<uint64_t, 8> header{DATA_MAGIC, nr, nn, 2925, 46, 2, bytes, 1};
    ofstream out(output, ios::binary);
    assert(out);
    out.write(reinterpret_cast<const char *>(header.data()), 64);
    uint64_t offset = 0, source_ci = 0;
    for (uint64_t ix = 0; ix < nr; ix++)
        if (ci[ix] >= 0) {
            assert(uint64_t(ci[ix]) == source_ci++);
            const uint64_t *src = oldcompact.at<uint64_t>(64 + size_t(ci[ix]) * 2208);
            offsets[ix] = offset | use[ix];
            if (use[ix] & 1) {
                out.write(reinterpret_cast<const char *>(src), 736);
                offset += 736;
            }
            if (use[ix] & 2) {
                out.write(reinterpret_cast<const char *>(src + 92), 1472);
                offset += 1472;
            }
            assert(out);
        }
    assert(source_ci == nc && offset == bytes);
    out.close();
    array<uint64_t, 8> ih{INDEX_MAGIC, nr, nn, nc, 8, 1, 0, 0};
    ofstream oi(output + ".index", ios::binary);
    assert(oi);
    oi.write(reinterpret_cast<const char *>(ih.data()), 64);
    oi.write(reinterpret_cast<const char *>(offsets.data()), nr * 8);
    assert(oi);
    oi.close();

    // Reopen written files and verify every retained byte against its input.
    MMap written(output), written_index(output + ".index");
    assert(written.size == 64 + bytes && written_index.size == 64 + nr * 8);
    assert(!memcmp(written.data, header.data(), 64) && !memcmp(written_index.data, ih.data(), 64));
    const uint64_t *saved = written_index.at<uint64_t>(64);
    uint64_t verified_fields = 0, verified_bytes = 0;
    for (uint64_t ix = 0; ix < nr; ix++) {
        assert(saved[ix] == offsets[ix]);
        if (ci[ix] < 0) {
            assert(saved[ix] == NONE);
            continue;
        }
        uint64_t off = saved[ix] & ~uint64_t(7);
        assert((saved[ix] & 7) == use[ix]);
        const char *src = oldcompact.at<char>(64 + size_t(ci[ix]) * 2208);
        const char *dst = written.at<char>(64 + off);
        if (use[ix] & 1) {
            assert(!memcmp(src, dst, 736));
            dst += 736;
            verified_fields++;
            verified_bytes += 736;
        }
        if (use[ix] & 2) {
            assert(!memcmp(src + 736, dst, 1472));
            verified_fields += 2;
            verified_bytes += 1472;
        }
    }
    assert(verified_bytes == bytes);
    double seconds = chrono::duration<double>(chrono::steady_clock::now() - start).count();
    ofstream report(reportfile);
    assert(report);
    report << "{\"verified\":true,\"record_count\":" << nr << ",\"original_compact_records\":" << nc
           << ",\"positive_edges\":" << positive_edges << ",\"negative_edges\":" << negative_edges
           << ",\"seed_word_id\":" << rh[2] << ",\"positive_records\":" << pos
           << ",\"negative_records\":" << neg << ",\"both_records\":" << both
           << ",\"positive_compact_records\":" << poscompact
           << ",\"negative_compact_records\":" << negcompact
           << ",\"both_compact_records\":" << bothcompact << ",\"unused_records\":" << unused
           << ",\"verified_fields\":" << verified_fields << ",\"verified_bytes\":" << verified_bytes
           << ",\"data_file_bytes\":" << written.size
           << ",\"index_file_bytes\":" << written_index.size << ",\"seconds\":" << seconds
           << ",\"scope\":\"For all positive-generator leaf calls and the exact seed "
              "representative, every selected original compact field is copied and reread byte for "
              "byte. Original records, arithmetic formulas, matrix operations, cocycle "
              "comparisons, and every marked-groupoid check are unchanged.\"}\n";
    cout << "PASS masked compact: " << bytes << " payload bytes; " << verified_fields
         << " fields verified exactly; records " << nr << "; seconds " << seconds << endl;
}
