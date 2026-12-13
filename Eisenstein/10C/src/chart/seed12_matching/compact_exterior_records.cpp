#include "../../finite/exterior3_cover.hpp"
#include <fstream>
#include <iostream>
#include <vector>
#include <chrono>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
using namespace std;
struct InvRecord {
    CoverMatrix matrix;
    array<uint64_t, 184> U;
};
struct Map {
    int fd;
    size_t size;
    const uint64_t *p;
    Map(const string &f) {
        fd = open(f.c_str(), O_RDONLY);
        assert(fd >= 0);
        struct stat s;
        assert(!fstat(fd, &s));
        size = s.st_size;
        p = (const uint64_t *)mmap(0, size, PROT_READ, MAP_SHARED, fd, 0);
        assert(p != MAP_FAILED);
    }
    ~Map() {
        munmap((void *)p, size);
        close(fd);
    }
};
int main(int argc, char **argv) {
    assert(argc == 5);
    auto start = chrono::steady_clock::now();
    Map main(argv[1]), vf(argv[2]), iv(argv[3]);
    assert(main.p[0] == 0x5145585441525231ULL && vf.p[0] == 0x5145585456524f57ULL &&
           iv.p[0] == 0x51455854494e5655ULL);
    size_t n = main.p[1];
    assert(vf.p[1] == n && iv.p[1] == n);
    const auto *a = (const CoverValue *)(main.p + 8);
    const auto *v = vf.p + 8;
    const auto *inv = (const InvRecord *)(iv.p + 8);
    vector<int32_t> index(n, -1);
    uint64_t count = 0;
    for (size_t i = 0; i < n; i++)
        if (!cover_scalar27(a[i].matrix) && !cover_equal27(a[i].matrix, inv[i].matrix))
            index[i] = count++;
    string out = argv[4];
    ofstream ix(out + ".index.bin", ios::binary);
    ix.write((char *)index.data(), 4 * n);
    ix.close();
    ofstream data(out + ".bin", ios::binary);
    uint64_t h[8] = {0x51455854434d5031ULL, count, n, main.p[2], 2925, 46, 3, 2208};
    data.write((char *)h, 64);
    for (size_t i = 0; i < n; i++)
        if (index[i] >= 0) {
            data.write((char *)(v + 92 * i), 736);
            data.write((char *)inv[i].U.data(), 1472);
        }
    data.close();
    double secs = chrono::duration<double>(chrono::steady_clock::now() - start).count();
    cout << "{\"complete\":true,\"original_records\":" << n << ",\"compact_records\":" << count
         << ",\"involution_or_identity_aliases\":" << n - count
         << ",\"record_bytes\":2208,\"main_plus_compact_bytes\":"
         << main.size + 64 + count * 2208 + 4 * n << ",\"seconds\":" << secs << "}\n";
}
