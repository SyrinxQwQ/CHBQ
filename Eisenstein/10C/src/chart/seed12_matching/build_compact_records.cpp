#include "../../finite/exterior3_cover.hpp"
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <omp.h>
using namespace std;
struct Map {
    int fd;
    size_t size;
    const uint64_t *p;
    Map(const char *f) {
        fd = open(f, O_RDONLY);
        if (fd < 0)
            throw runtime_error("open input");
        struct stat st;
        if (fstat(fd, &st))
            throw runtime_error("stat input");
        size = st.st_size;
        p = (const uint64_t *)mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED)
            throw runtime_error("map input");
    }
    ~Map() {
        munmap((void *)p, size);
        close(fd);
    }
};
int main(int argc, char **argv) {
    try {
        if (argc != 5)
            throw runtime_error("usage: builder records seeds compact_prefix workers");
        auto start = chrono::steady_clock::now();
        Map input(argv[1]);
        if (input.size < 64 || input.p[0] != 0x5145585441525231ULL || input.p[7] != 2432)
            throw runtime_error("bad records header");
        size_t n = input.p[1];
        if (input.size != 64 + n * sizeof(CoverValue))
            throw runtime_error("incomplete records");
        auto *src = (const CoverValue *)(input.p + 8);
        ifstream seed(argv[2], ios::binary);
        seed.seekg(64);
        array<int32_t, 27> p;
        seed.read((char *)p.data(), 108);
        if (!seed)
            throw runtime_error("seed read");
        vector<int32_t> index(n, -1);
        uint64_t count = 0;
        for (size_t i = 0; i < n; i++) {
            auto inv = cover_inverse27(src[i].matrix, p);
            if (!cover_scalar27(src[i].matrix) && !cover_equal27(src[i].matrix, inv))
                index[i] = count++;
        }
        string prefix = argv[3];
        ofstream ix(prefix + ".index.bin", ios::binary);
        ix.exceptions(ios::failbit | ios::badbit);
        ix.write((char *)index.data(), 4 * n);
        ix.close();
        size_t bytes = 64 + count * 2208;
        int fd = open((prefix + ".bin").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0 || posix_fallocate(fd, 0, bytes))
            throw runtime_error("cannot reserve complete compact output");
        auto *base = (uint64_t *)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED)
            throw runtime_error("map output");
        uint64_t head[8] = {0x51455854434d5031ULL, count, n, input.p[2], 2925, 46, 3, 2208};
        memcpy(base, head, 64);
        omp_set_num_threads(stoi(argv[4]));
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++)
            if (index[i] >= 0) {
                const auto &a = src[i];
                auto *out = base + 8 + 276 * size_t(index[i]);
                CoverMatrix transpose = cover_transpose27(a.matrix);
                MatTable vt((const uint32_t *)&transpose);
                action(vt, a.features.data() + 184, out);
                auto inv = cover_inverse27(a.matrix, p);
                MatTable it((const uint32_t *)&inv);
                action(it, a.features.data(), out + 92);
                action(it, a.features.data() + 92, out + 184);
            }
        if (msync(base, bytes, MS_SYNC) || fsync(fd))
            throw runtime_error("sync output");
        munmap(base, bytes);
        close(fd);
        cout << "{\"complete\":true,\"original_records\":" << n << ",\"compact_records\":" << count
             << ",\"record_bytes\":2208,\"compact_bytes\":" << bytes << ",\"seconds\":"
             << chrono::duration<double>(chrono::steady_clock::now() - start).count() << "}\n";
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << "\n";
        return 2;
    }
}
