#include "../../finite/exterior3_cover.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <omp.h>
using namespace std;
struct InvRecord {
    CoverMatrix matrix;
    array<uint64_t, 184> U;
};
static_assert(sizeof(InvRecord) == 1688);
int main(int argc, char **argv) {
    assert(argc == 5);
    auto start = chrono::steady_clock::now();
    int fd = open(argv[1], O_RDONLY);
    assert(fd >= 0);
    struct stat st;
    assert(!fstat(fd, &st));
    auto *in = (uint64_t *)mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    assert(in != MAP_FAILED && in[0] == 0x5145585441525231ULL && in[7] == 2432);
    size_t count = in[1];
    assert(size_t(st.st_size) == 64 + count * 2432);
    auto *src = (const CoverValue *)(in + 8);
    ifstream sf(argv[2], ios::binary);
    sf.seekg(64);
    array<int32_t, 27> p;
    sf.read((char *)p.data(), 108);
    assert(sf);
    int of = open(argv[3], O_RDWR | O_CREAT | O_TRUNC, 0600);
    size_t bytes = 64 + count * sizeof(InvRecord);
    assert(of >= 0 && !ftruncate(of, bytes));
    auto *base = (uint64_t *)mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, of, 0);
    assert(base != MAP_FAILED);
    uint64_t head[8] = {0x51455854494e5655ULL, count, in[2], 27, 2925, 46, 2, sizeof(InvRecord)};
    memcpy(base, head, 64);
    auto *out = (InvRecord *)(base + 8);
    uint64_t actual = 0, identity = 0, involutions = 0;
    omp_set_num_threads(stoi(argv[4]));
#pragma omp parallel for schedule(static) reduction(+ : actual, identity, involutions)
    for (size_t i = 0; i < count; i++) {
        const auto &a = src[i];
        auto &b = out[i];
        b.matrix = cover_inverse27(a.matrix, p);
        if (cover_scalar27(a.matrix)) {
            b.U.fill(0);
            identity++;
        } else if (cover_equal27(a.matrix, b.matrix)) {
            memcpy(b.U.data(), a.features.data(), 1472);
            involutions++;
        } else {
            MatTable t((const uint32_t *)&b.matrix);
            action(t, a.features.data(), b.U.data());
            action(t, a.features.data() + 92, b.U.data() + 92);
            actual += 2;
        }
    }
    assert(!msync(base, bytes, MS_SYNC));
    munmap(base, bytes);
    munmap(in, st.st_size);
    close(fd);
    close(of);
    double seconds = chrono::duration<double>(chrono::steady_clock::now() - start).count();
    cout << "{\"complete\":true,\"records\":" << count << ",\"identity_records\":" << identity
         << ",\"involution_records\":" << involutions << ",\"exterior_vector_actions\":" << actual
         << ",\"record_size\":1688,\"bytes\":" << bytes << ",\"seconds\":" << seconds << "}\n";
}
