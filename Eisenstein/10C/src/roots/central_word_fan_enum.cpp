#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
using namespace std;
static_assert(numeric_limits<long double>::digits >= 53);
const int N = 22;
long double U[N][N], D[N];
long long B[N][N];
int M[N], x[N];
int targetnorm = 2;
unsigned long long nodes = 0, shorts = 0, roots = 0;
ofstream out;
void rec(int i, long double budget) {
    ++nodes;
    if (i < 0) {
        ++shorts;
        long long norm = 0;
        for (int j = 0; j < N; j++)
            for (int k = 0; k < N; k++)
                norm += (long long)x[j] * B[j][k] * x[k];
        if (norm == targetnorm) {
            ++roots;
            for (int j = 0; j < N; j++)
                out << x[j] << ' ';
            out << '\n';
        }
        return;
    }
    long double off = 0;
    for (int j = i + 1; j < N; j++)
        off += U[i][j] * x[j];
    long double rad = sqrtl(max((long double)0, budget / D[i]));
    int lo = max(-M[i], (int)floorl(-off - rad) - 1), hi = min(M[i], (int)ceill(-off + rad) + 1);
    for (int z = lo; z <= hi; z++) {
        long double loss = D[i] * (z + off) * (z + off);
        if (loss <= budget) {
            x[i] = z;
            rec(i - 1, budget - loss);
        }
    }
}
int main(int argc, char **argv) {
    ifstream in(argv[1]);
    out.open(argv[2]);
    for (int i = 0; i < N; i++)
        in >> M[i];
    for (int i = 0; i < N; i++)
        in >> D[i];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            in >> U[i][j];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            in >> B[i][j];
    if (argc > 3)
        targetnorm = stoi(argv[3]);
    rec(N - 1, argc > 4 ? stold(argv[4]) : 4.200001L);
    cout << nodes << ' ' << shorts << ' ' << roots << endl;
}