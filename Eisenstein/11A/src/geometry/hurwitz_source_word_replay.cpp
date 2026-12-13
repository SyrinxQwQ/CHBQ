// Check only the fixed exported relation witnesses, without rerunning a search.
// Each SLP root must occur in the full-cell or event-relation certificate.
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using namespace std;
struct Node {
    int32_t a, b;
    uint64_t length;
    int32_t parity;
};
vector<int> least_rotation(const vector<int> &v) {
    if (v.empty())
        return v;
    int n = v.size(), i = 0, j = 1, k = 0;
    while (i < n && j < n && k < n) {
        int a = v[(i + k) % n], b = v[(j + k) % n];
        if (a == b) {
            k++;
            continue;
        }
        if (a > b) {
            i += k + 1;
            if (i == j)
                i++;
        } else {
            j += k + 1;
            if (i == j)
                j++;
        }
        k = 0;
    }
    int s = min(i, j);
    vector<int> w(v.begin() + s, v.end());
    w.insert(w.end(), v.begin(), v.begin() + s);
    return w;
}
vector<int> canonical(vector<int> v) {
    vector<int> w;
    for (int a : v) {
        if (!w.empty() && w.back() == -a)
            w.pop_back();
        else
            w.push_back(a);
    }
    int lo = 0, hi = w.size();
    while (hi - lo > 1 && w[lo] == -w[hi - 1]) {
        lo++;
        hi--;
    }
    w = vector<int>(w.begin() + lo, w.begin() + hi);
    auto a = least_rotation(w);
    reverse(w.begin(), w.end());
    for (int &x : w)
        x = -x;
    return min(a, least_rotation(w));
}
int main(int argc, char **argv) {
    assert(argc == 3);
    auto started = chrono::steady_clock::now();
    string p = argv[1];
    ifstream f(p + ".slp", ios::binary);
    uint64_t head[3];
    f.read((char *)head, 24);
    assert(head[0] == 0x515750534c503032ULL && head[1] == 34);
    vector<Node> a(head[2]);
    for (auto &x : a) {
        f.read((char *)&x.a, 4);
        f.read((char *)&x.b, 4);
        f.read((char *)&x.length, 8);
        f.read((char *)&x.parity, 4);
    }
    assert(f.good());
    vector<uint8_t> allowed(a.size(), 0);
    ifstream e(p + ".event_relators", ios::binary);
    while (e) {
        int x[3];
        e.read((char *)x, 12);
        if (!e)
            break;
        assert(abs(x[0]) < (int)a.size());
        allowed[abs(x[0])] = 1;
    }
    ifstream c(p + ".full_cells", ios::binary);
    assert(c.good());
    while (c) {
        int x[4];
        c.read((char *)x, 16);
        if (!c)
            break;
        assert(abs(x[0]) < (int)a.size());
        allowed[abs(x[0])] = 1;
    }
    ifstream q(argv[2], ios::binary);
    uint32_t count;
    q.read((char *)&count, 4);
    assert(q.good());
    uint64_t expanded = 0;
    vector<int> todo, w;
    for (uint32_t k = 0; k < count; k++) {
        int root, len;
        q.read((char *)&root, 4);
        q.read((char *)&len, 4);
        assert(q.good() && root && abs(root) < (int)a.size() && allowed[abs(root)] && len >= 0 &&
               len <= 10000);
        assert(a[abs(root)].length <= 100000);
        vector<int> expect(len);
        q.read((char *)expect.data(), 4 * len);
        assert(q.good());
        todo = {root};
        w.clear();
        while (!todo.empty()) {
            int x = todo.back();
            todo.pop_back();
            if (!x)
                continue;
            if (abs(x) <= 34) {
                expanded++;
                if (!w.empty() && w.back() == -x)
                    w.pop_back();
                else
                    w.push_back(x);
            } else {
                auto n = a[abs(x)];
                assert(abs(n.a) < abs(x) && abs(n.b) < abs(x));
                if (x > 0) {
                    todo.push_back(n.b);
                    todo.push_back(n.a);
                } else {
                    todo.push_back(-n.a);
                    todo.push_back(-n.b);
                }
            }
        }
        assert(canonical(w) == canonical(expect));
    }
    char extra;
    assert(!q.read(&extra, 1));
    double secs = chrono::duration<double>(chrono::steady_clock::now() - started).count();
    cout << "PASS " << count << " fixed source relation words; " << expanded
         << " exact expanded signed letters; " << secs << " seconds" << endl;
}
