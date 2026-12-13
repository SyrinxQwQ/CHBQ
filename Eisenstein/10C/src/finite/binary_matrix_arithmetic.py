"""Bit-packed exact GF(2) matrix arithmetic, backed by the local C++ source."""

from pathlib import Path
import ctypes
import numpy as np

ROOT = Path(__file__).parent
native = ctypes.CDLL(str(ROOT / "binary_matrices.so"))
u64 = np.ctypeslib.ndpointer(dtype=np.uint64, ndim=2, flags="C_CONTIGUOUS")
native.binary_multiply.argtypes = (u64, u64, u64, ctypes.c_int)
native.binary_multiply.restype = None
native.binary_inverse.argtypes = (u64, u64, ctypes.c_int)
native.binary_inverse.restype = ctypes.c_int
native.binary_rank.argtypes = (u64, ctypes.c_int)
native.binary_rank.restype = ctypes.c_int


def pack(a):
    n = len(a)
    w = (n + 63) // 64
    data = np.zeros((n, w * 8), dtype=np.uint8)
    b = np.packbits(a & 1, axis=1, bitorder="little")
    data[:, : b.shape[1]] = b
    return np.ascontiguousarray(data.view(np.uint64))


def unpack(a):
    return np.unpackbits(a.view(np.uint8), axis=1, bitorder="little")[:, : len(a)]


def eye(n):
    return pack(np.eye(n, dtype=np.uint8))


def mm(a, b):
    assert a.shape == b.shape
    out = np.empty_like(a)
    native.binary_multiply(a, b, out, len(a))
    return out


def inv(a):
    out = np.empty_like(a)
    assert native.binary_inverse(a, out, len(a)) == 1
    return out


def rank(a):
    return int(native.binary_rank(a, len(a)))


def power(a, n):
    out = eye(len(a))
    while n:
        if n & 1:
            out = mm(out, a)
        a = mm(a, a)
        n >>= 1
    return out


def word(w, table):
    out = eye(len(next(iter(table.values()))))
    for t in w:
        out = mm(out, table[t])
    return out


def read_atlas(name):
    raw = (ROOT / (name + ".m1")).read_bytes()
    header, body = raw.split(b"\n", 1)
    field, n, k = map(int, header.split()[1:])
    assert field == 2 and n == k
    out = []
    for i in [1, 2]:
        ascii_data = (ROOT / (name + f".m{i}")).read_bytes().split(b"\n", 1)[1]
        values = np.frombuffer(ascii_data, dtype=np.uint8)
        values = values[(values == 48) | (values == 49)] - 48
        assert len(values) == n * n
        dense = values.reshape(n, n)
        binary = (ROOT / (name + f".b{i}")).read_bytes()
        bh = np.frombuffer(binary[:12], dtype="<u4")
        assert list(bh) == [2, n, n]
        bytes_rows = np.frombuffer(binary[12:], dtype=np.uint8).reshape(n, (n + 7) // 8)
        other = np.unpackbits(bytes_rows, axis=1, bitorder="big")[:, :n]
        assert np.array_equal(other, dense), "Meataxe ASCII/binary mismatch"
        out.append(pack(dense))
    return out


if __name__ == "__main__":
    import e6_finite_model as m

    rng = np.random.default_rng(20261213)
    for n in [7, 27, 78]:
        a = rng.integers(0, 2, (n, n), dtype=np.uint8)
        b = rng.integers(0, 2, (n, n), dtype=np.uint8)
        assert np.array_equal(unpack(mm(pack(a), pack(b))), (a @ b) & 1)
        assert rank(pack(a)) == m.rank(a)
        # Elementary transvections give a guaranteed invertible example.
        g = np.eye(n, dtype=np.uint8)
        for _ in range(3 * n):
            i, j = rng.choice(n, 2, replace=False)
            g[i] ^= g[j]
        assert np.array_equal(unpack(inv(pack(g))), m.inverse(g))
    print("Native GF2 multiplication/inverse/rank verified against NumPy exact arithmetic.")
    a, b = read_atlas("4TE62G1-f2r1706B0")
    I = eye(1706)
    print("ASCII and binary ATLAS matrices agree entrywise.")
    print("A squared rank minus I", rank(power(a, 2) ^ I))
    print("B cubed rank minus I", rank(power(b, 3) ^ I))
    print("(AB)^19 rank minus I", rank(power(mm(a, b), 19) ^ I))
    print(
        "(ABABABB)^33 rank minus I", rank(power(word([1, 2, 1, 2, 1, 2, 2], {1: a, 2: b}), 33) ^ I)
    )
