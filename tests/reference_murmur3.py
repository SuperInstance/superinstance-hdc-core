#!/usr/bin/env python3
"""MurmurHash3 x64_128, written from the standard algorithm (Austin Appleby,
public domain). It does not call the Rust code. It first checks itself against
SMHasher's published verification value, then prints the vectors used in
tests/murmur3.rs."""

M = (1 << 64) - 1
C1, C2 = 0x87C37B91114253D5, 0x4CF5AD432745937F


def rotl(x, r):
    return ((x << r) | (x >> (64 - r))) & M


def fmix(k):
    k ^= k >> 33
    k = k * 0xFF51AFD7ED558CCD & M
    k ^= k >> 33
    k = k * 0xC4CEB9FE1A85EC53 & M
    return k ^ (k >> 33)


def mix1(k):
    return rotl(k * C1 & M, 31) * C2 & M


def mix2(k):
    return rotl(k * C2 & M, 33) * C1 & M


def x64_128(data, seed):
    h1 = h2 = seed
    end = len(data) // 16 * 16
    for i in range(0, end, 16):
        h1 ^= mix1(int.from_bytes(data[i:i + 8], "little"))
        h1 = ((rotl(h1, 27) + h2) * 5 + 0x52DCE729) & M
        h2 ^= mix2(int.from_bytes(data[i + 8:i + 16], "little"))
        h2 = ((rotl(h2, 31) + h1) * 5 + 0x38495AB5) & M
    tail = data[end:]
    if len(tail) > 8:
        h2 ^= mix2(int.from_bytes(tail[8:], "little"))
    if tail:
        h1 ^= mix1(int.from_bytes(tail[:8], "little"))
    h1 ^= len(data)
    h2 ^= len(data)
    h1 = (h1 + h2) & M
    h2 = (h2 + h1) & M
    h1, h2 = fmix(h1), fmix(h2)
    h1 = (h1 + h2) & M
    h2 = (h2 + h1) & M
    return h1, h2


def verification():
    out = b""
    for i in range(256):
        h1, h2 = x64_128(bytes(range(i)), 256 - i)
        out += h1.to_bytes(8, "little") + h2.to_bytes(8, "little")
    return x64_128(out, 0)[0] & 0xFFFFFFFF


if __name__ == "__main__":
    assert verification() == 0x6384BA69, hex(verification())
    text = "The quick brown fox jumps over the lazy dog, twice: héllo"
    data = text.encode()
    for n in list(range(0, 34)) + [len(data)]:
        # cut only on character boundaries
        try:
            data[:n].decode()
        except UnicodeDecodeError:
            continue
        for seed in (0, 0xDEADBEEF, 0xFFFFFFFFFFFFFFFF):
            print(f"    ({n}, 0x{seed:X}, 0x{x64_128(data[:n], seed)[0]:016X}),")
