#pragma once

// Minimal SHA-1 (FIPS 180-1), single header, for parity diagnostics only
// (engine input-blob fingerprint printed to stderr; NOT a security primitive).
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

inline void sha1(const void* data, size_t len, unsigned char digest[20]) {
    const size_t k_block = 64;
    uint32_t h[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
    const unsigned char* msg = static_cast<const unsigned char*>(data);

    size_t padded = ((len + 1 + 8 + k_block - 1) / k_block) * k_block;
    std::vector<unsigned char> buf(padded, 0);
    if (len) {
        std::memcpy(buf.data(), msg, len);
    }
    buf[len] = 0x80;
    uint64_t bits = static_cast<uint64_t>(len) * 8;
    for (int i = 0; i < 8; ++i) {
        buf[padded - 1 - i] = static_cast<unsigned char>((bits >> (8 * i)) & 0xFF);
    }

    for (size_t off = 0; off < padded; off += k_block) {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(buf[off + 4 * i]) << 24) | (uint32_t(buf[off + 4 * i + 1]) << 16) |
                   (uint32_t(buf[off + 4 * i + 2]) << 8) | uint32_t(buf[off + 4 * i + 3]);
        }
        for (int i = 16; i < 80; ++i) {
            uint32_t x = w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16];
            w[i] = (x << 1) | (x >> 31);
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k;
            if (i < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999u;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1u;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCu;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6u;
            }
            uint32_t tmp = (a << 5 | a >> 27) + f + e + k + w[i];
            e = d;
            d = c;
            c = (b << 30 | b >> 2);
            b = a;
            a = tmp;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
    }
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 4; ++j) {
            digest[4 * i + j] = static_cast<unsigned char>((h[i] >> (24 - 8 * j)) & 0xFF);
        }
    }
}

inline std::string sha1_hex(const void* data, size_t len) {
    static const char* hexd = "0123456789abcdef";
    unsigned char d[20];
    sha1(data, len, d);
    std::string s;
    s.reserve(40);
    for (int i = 0; i < 20; ++i) {
        s += hexd[d[i] >> 4];
        s += hexd[d[i] & 0xF];
    }
    return s;
}
