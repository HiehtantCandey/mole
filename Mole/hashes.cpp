#include "hashes.h"
#include "sha256.h"
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <ios>
#include <sstream>

namespace {

inline std::uint32_t rotl32(std::uint32_t x, std::uint32_t n) {
  n &= 31u;
  return n == 0 ? x : (x << n) | (x >> (32u - n));
}

constexpr std::uint32_t kMd5T[64] = {
    0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au,
    0xa8304613u, 0xfd469501u, 0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
    0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u, 0xf61e2562u, 0xc040b340u,
    0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
    0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u,
    0x676f02d9u, 0x8d2a4c8au, 0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
    0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u, 0x289b7ec6u, 0xeaa127fau,
    0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
    0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u,
    0xffeff47du, 0x85845dd1u, 0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
    0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u};

constexpr std::uint32_t kMd5S[64] = {
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};

void md5_transform(std::uint32_t state[4], const std::uint8_t block[64]) {
  std::uint32_t m[16];
  for (int i = 0; i < 16; ++i) {
    m[i] = static_cast<std::uint32_t>(block[i * 4]) |
           (static_cast<std::uint32_t>(block[i * 4 + 1]) << 8) |
           (static_cast<std::uint32_t>(block[i * 4 + 2]) << 16) |
           (static_cast<std::uint32_t>(block[i * 4 + 3]) << 24);
  }

  std::uint32_t a = state[0];
  std::uint32_t b = state[1];
  std::uint32_t c = state[2];
  std::uint32_t d = state[3];

  for (int i = 0; i < 64; ++i) {
    std::uint32_t f = 0;
    int g = 0;
    if (i < 16) {
      f = (b & c) | ((~b) & d);
      g = i;
    } else if (i < 32) {
      f = (d & b) | ((~d) & c);
      g = (5 * i + 1) % 16;
    } else if (i < 48) {
      f = b ^ c ^ d;
      g = (3 * i + 5) % 16;
    } else {
      f = c ^ (b | (~d));
      g = (7 * i) % 16;
    }
    std::uint32_t temp = d;
    d = c;
    c = b;
    b = b + rotl32(a + f + kMd5T[i] + m[g], kMd5S[i]);
    a = temp;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
}

void sha1_transform(std::uint32_t state[5], const std::uint8_t block[64]) {
  std::uint32_t w[80];
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
           (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
           (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
           static_cast<std::uint32_t>(block[i * 4 + 3]);
  }
  for (int i = 16; i < 80; ++i) {
    w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
  }

  std::uint32_t a = state[0];
  std::uint32_t b = state[1];
  std::uint32_t c = state[2];
  std::uint32_t d = state[3];
  std::uint32_t e = state[4];

  for (int i = 0; i < 80; ++i) {
    std::uint32_t f = 0;
    std::uint32_t k = 0;
    if (i < 20) {
      f = (b & c) | ((~b) & d);
      k = 0x5a827999u;
    } else if (i < 40) {
      f = b ^ c ^ d;
      k = 0x6ed9eba1u;
    } else if (i < 60) {
      f = (b & c) | (b & d) | (c & d);
      k = 0x8f1bbcdcu;
    } else {
      f = b ^ c ^ d;
      k = 0xca62c1d6u;
    }
    std::uint32_t temp = rotl32(a, 5) + f + e + k + w[i];
    e = d;
    d = c;
    c = rotl32(b, 30);
    b = a;
    a = temp;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
}

} // namespace

bool parse_hash_algo(const std::string &name, HashAlgo &out) {
  std::string lower;
  lower.reserve(name.size());
  for (std::size_t i = 0; i < name.size(); ++i) {
    lower.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(name[i]))));
  }
  if (lower == "md5") {
    out = HashAlgo::MD5;
    return true;
  }
  if (lower == "sha1" || lower == "sha-1") {
    out = HashAlgo::SHA1;
    return true;
  }
  if (lower == "sha256" || lower == "sha-256") {
    out = HashAlgo::SHA256;
    return true;
  }
  return false;
}

bool detect_hash_algo(const std::string &hex, HashAlgo &out) {
  if (hex.size() == 32) {
    out = HashAlgo::MD5;
    return true;
  }
  if (hex.size() == 40) {
    out = HashAlgo::SHA1;
    return true;
  }
  if (hex.size() == 64) {
    out = HashAlgo::SHA256;
    return true;
  }
  return false;
}

const char *algo_name(HashAlgo algo) {
  switch (algo) {
  case HashAlgo::MD5:
    return "md5";
  case HashAlgo::SHA1:
    return "sha1";
  case HashAlgo::SHA256:
    return "sha256";
  }
  return "sha256";
}

std::size_t algo_hex_len(HashAlgo algo) {
  switch (algo) {
  case HashAlgo::MD5:
    return 32;
  case HashAlgo::SHA1:
    return 40;
  case HashAlgo::SHA256:
    return 64;
  }
  return 64;
}

std::string md5(const std::string &input) {
  std::uint32_t state[4] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u};
  const std::size_t len = input.size();
  std::size_t offset = 0;
  std::uint8_t block[64];

  while (len - offset >= 64) {
    std::memcpy(block, input.data() + offset, 64);
    md5_transform(state, block);
    offset += 64;
  }

  std::size_t rem = len - offset;
  std::memset(block, 0, sizeof(block));
  if (rem > 0) {
    std::memcpy(block, input.data() + offset, rem);
  }
  block[rem] = 0x80;
  if (rem >= 56) {
    md5_transform(state, block);
    std::memset(block, 0, sizeof(block));
  }

  std::uint64_t bitlen = static_cast<std::uint64_t>(len) * 8ULL;
  for (int i = 0; i < 8; ++i) {
    block[56 + i] = static_cast<std::uint8_t>((bitlen >> (8 * i)) & 0xffu);
  }
  md5_transform(state, block);

  std::ostringstream ss;
  ss << std::hex << std::setfill('0');
  for (int i = 0; i < 4; ++i) {
    for (int b = 0; b < 4; ++b) {
      ss << std::setw(2) << ((state[i] >> (8 * b)) & 0xffu);
    }
  }
  return ss.str();
}

std::string sha1(const std::string &input) {
  std::uint32_t state[5] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u,
                            0xc3d2e1f0u};
  const std::size_t len = input.size();
  std::size_t offset = 0;
  std::uint8_t block[64];

  while (len - offset >= 64) {
    std::memcpy(block, input.data() + offset, 64);
    sha1_transform(state, block);
    offset += 64;
  }

  std::size_t rem = len - offset;
  std::memset(block, 0, sizeof(block));
  if (rem > 0) {
    std::memcpy(block, input.data() + offset, rem);
  }
  block[rem] = 0x80;
  if (rem >= 56) {
    sha1_transform(state, block);
    std::memset(block, 0, sizeof(block));
  }

  std::uint64_t bitlen = static_cast<std::uint64_t>(len) * 8ULL;
  for (int i = 0; i < 8; ++i) {
    block[63 - i] = static_cast<std::uint8_t>((bitlen >> (8 * i)) & 0xffu);
  }
  sha1_transform(state, block);

  std::ostringstream ss;
  ss << std::hex << std::setfill('0');
  for (int i = 0; i < 5; ++i) {
    ss << std::setw(8) << state[i];
  }
  return ss.str();
}

std::string compute_hash(HashAlgo algo, const std::string &input) {
  switch (algo) {
  case HashAlgo::MD5:
    return md5(input);
  case HashAlgo::SHA1:
    return sha1(input);
  case HashAlgo::SHA256:
    return sha256(input);
  }
  return sha256(input);
}
