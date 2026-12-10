#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {
constexpr std::size_t kMaxBaseLen = 64;
constexpr std::size_t kMaxMaskLen = 64;
constexpr std::size_t kMaxCandidateLen = 84;
constexpr std::size_t kMaxCharsetLen = 128;
constexpr int kThreadsPerBlock = 256;

enum class HashAlgo { MD5 = 0, SHA1 = 1, SHA256 = 2 };
} // namespace

// ---------- SHA-256 & MD5 constants ----------
__constant__ uint32_t K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

__constant__ uint32_t kMd5T[64] = {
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

__constant__ uint32_t kMd5S[64] = {
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};

// Pattern & target state in constant memory
__constant__ char g_base[64];
__constant__ int g_baseLen;
__constant__ int g_padWidth;
__constant__ char g_charset[128];
__constant__ int g_charsetLen;
__constant__ char g_maskChars[64][128];
__constant__ int g_maskLens[64];
__constant__ uint32_t g_target[8];

__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) {
  n &= 31u;
  return n == 0 ? x : (x >> n) | (x << (32u - n));
}

__device__ __forceinline__ uint32_t rotl(uint32_t x, uint32_t n) {
  n &= 31u;
  return n == 0 ? x : (x << n) | (x >> (32u - n));
}

__device__ __forceinline__ void md5_compress(uint32_t h[4],
                                             const uint8_t block[64]) {
  uint32_t m[16];
  for (int i = 0; i < 16; i++) {
    m[i] = static_cast<uint32_t>(block[i * 4]) |
           (static_cast<uint32_t>(block[i * 4 + 1]) << 8) |
           (static_cast<uint32_t>(block[i * 4 + 2]) << 16) |
           (static_cast<uint32_t>(block[i * 4 + 3]) << 24);
  }
  uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
  for (int i = 0; i < 64; i++) {
    uint32_t f = 0;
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
    uint32_t temp = d;
    d = c;
    c = b;
    b = b + rotl(a + f + kMd5T[i] + m[g], kMd5S[i]);
    a = temp;
  }
  h[0] += a;
  h[1] += b;
  h[2] += c;
  h[3] += d;
}

__device__ __forceinline__ bool md5_matches_target(const char *msg, int len) {
  uint32_t h[4] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u};
  uint8_t block[64];
  int offset = 0;
  while (len - offset >= 64) {
    for (int i = 0; i < 64; i++)
      block[i] = static_cast<uint8_t>(msg[offset + i]);
    md5_compress(h, block);
    offset += 64;
  }

  int rem = len - offset;
  for (int i = 0; i < rem; i++)
    block[i] = static_cast<uint8_t>(msg[offset + i]);
  block[rem] = 0x80;
  if (rem >= 56) {
    for (int i = rem + 1; i < 64; i++)
      block[i] = 0x00;
    md5_compress(h, block);
    for (int i = 0; i < 56; i++)
      block[i] = 0x00;
  } else {
    for (int i = rem + 1; i < 56; i++)
      block[i] = 0x00;
  }

  uint64_t bitlen = static_cast<uint64_t>(len) * 8ULL;
  for (int i = 0; i < 8; i++)
    block[56 + i] = static_cast<uint8_t>((bitlen >> (8 * i)) & 0xffu);
  md5_compress(h, block);

#pragma unroll
  for (int i = 0; i < 4; i++) {
    if (h[i] != g_target[i]) {
      return false;
    }
  }
  return true;
}

__device__ __forceinline__ void sha1_compress(uint32_t h[5],
                                              const uint8_t block[64]) {
  uint32_t w[80];
  for (int i = 0; i < 16; i++) {
    w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
           (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
           (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
           static_cast<uint32_t>(block[i * 4 + 3]);
  }
  for (int i = 16; i < 80; i++) {
    w[i] = rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
  }

  uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
  for (int i = 0; i < 80; i++) {
    uint32_t f = 0;
    uint32_t k = 0;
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
    uint32_t temp = rotl(a, 5) + f + e + k + w[i];
    e = d;
    d = c;
    c = rotl(b, 30);
    b = a;
    a = temp;
  }

  h[0] += a;
  h[1] += b;
  h[2] += c;
  h[3] += d;
  h[4] += e;
}

__device__ __forceinline__ bool sha1_matches_target(const char *msg, int len) {
  uint32_t h[5] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u,
                   0xc3d2e1f0u};
  uint8_t block[64];
  int offset = 0;
  while (len - offset >= 64) {
    for (int i = 0; i < 64; i++)
      block[i] = static_cast<uint8_t>(msg[offset + i]);
    sha1_compress(h, block);
    offset += 64;
  }

  int rem = len - offset;
  for (int i = 0; i < rem; i++)
    block[i] = static_cast<uint8_t>(msg[offset + i]);
  block[rem] = 0x80;
  if (rem >= 56) {
    for (int i = rem + 1; i < 64; i++)
      block[i] = 0x00;
    sha1_compress(h, block);
    for (int i = 0; i < 56; i++)
      block[i] = 0x00;
  } else {
    for (int i = rem + 1; i < 56; i++)
      block[i] = 0x00;
  }

  uint64_t bitlen = static_cast<uint64_t>(len) * 8ULL;
  for (int i = 0; i < 8; i++)
    block[63 - i] = static_cast<uint8_t>((bitlen >> (8 * i)) & 0xffu);
  sha1_compress(h, block);

#pragma unroll
  for (int i = 0; i < 5; i++) {
    if (h[i] != g_target[i]) {
      return false;
    }
  }
  return true;
}

__device__ __forceinline__ void sha256_compress(uint32_t h[8],
                                                const uint8_t block[64]) {
  uint32_t w[64];
  for (int i = 0; i < 16; i++) {
    w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
           (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
           (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
           static_cast<uint32_t>(block[i * 4 + 3]);
  }
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }

  uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
  uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];

  for (int i = 0; i < 64; i++) {
    uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    uint32_t ch = (e & f) ^ (~e & g);
    uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
    uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t temp2 = S0 + maj;
    hh = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }

  h[0] += a;
  h[1] += b;
  h[2] += c;
  h[3] += d;
  h[4] += e;
  h[5] += f;
  h[6] += g;
  h[7] += hh;
}

__device__ __forceinline__ bool sha256_matches_target(const char *msg,
                                                      int len) {
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t block[64];
  int offset = 0;
  while (len - offset >= 64) {
    for (int i = 0; i < 64; i++)
      block[i] = static_cast<uint8_t>(msg[offset + i]);
    sha256_compress(h, block);
    offset += 64;
  }

  int rem = len - offset;
  for (int i = 0; i < rem; i++)
    block[i] = static_cast<uint8_t>(msg[offset + i]);
  block[rem] = 0x80;
  if (rem >= 56) {
    for (int i = rem + 1; i < 64; i++)
      block[i] = 0x00;
    sha256_compress(h, block);
    for (int i = 0; i < 56; i++)
      block[i] = 0x00;
  } else {
    for (int i = rem + 1; i < 56; i++)
      block[i] = 0x00;
  }

  uint64_t bitlen = static_cast<uint64_t>(len) * 8ULL;
  for (int i = 0; i < 8; i++)
    block[63 - i] = static_cast<uint8_t>((bitlen >> (8 * i)) & 0xffu);
  sha256_compress(h, block);

#pragma unroll
  for (int i = 0; i < 8; i++) {
    if (h[i] != g_target[i]) {
      return false;
    }
  }
  return true;
}

__device__ __forceinline__ bool hash_matches_target(int algo, const char *msg,
                                                    int len) {
  if (algo == 0)
    return md5_matches_target(msg, len);
  if (algo == 1)
    return sha1_matches_target(msg, len);
  return sha256_matches_target(msg, len);
}

__device__ __forceinline__ int append_decimal(char *dst, uint64_t number,
                                              int padWidth) {
  char digits[20];
  int dcount = 0;
  uint64_t n = number;
  if (n == 0) {
    digits[dcount++] = '0';
  }
  while (n > 0) {
    digits[dcount++] = static_cast<char>('0' + (n % 10));
    n /= 10;
  }
  while (dcount < padWidth && dcount < 20) {
    digits[dcount++] = '0';
  }
  for (int i = 0; i < dcount; i++)
    dst[i] = digits[dcount - 1 - i];
  return dcount;
}

__global__ void crackNumericKernel(int algo, uint64_t batchStart,
                                   uint64_t batchCount, int *foundFlag,
                                   uint64_t *foundValue) {
  uint64_t idx =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= batchCount)
    return;

  uint64_t number = batchStart + idx;

  char msg[84];
  int len = g_baseLen;
  for (int i = 0; i < g_baseLen; i++)
    msg[i] = g_base[i];
  len += append_decimal(msg + len, number, g_padWidth);

  if (hash_matches_target(algo, msg, len)) {
    if (atomicCAS(foundFlag, 0, 1) == 0) {
      *foundValue = number;
    }
  }
}

__global__ void crackCharsetKernel(int algo, uint64_t batchStart,
                                   uint64_t batchCount, int suffixLen,
                                   int *foundFlag, uint64_t *foundValue) {
  uint64_t idx =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= batchCount)
    return;

  uint64_t comboIndex = batchStart + idx;

  char msg[84];
  for (int i = 0; i < g_baseLen; i++)
    msg[i] = g_base[i];

  uint64_t tmp = comboIndex;
  const uint64_t baseSize = static_cast<uint64_t>(g_charsetLen);
  for (int pos = suffixLen - 1; pos >= 0; --pos) {
    msg[g_baseLen + pos] = g_charset[tmp % baseSize];
    tmp /= baseSize;
  }

  if (hash_matches_target(algo, msg, g_baseLen + suffixLen)) {
    if (atomicCAS(foundFlag, 0, 1) == 0) {
      *foundValue = comboIndex;
    }
  }
}

__global__ void crackHybridKernel(int algo, uint64_t batchStart,
                                  uint64_t batchCount, int alphaLen,
                                  uint64_t alphaStart, uint64_t numStart,
                                  uint64_t numCount, int hasNum,
                                  int *foundFlag, uint64_t *foundValue) {
  uint64_t idx =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= batchCount)
    return;

  uint64_t comboIndex = batchStart + idx;
  uint64_t alphaOffset = hasNum ? (comboIndex / numCount) : comboIndex;
  uint64_t numOffset = hasNum ? (comboIndex % numCount) : 0ULL;
  uint64_t alphaIndex = alphaStart + alphaOffset;

  char msg[84];
  int len = g_baseLen;
  for (int i = 0; i < g_baseLen; i++)
    msg[i] = g_base[i];

  const uint64_t baseSize = static_cast<uint64_t>(g_charsetLen);
  uint64_t tmp = alphaIndex;
  for (int pos = alphaLen - 1; pos >= 0; --pos) {
    msg[len + pos] = g_charset[tmp % baseSize];
    tmp /= baseSize;
  }
  len += alphaLen;

  if (hasNum) {
    len += append_decimal(msg + len, numStart + numOffset, g_padWidth);
  }

  if (hash_matches_target(algo, msg, len)) {
    if (atomicCAS(foundFlag, 0, 1) == 0) {
      *foundValue = comboIndex;
    }
  }
}

__global__ void crackMaskKernel(int algo, uint64_t batchStart,
                                uint64_t batchCount, int maskLen,
                                int *foundFlag, uint64_t *foundValue) {
  uint64_t idx =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= batchCount)
    return;

  uint64_t comboIndex = batchStart + idx;
  char msg[84];
  uint64_t tmp = comboIndex;
  for (int pos = maskLen - 1; pos >= 0; --pos) {
    uint64_t csLen = static_cast<uint64_t>(g_maskLens[pos]);
    msg[pos] = g_maskChars[pos][tmp % csLen];
    tmp /= csLen;
  }

  if (hash_matches_target(algo, msg, maskLen)) {
    if (atomicCAS(foundFlag, 0, 1) == 0) {
      *foundValue = comboIndex;
    }
  }
}

// ---------- host side ----------
namespace {

struct ParsedRange {
  std::string base;
  uint64_t start = 0;
  uint64_t end = 0;
  std::size_t padWidth = 0;
};

struct AlphaRangeSpec {
  std::string charset;
  std::size_t minLen = 0;
  std::size_t maxLen = 0;
  bool hasExplicitBounds = false;
  uint64_t startIndex = 0;
  uint64_t endIndex = 0;
};

template <typename T> struct CudaDeleter {
  T *ptr = nullptr;
  ~CudaDeleter() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
};

struct CudaEventGuard {
  cudaEvent_t ev = nullptr;
  ~CudaEventGuard() {
    if (ev != nullptr) {
      cudaEventDestroy(ev);
    }
  }
};

void print_usage(FILE *stream) {
  std::fprintf(
      stream,
      "Usage:\n"
      "  mole_gpu [-i|--interactive]\n"
      "  mole_gpu [-u <user>] [--algo md5|sha1|sha256] -p <base1-base9999> "
      "--hash <hex> [--live] [--batch N]\n"
      "  mole_gpu [-u <user>] [--algo md5|sha1|sha256] [-p <prefix>] --len "
      "<N|min-max> [--charset <spec>] --hash <hex> [--live] [--batch N]\n"
      "  mole_gpu [-u <user>] [--algo md5|sha1|sha256] [-p <prefix>] --alpha "
      "<A-Z|AAA-ZZZ> [--alpha-len <N|min-max>] --num <1-100> --hash <hex> "
      "[--live] [--batch N]\n"
      "  mole_gpu [-u <user>] [--algo md5|sha1|sha256] --mask <pattern> "
      "[--charset <spec>] --hash <hex> [--live] [--batch N]\n"
      "Mask tokens: ?l (a-z), ?u (A-Z), ?d (0-9), ?a (a-z0-9), ?A "
      "(A-Za-z0-9), ?s (symbols), ?c (--charset), ?? (?)\n"
      "Charset presets: a-z0-9 / alnum (default), a-z / lower, A-Z / upper, "
      "0-9 / digits, A-Za-z / alpha, A-Za-z0-9 / alnum62\n");
}

std::string trim_copy(const std::string &s) {
  std::size_t start = 0;
  while (start < s.size() &&
         std::isspace(static_cast<unsigned char>(s[start]))) {
    ++start;
  }
  std::size_t end = s.size();
  while (end > start &&
         std::isspace(static_cast<unsigned char>(s[end - 1]))) {
    --end;
  }
  return s.substr(start, end - start);
}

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

bool is_digit_char(char c) {
  return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

bool parse_uint64(const std::string &text, uint64_t &out) {
  if (text.empty()) {
    return false;
  }
  uint64_t value = 0;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (!is_digit_char(text[i])) {
      return false;
    }
    uint64_t digit = static_cast<uint64_t>(text[i] - '0');
    if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
      return false;
    }
    value = value * 10u + digit;
  }
  out = value;
  return true;
}

bool pow_u64_checked(uint64_t base, std::size_t exp, uint64_t &out) {
  uint64_t result = 1;
  for (std::size_t i = 0; i < exp; ++i) {
    if (base != 0 &&
        result > std::numeric_limits<uint64_t>::max() / base) {
      return false;
    }
    result *= base;
  }
  out = result;
  return true;
}

bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t &out) {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
    return false;
  }
  out = a * b;
  return true;
}

bool add_u64_checked(uint64_t a, uint64_t b, uint64_t &out) {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    return false;
  }
  out = a + b;
  return true;
}

std::size_t decimal_len(uint64_t value, std::size_t padWidth) {
  std::size_t d = 1;
  while (value >= 10) {
    value /= 10;
    ++d;
  }
  return std::max(d, padWidth);
}

bool parse_pattern(const std::string &pattern, ParsedRange &out) {
  if (pattern.empty()) {
    std::fprintf(
        stderr,
        "Error: could not parse pattern '%s' (expected <base1-base9999>, or "
        "pass --len / --alpha+--num / --mask)\n",
        pattern.c_str());
    return false;
  }

  std::size_t endDigitsStart = pattern.size();
  while (endDigitsStart > 0 && is_digit_char(pattern[endDigitsStart - 1])) {
    --endDigitsStart;
  }
  if (endDigitsStart == pattern.size()) {
    std::fprintf(
        stderr,
        "Error: could not parse pattern '%s' (expected <base1-base9999>, or "
        "pass --len / --alpha+--num / --mask)\n",
        pattern.c_str());
    return false;
  }

  std::size_t dashPos = std::string::npos;
  for (std::size_t i = endDigitsStart; i > 0; --i) {
    if (pattern[i - 1] == '-' && i >= 2 && is_digit_char(pattern[i - 2])) {
      dashPos = i - 1;
      break;
    }
  }
  if (dashPos == std::string::npos) {
    std::fprintf(
        stderr,
        "Error: could not parse pattern '%s' (expected <base1-base9999>, or "
        "pass --len / --alpha+--num / --mask)\n",
        pattern.c_str());
    return false;
  }

  std::size_t startDigitsStart = dashPos;
  while (startDigitsStart > 0 && is_digit_char(pattern[startDigitsStart - 1])) {
    --startDigitsStart;
  }

  const std::string leftPrefix = pattern.substr(0, startDigitsStart);
  const std::string startStr =
      pattern.substr(startDigitsStart, dashPos - startDigitsStart);
  const std::string rightPrefix =
      pattern.substr(dashPos + 1, endDigitsStart - (dashPos + 1));
  const std::string endStr = pattern.substr(endDigitsStart);

  if (!rightPrefix.empty() && rightPrefix != leftPrefix) {
    std::fprintf(stderr, "Error: mismatched pattern prefix '%s' vs '%s'\n",
                 leftPrefix.c_str(), rightPrefix.c_str());
    return false;
  }

  out = ParsedRange();
  out.base = leftPrefix;
  if (!parse_uint64(startStr, out.start) || !parse_uint64(endStr, out.end)) {
    std::fprintf(stderr, "Error: range number out of bounds in pattern '%s'\n",
                 pattern.c_str());
    return false;
  }

  if (out.start > out.end) {
    std::fprintf(stderr, "Error: invalid range in pattern '%s' (start > end)\n",
                 pattern.c_str());
    return false;
  }

  if (startStr.size() > 1 && startStr[0] == '0') {
    out.padWidth = startStr.size();
  }
  return true;
}

bool parse_num_range(const std::string &spec, ParsedRange &out) {
  out = ParsedRange();
  std::size_t dash = spec.find('-');
  if (dash == std::string::npos) {
    if (!parse_uint64(spec, out.start)) {
      return false;
    }
    out.end = out.start;
    if (spec.size() > 1 && spec[0] == '0') {
      out.padWidth = spec.size();
    }
    return true;
  }
  if (spec.find('-', dash + 1) != std::string::npos) {
    return false;
  }
  std::string startStr = spec.substr(0, dash);
  std::string endStr = spec.substr(dash + 1);
  if (!parse_uint64(startStr, out.start) || !parse_uint64(endStr, out.end)) {
    return false;
  }
  if (out.start > out.end) {
    return false;
  }
  if (startStr.size() > 1 && startStr[0] == '0') {
    out.padWidth = startStr.size();
  }
  return true;
}

bool parse_len_range(const std::string &spec, std::size_t &minLen,
                     std::size_t &maxLen) {
  std::size_t dash = spec.find('-');
  uint64_t minVal = 0;
  uint64_t maxVal = 0;
  if (dash == std::string::npos) {
    if (!parse_uint64(spec, minVal)) {
      return false;
    }
    maxVal = minVal;
  } else {
    if (spec.find('-', dash + 1) != std::string::npos) {
      return false;
    }
    if (!parse_uint64(spec.substr(0, dash), minVal) ||
        !parse_uint64(spec.substr(dash + 1), maxVal)) {
      return false;
    }
  }
  if (minVal == 0 || minVal > maxVal || maxVal > kMaxCandidateLen) {
    return false;
  }
  minLen = static_cast<std::size_t>(minVal);
  maxLen = static_cast<std::size_t>(maxVal);
  return true;
}

bool same_alnum_class(unsigned char a, unsigned char b) {
  return (std::islower(a) && std::islower(b)) ||
         (std::isupper(a) && std::isupper(b)) ||
         (std::isdigit(a) && std::isdigit(b));
}

bool expand_charset(const std::string &rawSpec, std::string &out) {
  std::string spec = rawSpec;
  if (spec == "alnum") {
    spec = "a-z0-9";
  } else if (spec == "alnum62") {
    spec = "A-Za-z0-9";
  } else if (spec == "alpha") {
    spec = "A-Za-z";
  } else if (spec == "lower") {
    spec = "a-z";
  } else if (spec == "upper") {
    spec = "A-Z";
  } else if (spec == "digits") {
    spec = "0-9";
  }

  out.clear();
  bool seen[256] = {};
  for (std::size_t i = 0; i < spec.size(); ++i) {
    if (i + 2 < spec.size() && spec[i + 1] == '-') {
      unsigned char lo = static_cast<unsigned char>(spec[i]);
      unsigned char hi = static_cast<unsigned char>(spec[i + 2]);
      if (same_alnum_class(lo, hi)) {
        if (lo > hi) {
          return false;
        }
        for (unsigned int c = lo; c <= hi; ++c) {
          unsigned char uch = static_cast<unsigned char>(c);
          if (!seen[uch]) {
            seen[uch] = true;
            out.push_back(static_cast<char>(uch));
          }
        }
        i += 2;
        continue;
      }
    }
    unsigned char ch = static_cast<unsigned char>(spec[i]);
    if (!seen[ch]) {
      seen[ch] = true;
      out.push_back(static_cast<char>(ch));
    }
  }
  return !out.empty() && out.size() <= kMaxCharsetLen;
}

bool parse_mask_spec(const std::string &maskSpec,
                     const std::string &customCharset,
                     std::vector<std::string> &positions) {
  positions.clear();
  if (maskSpec.empty()) {
    return false;
  }
  std::string lowerCs, upperCs, digitCs, alnumCs, alnum62Cs;
  expand_charset("a-z", lowerCs);
  expand_charset("A-Z", upperCs);
  expand_charset("0-9", digitCs);
  expand_charset("a-z0-9", alnumCs);
  expand_charset("A-Za-z0-9", alnum62Cs);
  const std::string symbolCs = "!@#$%^&*_-+=.?";

  for (std::size_t i = 0; i < maskSpec.size(); ++i) {
    if (maskSpec[i] == '?') {
      if (i + 1 >= maskSpec.size()) {
        std::fprintf(stderr, "Error: trailing '?' in mask '%s'\n",
                     maskSpec.c_str());
        return false;
      }
      char tok = maskSpec[++i];
      if (tok == 'l') {
        positions.push_back(lowerCs);
      } else if (tok == 'u') {
        positions.push_back(upperCs);
      } else if (tok == 'd') {
        positions.push_back(digitCs);
      } else if (tok == 'a') {
        positions.push_back(alnumCs);
      } else if (tok == 'A') {
        positions.push_back(alnum62Cs);
      } else if (tok == 's') {
        positions.push_back(symbolCs);
      } else if (tok == 'c') {
        if (customCharset.empty()) {
          std::fprintf(stderr, "Error: ?c in mask requires non-empty --charset\n");
          return false;
        }
        positions.push_back(customCharset);
      } else if (tok == '?') {
        positions.push_back("?");
      } else {
        std::fprintf(stderr, "Error: unknown mask token '?%c'\n", tok);
        return false;
      }
    } else {
      positions.push_back(std::string(1, maskSpec[i]));
    }
  }
  if (positions.size() > kMaxMaskLen) {
    std::fprintf(stderr, "Error: mask length exceeds GPU limit (%zu)\n",
                 kMaxMaskLen);
    return false;
  }
  return !positions.empty();
}

bool is_all_alpha(const std::string &s) {
  if (s.empty()) {
    return false;
  }
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (!std::isalpha(static_cast<unsigned char>(s[i]))) {
      return false;
    }
  }
  return true;
}

bool decode_index_in_charset(const std::string &s, const std::string &charset,
                             uint64_t &out) {
  uint64_t val = 0;
  uint64_t base = static_cast<uint64_t>(charset.size());
  for (std::size_t i = 0; i < s.size(); ++i) {
    std::size_t pos = charset.find(s[i]);
    if (pos == std::string::npos) {
      return false;
    }
    if (val > (std::numeric_limits<uint64_t>::max() - pos) / base) {
      return false;
    }
    val = val * base + static_cast<uint64_t>(pos);
  }
  out = val;
  return true;
}

bool parse_alpha_spec(const std::string &alphaSpec,
                      const std::string &alphaLenSpec, AlphaRangeSpec &out) {
  out = AlphaRangeSpec();
  std::size_t dash = alphaSpec.find('-');
  if (dash != std::string::npos &&
      alphaSpec.find('-', dash + 1) == std::string::npos) {
    std::string left = alphaSpec.substr(0, dash);
    std::string right = alphaSpec.substr(dash + 1);
    if (left.size() >= 2 && left.size() == right.size() &&
        is_all_alpha(left) && is_all_alpha(right)) {
      bool hasUpper = false;
      bool hasLower = false;
      for (std::size_t i = 0; i < left.size(); ++i) {
        hasUpper |= (std::isupper(static_cast<unsigned char>(left[i])) != 0) ||
                    (std::isupper(static_cast<unsigned char>(right[i])) != 0);
        hasLower |= (std::islower(static_cast<unsigned char>(left[i])) != 0) ||
                    (std::islower(static_cast<unsigned char>(right[i])) != 0);
      }
      std::string csSpec =
          (hasUpper && hasLower) ? "A-Za-z" : (hasUpper ? "A-Z" : "a-z");
      if (!expand_charset(csSpec, out.charset)) {
        return false;
      }
      if (!decode_index_in_charset(left, out.charset, out.startIndex) ||
          !decode_index_in_charset(right, out.charset, out.endIndex) ||
          out.startIndex > out.endIndex) {
        return false;
      }
      out.minLen = left.size();
      out.maxLen = left.size();
      if (!alphaLenSpec.empty()) {
        std::size_t reqMin = 0;
        std::size_t reqMax = 0;
        if (!parse_len_range(alphaLenSpec, reqMin, reqMax) ||
            reqMin != left.size() || reqMax != left.size()) {
          std::fprintf(stderr,
                       "Error: --alpha-len '%s' does not match range '%s'\n",
                       alphaLenSpec.c_str(), alphaSpec.c_str());
          return false;
        }
      }
      out.hasExplicitBounds = true;
      return true;
    }
  }

  if (!expand_charset(alphaSpec, out.charset)) {
    return false;
  }
  if (alphaLenSpec.empty()) {
    out.minLen = 1;
    out.maxLen = 1;
  } else if (!parse_len_range(alphaLenSpec, out.minLen, out.maxLen)) {
    return false;
  }
  return true;
}

bool hex_byte(char hi, char lo, uint8_t &out) {
  auto nibble = [](char c, uint8_t &v) -> bool {
    if (c >= '0' && c <= '9') {
      v = static_cast<uint8_t>(c - '0');
      return true;
    }
    if (c >= 'a' && c <= 'f') {
      v = static_cast<uint8_t>(c - 'a' + 10);
      return true;
    }
    if (c >= 'A' && c <= 'F') {
      v = static_cast<uint8_t>(c - 'A' + 10);
      return true;
    }
    return false;
  };
  uint8_t a = 0, b = 0;
  if (!nibble(hi, a) || !nibble(lo, b)) {
    return false;
  }
  out = static_cast<uint8_t>((a << 4) | b);
  return true;
}

bool parse_target_words(HashAlgo algo, const std::string &hex, uint32_t out[8]) {
  std::size_t expectedLen = algo_hex_len(algo);
  if (hex.size() != expectedLen) {
    return false;
  }
  std::memset(out, 0, sizeof(uint32_t) * 8);
  std::size_t words = expectedLen / 8;
  for (std::size_t i = 0; i < words; ++i) {
    uint8_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    if (!hex_byte(hex[i * 8 + 0], hex[i * 8 + 1], b0) ||
        !hex_byte(hex[i * 8 + 2], hex[i * 8 + 3], b1) ||
        !hex_byte(hex[i * 8 + 4], hex[i * 8 + 5], b2) ||
        !hex_byte(hex[i * 8 + 6], hex[i * 8 + 7], b3)) {
      return false;
    }
    if (algo == HashAlgo::MD5) {
      out[i] = static_cast<uint32_t>(b0) |
               (static_cast<uint32_t>(b1) << 8) |
               (static_cast<uint32_t>(b2) << 16) |
               (static_cast<uint32_t>(b3) << 24);
    } else {
      out[i] = (static_cast<uint32_t>(b0) << 24) |
               (static_cast<uint32_t>(b1) << 16) |
               (static_cast<uint32_t>(b2) << 8) | static_cast<uint32_t>(b3);
    }
  }
  return true;
}

std::string format_number(uint64_t value, std::size_t padWidth) {
  if (padWidth == 0) {
    return std::to_string(value);
  }
  std::ostringstream oss;
  oss << std::setw(static_cast<int>(padWidth)) << std::setfill('0') << value;
  return oss.str();
}

std::string format_numeric_candidate(const ParsedRange &r, uint64_t value) {
  return r.base + format_number(value, r.padWidth);
}

std::string format_charset_candidate(const std::string &prefix,
                                     const std::string &charset,
                                     std::size_t suffixLen,
                                     uint64_t comboIndex) {
  std::string result = prefix + std::string(suffixLen, charset[0]);
  uint64_t tmp = comboIndex;
  const uint64_t baseSize = static_cast<uint64_t>(charset.size());
  for (std::size_t pos = suffixLen; pos > 0; --pos) {
    result[prefix.size() + pos - 1] =
        charset[static_cast<std::size_t>(tmp % baseSize)];
    tmp /= baseSize;
  }
  return result;
}

std::string format_hybrid_candidate(const std::string &prefix,
                                    const std::string &charset,
                                    std::size_t alphaLen, uint64_t alphaStart,
                                    uint64_t numStart, uint64_t numCount,
                                    std::size_t numPadWidth, bool hasNum,
                                    uint64_t comboIndex) {
  uint64_t alphaOffset = hasNum ? (comboIndex / numCount) : comboIndex;
  uint64_t numOffset = hasNum ? (comboIndex % numCount) : 0ULL;
  std::string res = format_charset_candidate(prefix, charset, alphaLen,
                                             alphaStart + alphaOffset);
  if (hasNum) {
    res += format_number(numStart + numOffset, numPadWidth);
  }
  return res;
}

std::string format_mask_candidate(const std::vector<std::string> &positions,
                                  uint64_t comboIndex) {
  std::string res(positions.size(), '\0');
  uint64_t tmp = comboIndex;
  for (std::size_t pos = positions.size(); pos > 0; --pos) {
    uint64_t csLen = static_cast<uint64_t>(positions[pos - 1].size());
    res[pos - 1] =
        positions[pos - 1][static_cast<std::size_t>(tmp % csLen)];
    tmp /= csLen;
  }
  return res;
}

std::string format_duration(double seconds) {
  std::ostringstream oss;
  if (seconds < 60.0) {
    oss << std::fixed << std::setprecision(2) << seconds << "s";
    return oss.str();
  }
  uint64_t whole = static_cast<uint64_t>(seconds);
  uint64_t hrs = whole / 3600;
  uint64_t mins = (whole % 3600) / 60;
  double remSec = seconds - static_cast<double>(hrs * 3600 + mins * 60);
  if (hrs > 0) {
    oss << hrs << "h " << mins << "m " << static_cast<int>(remSec) << "s";
  } else {
    oss << mins << "m " << std::fixed << std::setprecision(1) << remSec << "s";
  }
  return oss.str();
}

void print_progress(uint64_t tried, bool hasTotal, uint64_t total,
                    double wallElapsed, double gpuKernelSec) {
  double rate = (gpuKernelSec > 0.0)
                    ? (static_cast<double>(tried) / gpuKernelSec)
                    : ((wallElapsed > 0.0)
                           ? (static_cast<double>(tried) / wallElapsed)
                           : 0.0);
  double mhps = rate / 1e6;
  std::printf("[*] progress: %llu", static_cast<unsigned long long>(tried));
  if (hasTotal && total > 0) {
    double pct = std::min(100.0, (100.0 * static_cast<double>(tried)) /
                                     static_cast<double>(total));
    uint64_t rem = (total > tried) ? (total - tried) : 0;
    double wallRate = (wallElapsed > 0.0)
                          ? (static_cast<double>(tried) / wallElapsed)
                          : rate;
    double eta = (wallRate > 0.0) ? (static_cast<double>(rem) / wallRate) : 0.0;
    std::printf("/%llu (%.1f%%) | ETA %s",
                static_cast<unsigned long long>(total), pct,
                format_duration(eta).c_str());
  }
  std::printf(" | %s elapsed | %.2f MH/s GPU\n",
              format_duration(wallElapsed).c_str(), mhps);
}

std::string prompt_line(const std::string &label) {
  std::cout << label << std::flush;
  std::string line;
  std::getline(std::cin, line);
  return trim_copy(line);
}

} // namespace

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                   cudaGetErrorString(err__));                                 \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main(int argc, char *argv[]) {
  std::string user, pattern, hashHex, lenSpec, maskSpec, algoSpec;
  std::string charsetSpec = "a-z0-9";
  std::string alphaSpec, alphaLenSpec, numSpec;
  bool hasCharset = false;
  bool hasAlgo = false;
  bool live = false;
  bool interactive = (argc == 1);
  uint64_t batchSize = 1ULL << 24; // 16.7M candidates per launch

  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      print_usage(stdout);
      return 0;
    } else if (arg == "-i" || arg == "--interactive") {
      interactive = true;
    } else if (arg == "-u" || arg == "-p" || arg == "--hash" ||
               arg == "--batch" || arg == "--len" || arg == "--charset" ||
               arg == "--alpha" || arg == "--alpha-len" || arg == "--num" ||
               arg == "--mask" || arg == "--algo") {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Error: missing value for '%s'\n", arg.c_str());
        print_usage(stderr);
        return 1;
      }
      std::string val = argv[++i];
      if (arg == "-u")
        user = val;
      else if (arg == "-p")
        pattern = val;
      else if (arg == "--hash")
        hashHex = val;
      else if (arg == "--len")
        lenSpec = val;
      else if (arg == "--alpha")
        alphaSpec = val;
      else if (arg == "--alpha-len")
        alphaLenSpec = val;
      else if (arg == "--num")
        numSpec = val;
      else if (arg == "--mask")
        maskSpec = val;
      else if (arg == "--algo") {
        algoSpec = val;
        hasAlgo = true;
      } else if (arg == "--charset") {
        charsetSpec = val;
        hasCharset = true;
      } else {
        if (!parse_uint64(val, batchSize) || batchSize == 0) {
          std::fprintf(stderr, "Error: invalid --batch value '%s'\n",
                       val.c_str());
          return 1;
        }
      }
    } else if (arg == "--live") {
      live = true;
    } else {
      std::fprintf(stderr, "Error: unknown argument '%s'\n", arg.c_str());
      print_usage(stderr);
      return 1;
    }
  }

  if (interactive) {
    hashHex = prompt_line("Target hash (MD5/SHA-1/SHA-256 hex): ");
    algoSpec =
        prompt_line("Algorithm (md5/sha1/sha256, blank to auto-detect): ");
    hasAlgo = !algoSpec.empty();
    maskSpec = prompt_line(
        "Mask pattern (e.g. ?u?u?u?d?d, or blank for range/length mode): ");
    if (maskSpec.empty()) {
      pattern = prompt_line("Fixed prefix (leave blank for none): ");
      alphaLenSpec =
          prompt_line("Alphabet length (e.g. 3 or 1-3, or 0 for none): ");
      if (alphaLenSpec != "0" && !alphaLenSpec.empty()) {
        alphaSpec = prompt_line(
            "Alphabet range/charset (e.g. A-Z, a-z, A-Za-z, or AAA-ZZZ) "
            "[A-Z]: ");
        if (alphaSpec.empty()) {
          alphaSpec = "A-Z";
        }
      } else {
        alphaLenSpec.clear();
      }
      numSpec = prompt_line(
          "Number range (e.g. 1-100, 01-99, or blank for none): ");
    } else if (maskSpec.find("?c") != std::string::npos) {
      charsetSpec = prompt_line("Custom charset for ?c [a-z0-9]: ");
      if (charsetSpec.empty()) {
        charsetSpec = "a-z0-9";
      }
      hasCharset = true;
    }
    std::string liveAns = prompt_line("Show live progress? (y/n) [y]: ");
    live = liveAns.empty() || liveAns[0] == 'y' || liveAns[0] == 'Y';
  }

  const bool maskMode = !maskSpec.empty();
  const bool hybridMode =
      !alphaSpec.empty() || !alphaLenSpec.empty() || !numSpec.empty();
  const bool charsetMode = !lenSpec.empty();
  int modeCount =
      (maskMode ? 1 : 0) + (hybridMode ? 1 : 0) + (charsetMode ? 1 : 0);

  if (modeCount > 1) {
    std::fprintf(stderr,
                 "Error: choose only one of --mask, --len, or "
                 "--alpha/--alpha-len/--num\n");
    return 1;
  }
  if (hasCharset && !charsetMode && !maskMode) {
    std::fprintf(stderr,
                 "Error: --charset requires --len or --mask (with ?c)\n");
    print_usage(stderr);
    return 1;
  }
  if (hashHex.empty() || (modeCount == 0 && pattern.empty())) {
    print_usage(stderr);
    return 1;
  }

  HashAlgo algo = HashAlgo::SHA256;
  if (hasAlgo) {
    if (!parse_hash_algo(algoSpec, algo)) {
      std::fprintf(stderr,
                   "Error: unknown --algo '%s' (expected md5, sha1, or sha256)\n",
                   algoSpec.c_str());
      return 1;
    }
  } else if (!detect_hash_algo(hashHex, algo)) {
    std::fprintf(stderr,
                 "Error: could not detect hash algorithm from length %zu "
                 "(expected 32 for MD5, 40 for SHA-1, or 64 for SHA-256)\n",
                 hashHex.size());
    return 1;
  }

  uint32_t targetWords[8];
  if (!parse_target_words(algo, hashHex, targetWords)) {
    std::fprintf(
        stderr,
        "Error: invalid %s hash '%s' (expected %zu hex characters)\n",
        algo_name(algo), hashHex.c_str(), algo_hex_len(algo));
    return 1;
  }

  ParsedRange r;
  AlphaRangeSpec alpha;
  ParsedRange numRange;
  bool hasAlpha = false;
  bool hasNum = false;
  uint64_t numCount = 1;

  std::size_t minLen = 0;
  std::size_t maxLen = 0;
  std::string charset;
  std::vector<std::string> maskPositions;
  const std::string *baseRef = &r.base;
  int padWidth = 0;
  bool hasTotal = true;
  uint64_t totalSpace = 0;

  if (maskMode) {
    std::string customCs;
    if (!expand_charset(charsetSpec, customCs)) {
      std::fprintf(stderr, "Error: invalid --charset '%s'\n",
                   charsetSpec.c_str());
      return 1;
    }
    if (!parse_mask_spec(maskSpec, customCs, maskPositions)) {
      return 1;
    }
    totalSpace = 1;
    for (std::size_t p = 0; p < maskPositions.size(); ++p) {
      if (!mul_u64_checked(totalSpace,
                           static_cast<uint64_t>(maskPositions[p].size()),
                           totalSpace)) {
        std::fprintf(stderr,
                     "Error: mask combination space exceeds 64-bit range\n");
        return 1;
      }
    }
  } else if (hybridMode) {
    hasAlpha = !alphaSpec.empty() || !alphaLenSpec.empty();
    hasNum = !numSpec.empty();
    if (!hasAlpha && !hasNum) {
      std::fprintf(stderr,
                   "Error: specify an alphabet range and/or number range\n");
      return 1;
    }
    if (hasAlpha) {
      if (alphaSpec.empty()) {
        alphaSpec = "A-Z";
      }
      if (!parse_alpha_spec(alphaSpec, alphaLenSpec, alpha)) {
        std::fprintf(stderr,
                     "Error: invalid --alpha / --alpha-len specification\n");
        return 1;
      }
    }
    if (hasNum) {
      if (!parse_num_range(numSpec, numRange)) {
        std::fprintf(stderr,
                     "Error: invalid --num range '%s' (expected e.g. 1-100 "
                     "or 01-99)\n",
                     numSpec.c_str());
        return 1;
      }
      if (numRange.end - numRange.start ==
          std::numeric_limits<uint64_t>::max()) {
        std::fprintf(stderr, "Error: --num range spans full 64-bit space\n");
        return 1;
      }
      numCount = (numRange.end - numRange.start) + 1;
      padWidth = static_cast<int>(numRange.padWidth);
    }

    std::size_t maxNumDigits =
        hasNum ? decimal_len(numRange.end, numRange.padWidth) : 0;
    std::size_t maxAlphaLen = hasAlpha ? alpha.maxLen : 0;
    if (pattern.size() > kMaxBaseLen ||
        pattern.size() + maxAlphaLen + maxNumDigits > kMaxCandidateLen) {
      std::fprintf(stderr,
                   "Error: prefix + alpha + number exceeds GPU limit (%zu "
                   "bytes)\n",
                   kMaxCandidateLen);
      return 1;
    }

    if (!hasAlpha) {
      totalSpace = numCount;
    } else {
      totalSpace = 0;
      for (std::size_t len = alpha.minLen; len <= alpha.maxLen; ++len) {
        uint64_t alphaCount = 0;
        if (alpha.hasExplicitBounds) {
          alphaCount = (alpha.endIndex - alpha.startIndex) + 1;
        } else if (!pow_u64_checked(static_cast<uint64_t>(alpha.charset.size()),
                                    len, alphaCount)) {
          std::fprintf(stderr,
                       "Error: alphabet space for len=%zu exceeds 64-bit "
                       "range\n",
                       len);
          return 1;
        }
        uint64_t combined = 0;
        if (!mul_u64_checked(alphaCount, numCount, combined)) {
          std::fprintf(stderr,
                       "Error: combined alpha*num space for len=%zu exceeds "
                       "64-bit range\n",
                       len);
          return 1;
        }
        if (!add_u64_checked(totalSpace, combined, totalSpace)) {
          hasTotal = false;
        }
      }
    }
    baseRef = &pattern;
  } else if (charsetMode) {
    if (!parse_len_range(lenSpec, minLen, maxLen)) {
      std::fprintf(stderr,
                   "Error: invalid --len value '%s' (expected 1..%zu or "
                   "<min-max>)\n",
                   lenSpec.c_str(), kMaxCandidateLen);
      return 1;
    }
    if (!expand_charset(charsetSpec, charset)) {
      std::fprintf(stderr,
                   "Error: invalid --charset '%s' (must expand to 1..%zu "
                   "characters)\n",
                   charsetSpec.c_str(), kMaxCharsetLen);
      return 1;
    }
    if (pattern.size() > kMaxBaseLen ||
        pattern.size() + maxLen > kMaxCandidateLen) {
      std::fprintf(stderr,
                   "Error: prefix + maxLen exceeds GPU limit (%zu bytes)\n",
                   kMaxCandidateLen);
      return 1;
    }
    totalSpace = 0;
    for (std::size_t len = minLen; len <= maxLen; ++len) {
      uint64_t checkTotal = 0;
      if (!pow_u64_checked(static_cast<uint64_t>(charset.size()), len,
                           checkTotal)) {
        std::fprintf(stderr,
                     "Error: combination space for len=%zu exceeds 64-bit "
                     "range\n",
                     len);
        return 1;
      }
      if (!add_u64_checked(totalSpace, checkTotal, totalSpace)) {
        hasTotal = false;
      }
    }
    baseRef = &pattern;
  } else {
    if (!parse_pattern(pattern, r)) {
      return 1;
    }
    if (r.base.size() > kMaxBaseLen) {
      std::fprintf(stderr, "Error: base too long (max %zu characters)\n",
                   kMaxBaseLen);
      return 1;
    }
    padWidth = static_cast<int>(r.padWidth);
    if (r.end - r.start == std::numeric_limits<uint64_t>::max()) {
      hasTotal = false;
    } else {
      totalSpace = (r.end - r.start) + 1;
    }
  }

  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  int maxGridX = 0;
  CUDA_CHECK(
      cudaDeviceGetAttribute(&maxGridX, cudaDevAttrMaxGridDimX, device));
  const uint64_t maxLaunchCount =
      static_cast<uint64_t>(maxGridX) * kThreadsPerBlock;
  const uint64_t effectiveBatch = std::min(batchSize, maxLaunchCount);

  if (maskMode) {
    char hostMaskChars[64][128];
    int hostMaskLens[64];
    std::memset(hostMaskChars, 0, sizeof(hostMaskChars));
    std::memset(hostMaskLens, 0, sizeof(hostMaskLens));
    for (std::size_t p = 0; p < maskPositions.size(); ++p) {
      hostMaskLens[p] = static_cast<int>(maskPositions[p].size());
      std::memcpy(hostMaskChars[p], maskPositions[p].data(),
                  maskPositions[p].size());
    }
    CUDA_CHECK(
        cudaMemcpyToSymbol(g_maskChars, hostMaskChars, sizeof(hostMaskChars)));
    CUDA_CHECK(
        cudaMemcpyToSymbol(g_maskLens, hostMaskLens, sizeof(hostMaskLens)));
  } else {
    if (!baseRef->empty()) {
      CUDA_CHECK(cudaMemcpyToSymbol(g_base, baseRef->data(), baseRef->size()));
    }
    int baseLen = static_cast<int>(baseRef->size());
    CUDA_CHECK(cudaMemcpyToSymbol(g_baseLen, &baseLen, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(g_padWidth, &padWidth, sizeof(int)));
    if (charsetMode) {
      int csLen = static_cast<int>(charset.size());
      CUDA_CHECK(cudaMemcpyToSymbol(g_charset, charset.data(), charset.size()));
      CUDA_CHECK(cudaMemcpyToSymbol(g_charsetLen, &csLen, sizeof(int)));
    } else if (hybridMode && hasAlpha) {
      int csLen = static_cast<int>(alpha.charset.size());
      CUDA_CHECK(cudaMemcpyToSymbol(g_charset, alpha.charset.data(),
                                    alpha.charset.size()));
      CUDA_CHECK(cudaMemcpyToSymbol(g_charsetLen, &csLen, sizeof(int)));
    }
  }
  CUDA_CHECK(cudaMemcpyToSymbol(g_target, targetWords, sizeof(targetWords)));

  CudaDeleter<int> d_foundFlag;
  CudaDeleter<uint64_t> d_foundValue;
  CUDA_CHECK(cudaMalloc(&d_foundFlag.ptr, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_foundValue.ptr, sizeof(uint64_t)));
  CUDA_CHECK(cudaMemset(d_foundFlag.ptr, 0, sizeof(int)));

  CudaEventGuard batchStartEv, batchStopEv;
  CUDA_CHECK(cudaEventCreate(&batchStartEv.ev));
  CUDA_CHECK(cudaEventCreate(&batchStopEv.ev));

  if (live) {
    if (maskMode) {
      std::string firstCand, lastCand;
      for (std::size_t p = 0; p < maskPositions.size(); ++p) {
        firstCand.push_back(maskPositions[p].front());
        lastCand.push_back(maskPositions[p].back());
      }
      std::printf("[*] %s%s%stesting mask %s (%s..%s) on %s (%s, total=%llu, "
                  "batch=%llu)\n",
                  user.empty() ? "" : "user=",
                  user.empty() ? "" : user.c_str(), user.empty() ? "" : " ",
                  maskSpec.c_str(), firstCand.c_str(), lastCand.c_str(),
                  prop.name, algo_name(algo),
                  static_cast<unsigned long long>(totalSpace),
                  static_cast<unsigned long long>(effectiveBatch));
    } else if (hybridMode) {
      std::string firstAlpha =
          hasAlpha ? (alpha.hasExplicitBounds
                          ? format_charset_candidate("", alpha.charset,
                                                     alpha.minLen,
                                                     alpha.startIndex)
                          : std::string(alpha.minLen, alpha.charset[0]))
                   : "";
      std::string lastAlpha =
          hasAlpha ? (alpha.hasExplicitBounds
                          ? format_charset_candidate("", alpha.charset,
                                                     alpha.maxLen,
                                                     alpha.endIndex)
                          : std::string(alpha.maxLen, alpha.charset.back()))
                   : "";
      std::string firstNum =
          hasNum ? format_number(numRange.start, numRange.padWidth) : "";
      std::string lastNum =
          hasNum ? format_number(numRange.end, numRange.padWidth) : "";
      std::printf("[*] %s%s%stesting %s%s%s..%s%s%s on %s (%s",
                  user.empty() ? "" : "user=",
                  user.empty() ? "" : user.c_str(), user.empty() ? "" : " ",
                  pattern.c_str(), firstAlpha.c_str(), firstNum.c_str(),
                  pattern.c_str(), lastAlpha.c_str(), lastNum.c_str(),
                  prop.name, algo_name(algo));
      if (hasTotal) {
        std::printf(", total=%llu",
                    static_cast<unsigned long long>(totalSpace));
      }
      std::printf(", batch=%llu)\n",
                  static_cast<unsigned long long>(effectiveBatch));
    } else if (charsetMode) {
      std::string firstCand = pattern + std::string(minLen, charset[0]);
      std::string lastCand = pattern + std::string(maxLen, charset.back());
      std::printf("[*] %s%s%stesting %s..%s on %s (len=%zu-%zu, charset=%zu "
                  "chars, %s",
                  user.empty() ? "" : "user=",
                  user.empty() ? "" : user.c_str(), user.empty() ? "" : " ",
                  firstCand.c_str(), lastCand.c_str(), prop.name, minLen,
                  maxLen, charset.size(), algo_name(algo));
      if (hasTotal) {
        std::printf(", total=%llu",
                    static_cast<unsigned long long>(totalSpace));
      }
      std::printf(", batch=%llu)\n",
                  static_cast<unsigned long long>(effectiveBatch));
    } else {
      std::string startStr = format_numeric_candidate(r, r.start);
      std::string endStr = format_numeric_candidate(r, r.end);
      std::printf("[*] %s%s%stesting %s..%s on %s (%s",
                  user.empty() ? "" : "user=",
                  user.empty() ? "" : user.c_str(), user.empty() ? "" : " ",
                  startStr.c_str(), endStr.c_str(), prop.name, algo_name(algo));
      if (hasTotal) {
        std::printf(", total=%llu",
                    static_cast<unsigned long long>(totalSpace));
      }
      std::printf(", batch=%llu)\n",
                  static_cast<unsigned long long>(effectiveBatch));
    }
  }

  const int algoId = static_cast<int>(algo);
  auto t0 = std::chrono::steady_clock::now();
  auto lastReport = t0;
  uint64_t tried = 0;
  double gpuKernelSec = 0.0;
  int hostFlag = 0;
  std::size_t matchedLen = 0;
  uint64_t matchedAlphaStart = 0;

  auto finish_batch = [&](uint64_t count) -> bool {
    float batchMs = 0.0f;
    if (cudaEventRecord(batchStopEv.ev) != cudaSuccess ||
        cudaEventSynchronize(batchStopEv.ev) != cudaSuccess ||
        cudaEventElapsedTime(&batchMs, batchStartEv.ev, batchStopEv.ev) !=
            cudaSuccess) {
      std::fprintf(stderr, "CUDA error synchronizing kernel timing\n");
      return false;
    }
    gpuKernelSec += static_cast<double>(batchMs) / 1000.0;
    if (cudaMemcpy(&hostFlag, d_foundFlag.ptr, sizeof(int),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
      std::fprintf(stderr, "CUDA error copying match flag\n");
      return false;
    }
    tried += count;
    if (live && !hostFlag) {
      auto now = std::chrono::steady_clock::now();
      bool hasMore = !hasTotal || tried < totalSpace;
      if (hasMore &&
          std::chrono::duration<double>(now - lastReport).count() >= 0.25) {
        double wallNow = std::chrono::duration<double>(now - t0).count();
        print_progress(tried, hasTotal, totalSpace, wallNow, gpuKernelSec);
        lastReport = now;
      }
    }
    return true;
  };

  if (maskMode) {
    uint64_t current = 0;
    uint64_t remainingM1 = totalSpace - 1;
    int maskLen = static_cast<int>(maskPositions.size());
    while (true) {
      uint64_t count =
          (remainingM1 >= effectiveBatch) ? effectiveBatch : (remainingM1 + 1);
      int blocks = static_cast<int>((count + kThreadsPerBlock - 1) /
                                    kThreadsPerBlock);
      CUDA_CHECK(cudaEventRecord(batchStartEv.ev));
      crackMaskKernel<<<blocks, kThreadsPerBlock>>>(
          algoId, current, count, maskLen, d_foundFlag.ptr, d_foundValue.ptr);
      CUDA_CHECK(cudaGetLastError());
      if (!finish_batch(count))
        return 1;
      if (hostFlag || remainingM1 < count) {
        break;
      }
      current += count;
      remainingM1 -= count;
    }
  } else if (hybridMode) {
    if (!hasAlpha) {
      uint64_t current = numRange.start;
      uint64_t remainingM1 = numRange.end - numRange.start;
      while (true) {
        uint64_t count = (remainingM1 >= effectiveBatch) ? effectiveBatch
                                                         : (remainingM1 + 1);
        int blocks = static_cast<int>((count + kThreadsPerBlock - 1) /
                                      kThreadsPerBlock);
        CUDA_CHECK(cudaEventRecord(batchStartEv.ev));
        crackNumericKernel<<<blocks, kThreadsPerBlock>>>(
            algoId, current, count, d_foundFlag.ptr, d_foundValue.ptr);
        CUDA_CHECK(cudaGetLastError());
        if (!finish_batch(count))
          return 1;
        if (hostFlag || remainingM1 < count) {
          break;
        }
        current += count;
        remainingM1 -= count;
      }
    } else {
      for (std::size_t len = alpha.minLen; len <= alpha.maxLen && !hostFlag;
           ++len) {
        uint64_t alphaStart = alpha.hasExplicitBounds ? alpha.startIndex : 0;
        uint64_t alphaCount = 0;
        if (alpha.hasExplicitBounds) {
          alphaCount = (alpha.endIndex - alpha.startIndex) + 1;
        } else {
          pow_u64_checked(static_cast<uint64_t>(alpha.charset.size()), len,
                          alphaCount);
        }
        uint64_t totalForLen = hasNum ? (alphaCount * numCount) : alphaCount;
        uint64_t current = 0;
        uint64_t remainingM1 = totalForLen - 1;

        while (true) {
          uint64_t count = (remainingM1 >= effectiveBatch) ? effectiveBatch
                                                           : (remainingM1 + 1);
          int blocks = static_cast<int>((count + kThreadsPerBlock - 1) /
                                        kThreadsPerBlock);
          CUDA_CHECK(cudaEventRecord(batchStartEv.ev));
          crackHybridKernel<<<blocks, kThreadsPerBlock>>>(
              algoId, current, count, static_cast<int>(len), alphaStart,
              hasNum ? numRange.start : 0ULL, numCount, hasNum ? 1 : 0,
              d_foundFlag.ptr, d_foundValue.ptr);
          CUDA_CHECK(cudaGetLastError());
          if (!finish_batch(count))
            return 1;
          if (hostFlag) {
            matchedLen = len;
            matchedAlphaStart = alphaStart;
            break;
          }
          if (remainingM1 < count) {
            break;
          }
          current += count;
          remainingM1 -= count;
        }
      }
    }
  } else if (charsetMode) {
    for (std::size_t len = minLen; len <= maxLen && !hostFlag; ++len) {
      uint64_t totalForLen = 0;
      pow_u64_checked(static_cast<uint64_t>(charset.size()), len, totalForLen);
      uint64_t current = 0;
      uint64_t remainingM1 = totalForLen - 1;
      int suffixLen = static_cast<int>(len);

      while (true) {
        uint64_t count = (remainingM1 >= effectiveBatch) ? effectiveBatch
                                                         : (remainingM1 + 1);
        int blocks = static_cast<int>((count + kThreadsPerBlock - 1) /
                                      kThreadsPerBlock);
        CUDA_CHECK(cudaEventRecord(batchStartEv.ev));
        crackCharsetKernel<<<blocks, kThreadsPerBlock>>>(
            algoId, current, count, suffixLen, d_foundFlag.ptr,
            d_foundValue.ptr);
        CUDA_CHECK(cudaGetLastError());
        if (!finish_batch(count))
          return 1;
        if (hostFlag) {
          matchedLen = len;
          break;
        }
        if (remainingM1 < count) {
          break;
        }
        current += count;
        remainingM1 -= count;
      }
    }
  } else {
    uint64_t current = r.start;
    uint64_t remainingM1 = r.end - r.start;

    while (true) {
      uint64_t count = (remainingM1 >= effectiveBatch) ? effectiveBatch
                                                       : (remainingM1 + 1);
      int blocks = static_cast<int>((count + kThreadsPerBlock - 1) /
                                    kThreadsPerBlock);
      CUDA_CHECK(cudaEventRecord(batchStartEv.ev));
      crackNumericKernel<<<blocks, kThreadsPerBlock>>>(
          algoId, current, count, d_foundFlag.ptr, d_foundValue.ptr);
      CUDA_CHECK(cudaGetLastError());
      if (!finish_batch(count))
        return 1;
      if (hostFlag || remainingM1 < count) {
        break;
      }
      current += count;
      remainingM1 -= count;
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  double wallElapsed = std::chrono::duration<double>(t1 - t0).count();
  double wallMhps =
      (wallElapsed > 0.0) ? ((tried / 1e6) / wallElapsed) : 0.0;
  double gpuMhps =
      (gpuKernelSec > 0.0) ? ((tried / 1e6) / gpuKernelSec) : 0.0;

  if (hostFlag) {
    uint64_t foundVal = 0;
    CUDA_CHECK(cudaMemcpy(&foundVal, d_foundValue.ptr, sizeof(uint64_t),
                          cudaMemcpyDeviceToHost));
    std::string matched;
    if (maskMode) {
      matched = format_mask_candidate(maskPositions, foundVal);
    } else if (hybridMode) {
      matched =
          hasAlpha
              ? format_hybrid_candidate(pattern, alpha.charset, matchedLen,
                                        matchedAlphaStart, numRange.start,
                                        numCount, numRange.padWidth, hasNum,
                                        foundVal)
              : (pattern + format_number(foundVal, numRange.padWidth));
    } else if (charsetMode) {
      matched =
          format_charset_candidate(pattern, charset, matchedLen, foundVal);
    } else {
      matched = format_numeric_candidate(r, foundVal);
    }
    std::printf("[+] MATCH (%s): %s (%llu", algo_name(algo), matched.c_str(),
                static_cast<unsigned long long>(tried));
  } else {
    std::printf("[-] no match (%s, %llu", algo_name(algo),
                static_cast<unsigned long long>(tried));
  }
  if (hasTotal) {
    std::printf("/%llu", static_cast<unsigned long long>(totalSpace));
  }
  std::printf(" tried, wall %.4fs [%.2f MH/s], GPU kernel %.4fs [%.2f MH/s])\n",
              wallElapsed, wallMhps, gpuKernelSec, gpuMhps);

  return hostFlag ? 0 : 1;
}