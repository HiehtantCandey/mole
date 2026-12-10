#include "sha256.h"
#include <cstring>
#include <iomanip>
#include <ios>
#include <sstream>

namespace {
constexpr std::uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
}

SHA256::SHA256() : m_data{}, m_blocklen(0), m_bitlen(0) {
  m_state[0] = 0x6a09e667;
  m_state[1] = 0xbb67ae85;
  m_state[2] = 0x3c6ef372;
  m_state[3] = 0xa54ff53a;
  m_state[4] = 0x510e527f;
  m_state[5] = 0x9b05688c;
  m_state[6] = 0x1f83d9ab;
  m_state[7] = 0x5be0cd19;
}

std::uint32_t SHA256::rotr(std::uint32_t x, std::uint32_t n) {
  n &= 31u;
  return n == 0 ? x : (x >> n) | (x << (32u - n));
}
std::uint32_t SHA256::choose(std::uint32_t e, std::uint32_t f, std::uint32_t g) {
  return (e & f) ^ (~e & g);
}
std::uint32_t SHA256::majority(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
  return (a & b) ^ (a & c) ^ (b & c);
}
std::uint32_t SHA256::sig0(std::uint32_t x) {
  return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3);
}
std::uint32_t SHA256::sig1(std::uint32_t x) {
  return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10);
}

void SHA256::update(const std::uint8_t *data, std::size_t len) {
  for (std::size_t i = 0; i < len; i++) {
    m_data[m_blocklen++] = data[i];
    if (m_blocklen == 64) {
      transform();
      m_bitlen += 512;
      m_blocklen = 0;
    }
  }
}

void SHA256::update(const std::string &data) {
  update(reinterpret_cast<const std::uint8_t *>(data.data()), data.size());
}

void SHA256::transform() {
  std::uint32_t maj, xorA, ch, xorE, sum, newA, newE, m[64];
  std::uint32_t state[8];

  for (std::uint8_t i = 0, j = 0; i < 16; i++, j += 4)
    m[i] = (static_cast<std::uint32_t>(m_data[j]) << 24) |
           (static_cast<std::uint32_t>(m_data[j + 1]) << 16) |
           (static_cast<std::uint32_t>(m_data[j + 2]) << 8) |
           static_cast<std::uint32_t>(m_data[j + 3]);
  for (std::uint8_t k = 16; k < 64; k++)
    m[k] = sig1(m[k - 2]) + m[k - 7] + sig0(m[k - 15]) + m[k - 16];

  for (std::uint8_t i = 0; i < 8; i++)
    state[i] = m_state[i];

  for (std::uint8_t i = 0; i < 64; i++) {
    maj = majority(state[0], state[1], state[2]);
    xorA = rotr(state[0], 2) ^ rotr(state[0], 13) ^ rotr(state[0], 22);
    ch = choose(state[4], state[5], state[6]);
    xorE = rotr(state[4], 6) ^ rotr(state[4], 11) ^ rotr(state[4], 25);
    sum = m[i] + K[i] + state[7] + ch + xorE;
    newA = xorA + maj + sum;
    newE = state[3] + sum;

    state[7] = state[6];
    state[6] = state[5];
    state[5] = state[4];
    state[4] = newE;
    state[3] = state[2];
    state[2] = state[1];
    state[1] = state[0];
    state[0] = newA;
  }
  for (std::uint8_t i = 0; i < 8; i++)
    m_state[i] += state[i];
}

void SHA256::pad() {
  std::uint64_t i = m_blocklen;
  std::uint8_t end = m_blocklen < 56 ? 56 : 64;

  m_data[i++] = 0x80;
  while (i < end)
    m_data[i++] = 0x00;

  if (m_blocklen >= 56) {
    transform();
    std::memset(m_data, 0, 56);
  }

  m_bitlen += static_cast<std::uint64_t>(m_blocklen) * 8;
  for (std::size_t idx = 0; idx < 8; idx++) {
    m_data[63 - idx] = static_cast<std::uint8_t>((m_bitlen >> (idx * 8)) & 0xffu);
  }
  transform();
}

std::string SHA256::hexdigest() const {
  SHA256 copy(*this);
  copy.pad();
  std::ostringstream ss;
  ss << std::hex << std::setfill('0');
  for (std::uint32_t word : copy.m_state)
    ss << std::setw(8) << word;
  return ss.str();
}

std::string sha256(const std::string &input) {
  SHA256 ctx;
  ctx.update(input);
  return ctx.hexdigest();
}