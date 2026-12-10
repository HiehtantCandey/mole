#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

class SHA256 {
public:
  SHA256();
  void update(const std::uint8_t *data, std::size_t len);
  void update(const std::string &data);
  std::string hexdigest() const;

private:
  std::uint8_t m_data[64];
  std::uint32_t m_blocklen;
  std::uint64_t m_bitlen;
  std::uint32_t m_state[8];

  void transform();
  void pad();
  static std::uint32_t rotr(std::uint32_t x, std::uint32_t n);
  static std::uint32_t choose(std::uint32_t e, std::uint32_t f, std::uint32_t g);
  static std::uint32_t majority(std::uint32_t a, std::uint32_t b, std::uint32_t c);
  static std::uint32_t sig0(std::uint32_t x);
  static std::uint32_t sig1(std::uint32_t x);
};

std::string sha256(const std::string &input);
