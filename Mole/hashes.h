#pragma once
#include <string>

enum class HashAlgo { MD5, SHA1, SHA256 };

bool parse_hash_algo(const std::string &name, HashAlgo &out);
bool detect_hash_algo(const std::string &hex, HashAlgo &out);
const char *algo_name(HashAlgo algo);
std::size_t algo_hex_len(HashAlgo algo);

std::string md5(const std::string &input);
std::string sha1(const std::string &input);
std::string compute_hash(HashAlgo algo, const std::string &input);
