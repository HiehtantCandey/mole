#include "hashes.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct ParsedRange {
  std::string base;
  std::uint64_t start = 0;
  std::uint64_t end = 0;
  std::size_t padWidth = 0;
};

struct AlphaRangeSpec {
  std::string charset;
  std::size_t minLen = 0;
  std::size_t maxLen = 0;
  bool hasExplicitBounds = false;
  std::uint64_t startIndex = 0;
  std::uint64_t endIndex = 0;
};

void print_usage(std::ostream &os) {
  os << "Usage:\n"
     << "  mole [-i|--interactive]\n"
     << "  mole [-u <user>] [--algo md5|sha1|sha256] -p <base1-base31> --hash "
        "<hex> [--live]\n"
     << "  mole [-u <user>] [--algo md5|sha1|sha256] [-p <prefix>] --len "
        "<N|min-max> [--charset <spec>] --hash <hex> [--live]\n"
     << "  mole [-u <user>] [--algo md5|sha1|sha256] [-p <prefix>] --alpha "
        "<A-Z|AAA-ZZZ> [--alpha-len <N|min-max>] --num <1-100> --hash <hex> "
        "[--live]\n"
     << "  mole [-u <user>] [--algo md5|sha1|sha256] --mask <pattern> "
        "[--charset <spec>] --hash <hex> [--live]\n"
     << "Mask tokens: ?l (a-z), ?u (A-Z), ?d (0-9), ?a (a-z0-9), ?A (A-Za-z0-9), "
        "?s (symbols), ?c (--charset), ?? (?)\n"
     << "Charset presets: a-z0-9 / alnum (default), a-z / lower, A-Z / upper, "
        "0-9 / digits, A-Za-z / alpha, A-Za-z0-9 / alnum62\n";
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

bool parse_uint64(const std::string &text, std::uint64_t &out) {
  if (text.empty()) {
    return false;
  }
  std::uint64_t value = 0;
  for (std::size_t i = 0; i < text.size(); ++i) {
    unsigned char ch = static_cast<unsigned char>(text[i]);
    if (!std::isdigit(ch)) {
      return false;
    }
    std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
    if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10u) {
      return false;
    }
    value = value * 10u + digit;
  }
  out = value;
  return true;
}

bool pow_u64_checked(std::uint64_t base, std::size_t exp, std::uint64_t &out) {
  std::uint64_t result = 1;
  for (std::size_t i = 0; i < exp; ++i) {
    if (base != 0 &&
        result > std::numeric_limits<std::uint64_t>::max() / base) {
      return false;
    }
    result *= base;
  }
  out = result;
  return true;
}

bool mul_u64_checked(std::uint64_t a, std::uint64_t b, std::uint64_t &out) {
  if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
    return false;
  }
  out = a * b;
  return true;
}

bool add_u64_checked(std::uint64_t a, std::uint64_t b, std::uint64_t &out) {
  if (a > std::numeric_limits<std::uint64_t>::max() - b) {
    return false;
  }
  out = a + b;
  return true;
}

bool parse_pattern(const std::string &pattern, ParsedRange &out) {
  static const std::regex re(
      "^([A-Za-z0-9_.-]*?)(\\d+)-([A-Za-z0-9_.-]*?)(\\d+)$");
  std::smatch m;
  if (!std::regex_match(pattern, m, re)) {
    std::cerr << "Error: could not parse pattern '" << pattern
              << "' (expected <base1-base31>, or pass --len / --alpha+--num / "
                 "--mask)\n";
    return false;
  }

  const std::string leftPrefix = m[1].str();
  const std::string startStr = m[2].str();
  const std::string rightPrefix = m[3].str();
  const std::string endStr = m[4].str();

  if (!rightPrefix.empty() && rightPrefix != leftPrefix) {
    std::cerr << "Error: mismatched pattern prefix '" << leftPrefix
              << "' vs '" << rightPrefix << "'\n";
    return false;
  }

  out = ParsedRange();
  out.base = leftPrefix;
  if (!parse_uint64(startStr, out.start) || !parse_uint64(endStr, out.end)) {
    std::cerr << "Error: range number out of bounds in pattern '" << pattern
              << "'\n";
    return false;
  }

  if (out.start > out.end) {
    std::cerr << "Error: invalid range in pattern '" << pattern
              << "' (start > end)\n";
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
                     std::size_t &maxLen, bool allowZero = false) {
  std::size_t dash = spec.find('-');
  std::uint64_t minVal = 0;
  std::uint64_t maxVal = 0;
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
  if ((!allowZero && minVal == 0) || minVal > maxVal ||
      maxVal >
          static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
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
  auto push_unique = [&](unsigned char ch) {
    if (!seen[ch]) {
      seen[ch] = true;
      out.push_back(static_cast<char>(ch));
    }
  };

  for (std::size_t i = 0; i < spec.size(); ++i) {
    if (i + 2 < spec.size() && spec[i + 1] == '-') {
      unsigned char lo = static_cast<unsigned char>(spec[i]);
      unsigned char hi = static_cast<unsigned char>(spec[i + 2]);
      if (same_alnum_class(lo, hi)) {
        if (lo > hi) {
          return false;
        }
        for (unsigned int c = lo; c <= hi; ++c) {
          push_unique(static_cast<unsigned char>(c));
        }
        i += 2;
        continue;
      }
    }
    push_unique(static_cast<unsigned char>(spec[i]));
  }
  return !out.empty();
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
        std::cerr << "Error: trailing '?' in mask '" << maskSpec << "'\n";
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
          std::cerr << "Error: ?c in mask requires non-empty --charset\n";
          return false;
        }
        positions.push_back(customCharset);
      } else if (tok == '?') {
        positions.push_back("?");
      } else {
        std::cerr << "Error: unknown mask token '?" << tok << "'\n";
        return false;
      }
    } else {
      positions.push_back(std::string(1, maskSpec[i]));
    }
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
                             std::uint64_t &out) {
  std::uint64_t val = 0;
  std::uint64_t base = static_cast<std::uint64_t>(charset.size());
  for (std::size_t i = 0; i < s.size(); ++i) {
    std::size_t pos = charset.find(s[i]);
    if (pos == std::string::npos) {
      return false;
    }
    if (val > (std::numeric_limits<std::uint64_t>::max() - pos) / base) {
      return false;
    }
    val = val * base + static_cast<std::uint64_t>(pos);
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
          std::cerr << "Error: --alpha-len '" << alphaLenSpec
                    << "' does not match range '" << alphaSpec << "'\n";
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

bool normalize_hex(const std::string &hash, std::size_t expectedLen,
                   std::string &out) {
  if (hash.size() != expectedLen) {
    return false;
  }
  std::string normalized;
  normalized.reserve(expectedLen);
  for (std::size_t i = 0; i < hash.size(); ++i) {
    unsigned char ch = static_cast<unsigned char>(hash[i]);
    if (!std::isxdigit(ch)) {
      return false;
    }
    normalized.push_back(static_cast<char>(std::tolower(ch)));
  }
  out = normalized;
  return true;
}

std::string format_number(std::uint64_t value, std::size_t padWidth) {
  if (padWidth == 0) {
    return std::to_string(value);
  }
  std::ostringstream oss;
  oss << std::setw(static_cast<int>(padWidth)) << std::setfill('0') << value;
  return oss.str();
}

std::string format_candidate(const ParsedRange &r, std::uint64_t value) {
  return r.base + format_number(value, r.padWidth);
}

std::string format_in_charset(const std::string &charset, std::size_t len,
                              std::uint64_t idx) {
  std::string out(len, charset[0]);
  std::uint64_t base = static_cast<std::uint64_t>(charset.size());
  for (std::size_t pos = len; pos > 0; --pos) {
    out[pos - 1] = charset[static_cast<std::size_t>(idx % base)];
    idx /= base;
  }
  return out;
}

std::string format_duration(double seconds) {
  std::ostringstream oss;
  if (seconds < 60.0) {
    oss << std::fixed << std::setprecision(2) << seconds << "s";
    return oss.str();
  }
  std::uint64_t whole = static_cast<std::uint64_t>(seconds);
  std::uint64_t hrs = whole / 3600;
  std::uint64_t mins = (whole % 3600) / 60;
  double remSec = seconds - static_cast<double>(hrs * 3600 + mins * 60);
  if (hrs > 0) {
    oss << hrs << "h " << mins << "m " << static_cast<int>(remSec) << "s";
  } else {
    oss << mins << "m " << std::fixed << std::setprecision(1) << remSec << "s";
  }
  return oss.str();
}

void print_progress(std::uint64_t tried, bool hasTotal, std::uint64_t total,
                    double elapsed) {
  double rate = (elapsed > 0.0) ? (static_cast<double>(tried) / elapsed) : 0.0;
  double mhps = rate / 1e6;
  std::cout << "[*] progress: " << tried;
  if (hasTotal && total > 0) {
    double pct = std::min(100.0, (100.0 * static_cast<double>(tried)) /
                                     static_cast<double>(total));
    std::uint64_t rem = (total > tried) ? (total - tried) : 0;
    double eta = (rate > 0.0) ? (static_cast<double>(rem) / rate) : 0.0;
    std::cout << "/" << total << " (" << std::fixed << std::setprecision(1)
              << pct << "%) | ETA " << format_duration(eta);
  }
  std::cout << " | " << format_duration(elapsed) << " elapsed | "
            << std::fixed << std::setprecision(2) << mhps << " MH/s\n";
}

std::string prompt_line(const std::string &label) {
  std::cout << label << std::flush;
  std::string line;
  std::getline(std::cin, line);
  return trim_copy(line);
}

} // namespace

int main(int argc, char *argv[]) {
  std::string user, pattern, rawHash, lenSpec, maskSpec, algoSpec;
  std::string charsetSpec = "a-z0-9";
  std::string alphaSpec, alphaLenSpec, numSpec;
  bool hasCharset = false;
  bool hasAlgo = false;
  bool live = false;
  bool interactive = (argc == 1);

  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      print_usage(std::cout);
      return 0;
    } else if (arg == "-i" || arg == "--interactive") {
      interactive = true;
    } else if (arg == "-u" || arg == "-p" || arg == "--hash" ||
               arg == "--len" || arg == "--charset" || arg == "--alpha" ||
               arg == "--alpha-len" || arg == "--num" || arg == "--mask" ||
               arg == "--algo") {
      if (i + 1 >= argc) {
        std::cerr << "Error: missing value for '" << arg << "'\n";
        print_usage(std::cerr);
        return 1;
      }
      std::string val = argv[++i];
      if (arg == "-u")
        user = val;
      else if (arg == "-p")
        pattern = val;
      else if (arg == "--hash")
        rawHash = val;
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
      } else {
        charsetSpec = val;
        hasCharset = true;
      }
    } else if (arg == "--live") {
      live = true;
    } else {
      std::cerr << "Error: unknown argument '" << arg << "'\n";
      print_usage(std::cerr);
      return 1;
    }
  }

  if (interactive) {
    rawHash = prompt_line("Target hash (MD5/SHA-1/SHA-256 hex): ");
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
      numSpec =
          prompt_line("Number range (e.g. 1-100, 01-99, or blank for none): ");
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
    std::cerr << "Error: choose only one of --mask, --len, or "
                 "--alpha/--alpha-len/--num\n";
    return 1;
  }
  if (hasCharset && !charsetMode && !maskMode) {
    std::cerr << "Error: --charset requires --len or --mask (with ?c)\n";
    print_usage(std::cerr);
    return 1;
  }
  if (rawHash.empty() || (modeCount == 0 && pattern.empty())) {
    print_usage(std::cerr);
    return 1;
  }

  HashAlgo algo = HashAlgo::SHA256;
  if (hasAlgo) {
    if (!parse_hash_algo(algoSpec, algo)) {
      std::cerr << "Error: unknown --algo '" << algoSpec
                << "' (expected md5, sha1, or sha256)\n";
      return 1;
    }
  } else if (!detect_hash_algo(rawHash, algo)) {
    std::cerr << "Error: could not detect hash algorithm from length "
              << rawHash.size()
              << " (expected 32 for MD5, 40 for SHA-1, or 64 for SHA-256)\n";
    return 1;
  }

  std::string targetHash;
  if (!normalize_hex(rawHash, algo_hex_len(algo), targetHash)) {
    std::cerr << "Error: invalid " << algo_name(algo) << " hash '" << rawHash
              << "' (expected " << algo_hex_len(algo)
              << " hexadecimal characters)\n";
    return 1;
  }

  auto t0 = std::chrono::steady_clock::now();
  auto lastReport = t0;
  std::uint64_t tried = 0;
  bool hasTotal = true;
  std::uint64_t totalSpace = 0;
  bool found = false;
  std::string match;

  auto maybe_report = [&]() {
    if (!live || (tried & 0xffffu) != 0) {
      return;
    }
    auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration<double>(now - lastReport).count() >= 0.5) {
      double elapsedNow = std::chrono::duration<double>(now - t0).count();
      print_progress(tried, hasTotal, totalSpace, elapsedNow);
      lastReport = now;
    }
  };

  if (maskMode) {
    std::string customCs;
    if (!expand_charset(charsetSpec, customCs)) {
      std::cerr << "Error: invalid --charset '" << charsetSpec << "'\n";
      return 1;
    }
    std::vector<std::string> positions;
    if (!parse_mask_spec(maskSpec, customCs, positions)) {
      return 1;
    }

    totalSpace = 1;
    for (std::size_t p = 0; p < positions.size(); ++p) {
      if (!mul_u64_checked(totalSpace, positions[p].size(), totalSpace)) {
        hasTotal = false;
        break;
      }
    }

    if (live) {
      std::string firstCand, lastCand;
      for (std::size_t p = 0; p < positions.size(); ++p) {
        firstCand.push_back(positions[p].front());
        lastCand.push_back(positions[p].back());
      }
      std::cout << "[*] ";
      if (!user.empty()) {
        std::cout << "user=" << user << ' ';
      }
      std::cout << "testing mask " << maskSpec << " (" << firstCand << ".."
                << lastCand << ", " << algo_name(algo);
      if (hasTotal) {
        std::cout << ", total=" << totalSpace;
      }
      std::cout << ")\n";
    }

    std::string candidate;
    candidate.reserve(positions.size());
    for (std::size_t p = 0; p < positions.size(); ++p) {
      candidate.push_back(positions[p][0]);
    }
    std::vector<std::size_t> digits(positions.size(), 0);
    while (true) {
      tried++;
      if (compute_hash(algo, candidate) == targetHash) {
        found = true;
        match = candidate;
        break;
      }
      maybe_report();
      std::size_t pos = positions.size();
      while (pos > 0) {
        --pos;
        if (++digits[pos] < positions[pos].size()) {
          candidate[pos] = positions[pos][digits[pos]];
          break;
        }
        digits[pos] = 0;
        candidate[pos] = positions[pos][0];
        if (pos == 0) {
          pos = positions.size() + 1;
          break;
        }
      }
      if (pos == positions.size() + 1) {
        break;
      }
    }
  } else if (hybridMode) {
    const bool hasAlpha = !alphaSpec.empty() || !alphaLenSpec.empty();
    const bool hasNum = !numSpec.empty();
    if (!hasAlpha && !hasNum) {
      std::cerr << "Error: specify an alphabet range and/or number range\n";
      return 1;
    }

    AlphaRangeSpec alpha;
    if (hasAlpha) {
      if (alphaSpec.empty()) {
        alphaSpec = "A-Z";
      }
      if (!parse_alpha_spec(alphaSpec, alphaLenSpec, alpha)) {
        std::cerr << "Error: invalid --alpha / --alpha-len specification\n";
        return 1;
      }
    }

    ParsedRange numRange;
    std::uint64_t numCount = 1;
    if (hasNum) {
      if (!parse_num_range(numSpec, numRange)) {
        std::cerr << "Error: invalid --num range '" << numSpec
                  << "' (expected e.g. 1-100 or 01-99)\n";
        return 1;
      }
      if (numRange.end - numRange.start ==
          std::numeric_limits<std::uint64_t>::max()) {
        hasTotal = false;
      } else {
        numCount = (numRange.end - numRange.start) + 1;
      }
    }

    if (hasTotal) {
      if (!hasAlpha) {
        totalSpace = numCount;
      } else {
        totalSpace = 0;
        for (std::size_t len = alpha.minLen; len <= alpha.maxLen; ++len) {
          std::uint64_t alphaCount = 0;
          if (alpha.hasExplicitBounds) {
            alphaCount = (alpha.endIndex - alpha.startIndex) + 1;
          } else if (!pow_u64_checked(alpha.charset.size(), len, alphaCount)) {
            hasTotal = false;
            break;
          }
          std::uint64_t levelTotal = 0;
          if (!mul_u64_checked(alphaCount, numCount, levelTotal) ||
              !add_u64_checked(totalSpace, levelTotal, totalSpace)) {
            hasTotal = false;
            break;
          }
        }
      }
    }

    if (live) {
      std::string firstAlpha =
          hasAlpha ? (alpha.hasExplicitBounds
                          ? format_in_charset(alpha.charset, alpha.minLen,
                                              alpha.startIndex)
                          : std::string(alpha.minLen, alpha.charset[0]))
                   : "";
      std::string lastAlpha =
          hasAlpha ? (alpha.hasExplicitBounds
                          ? format_in_charset(alpha.charset, alpha.maxLen,
                                              alpha.endIndex)
                          : std::string(alpha.maxLen, alpha.charset.back()))
                   : "";
      std::string firstNum =
          hasNum ? format_number(numRange.start, numRange.padWidth) : "";
      std::string lastNum =
          hasNum ? format_number(numRange.end, numRange.padWidth) : "";
      std::cout << "[*] ";
      if (!user.empty()) {
        std::cout << "user=" << user << ' ';
      }
      std::cout << "testing " << pattern << firstAlpha << firstNum << ".."
                << pattern << lastAlpha << lastNum << " (" << algo_name(algo);
      if (hasTotal) {
        std::cout << ", total=" << totalSpace;
      }
      std::cout << ")\n";
    }

    if (!hasAlpha) {
      for (std::uint64_t n = numRange.start;; ++n) {
        std::string candidate = pattern + format_number(n, numRange.padWidth);
        tried++;
        if (compute_hash(algo, candidate) == targetHash) {
          found = true;
          match = candidate;
          break;
        }
        maybe_report();
        if (n == numRange.end) {
          break;
        }
      }
    } else {
      for (std::size_t len = alpha.minLen; len <= alpha.maxLen && !found;
           ++len) {
        std::uint64_t startIdx = 0;
        std::uint64_t endIdx = 0;
        if (alpha.hasExplicitBounds) {
          startIdx = alpha.startIndex;
          endIdx = alpha.endIndex;
        } else {
          std::uint64_t totalAlpha = 0;
          if (!pow_u64_checked(alpha.charset.size(), len, totalAlpha)) {
            std::cerr << "Error: alphabet space for length " << len
                      << " exceeds 64-bit limit\n";
            return 1;
          }
          endIdx = totalAlpha - 1;
        }

        for (std::uint64_t aIdx = startIdx;; ++aIdx) {
          std::string alphaPart = format_in_charset(alpha.charset, len, aIdx);
          if (!hasNum) {
            std::string candidate = pattern + alphaPart;
            tried++;
            if (compute_hash(algo, candidate) == targetHash) {
              found = true;
              match = candidate;
              break;
            }
            maybe_report();
          } else {
            for (std::uint64_t n = numRange.start;; ++n) {
              std::string candidate =
                  pattern + alphaPart + format_number(n, numRange.padWidth);
              tried++;
              if (compute_hash(algo, candidate) == targetHash) {
                found = true;
                match = candidate;
                break;
              }
              maybe_report();
              if (n == numRange.end) {
                break;
              }
            }
            if (found) {
              break;
            }
          }
          if (aIdx == endIdx) {
            break;
          }
        }
      }
    }
  } else if (charsetMode) {
    std::size_t minLen = 0;
    std::size_t maxLen = 0;
    if (!parse_len_range(lenSpec, minLen, maxLen)) {
      std::cerr << "Error: invalid --len value '" << lenSpec
                << "' (expected <N> or <min-max> with 1 <= min <= max)\n";
      return 1;
    }

    std::string charset;
    if (!expand_charset(charsetSpec, charset)) {
      std::cerr << "Error: invalid --charset '" << charsetSpec << "'\n";
      return 1;
    }

    totalSpace = 0;
    for (std::size_t len = minLen; len <= maxLen; ++len) {
      std::uint64_t levelTotal = 0;
      if (!pow_u64_checked(charset.size(), len, levelTotal) ||
          !add_u64_checked(totalSpace, levelTotal, totalSpace)) {
        hasTotal = false;
        break;
      }
    }

    if (live) {
      std::cout << "[*] ";
      if (!user.empty()) {
        std::cout << "user=" << user << ' ';
      }
      std::cout << "testing " << pattern << std::string(minLen, charset[0])
                << ".." << pattern << std::string(maxLen, charset.back())
                << " (len=" << minLen << "-" << maxLen
                << ", charset=" << charset.size() << " chars, "
                << algo_name(algo);
      if (hasTotal) {
        std::cout << ", total=" << totalSpace;
      }
      std::cout << ")\n";
    }

    for (std::size_t len = minLen; len <= maxLen && !found; ++len) {
      std::string candidate = pattern + std::string(len, charset[0]);
      std::vector<std::size_t> digits(len, 0);
      while (true) {
        tried++;
        if (compute_hash(algo, candidate) == targetHash) {
          found = true;
          match = candidate;
          break;
        }
        maybe_report();
        std::size_t pos = len;
        while (pos > 0) {
          --pos;
          if (++digits[pos] < charset.size()) {
            candidate[pattern.size() + pos] = charset[digits[pos]];
            break;
          }
          digits[pos] = 0;
          candidate[pattern.size() + pos] = charset[0];
          if (pos == 0) {
            pos = len + 1;
            break;
          }
        }
        if (pos == len + 1) {
          break;
        }
      }
    }
  } else {
    ParsedRange r;
    if (!parse_pattern(pattern, r)) {
      return 1;
    }

    if (r.end - r.start == std::numeric_limits<std::uint64_t>::max()) {
      hasTotal = false;
    } else {
      totalSpace = (r.end - r.start) + 1;
    }

    if (live) {
      std::cout << "[*] ";
      if (!user.empty()) {
        std::cout << "user=" << user << ' ';
      }
      std::cout << "testing " << format_candidate(r, r.start) << ".."
                << format_candidate(r, r.end) << " (" << algo_name(algo);
      if (hasTotal) {
        std::cout << ", total=" << totalSpace;
      }
      std::cout << ")\n";
    }

    for (std::uint64_t i = r.start;; ++i) {
      std::string candidate = format_candidate(r, i);
      tried++;
      if (compute_hash(algo, candidate) == targetHash) {
        found = true;
        match = candidate;
        break;
      }
      maybe_report();
      if (i == r.end) {
        break;
      }
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  double elapsed = std::chrono::duration<double>(t1 - t0).count();
  double mhps = (elapsed > 0.0) ? ((static_cast<double>(tried) / 1e6) / elapsed)
                                : 0.0;

  if (found) {
    std::cout << "[+] MATCH (" << algo_name(algo) << "): " << match << " ("
              << tried;
    if (hasTotal) {
      std::cout << "/" << totalSpace;
    }
    std::cout << " tried, " << std::fixed << std::setprecision(4) << elapsed
              << "s, " << std::setprecision(2) << mhps << " MH/s)\n";
    return 0;
  }
  std::cout << "[-] no match (" << tried;
  if (hasTotal) {
    std::cout << "/" << totalSpace;
  }
  std::cout << " tried, " << std::fixed << std::setprecision(4) << elapsed
            << "s, " << std::setprecision(2) << mhps << " MH/s)\n";
  return 1;
}
