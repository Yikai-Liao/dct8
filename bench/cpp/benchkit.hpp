// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace benchkit {

template <class Tp>
inline void do_not_optimize(Tp const& value) noexcept {
#if defined(__clang__) || defined(__GNUC__)
  asm volatile("" : : "r,m"(value) : "memory");
#else
  volatile const Tp* sink = &value;
  (void)sink;
#endif
}

inline void clobber_memory() noexcept {
#if defined(__clang__) || defined(__GNUC__)
  asm volatile("" : : : "memory");
#endif
}

inline std::uint64_t fnv1a64(const void* data, std::size_t len,
                             std::uint64_t seed = 0xcbf29ce484222325ULL) noexcept {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  std::uint64_t h = seed;
  for (std::size_t i = 0; i < len; ++i) {
    h ^= static_cast<std::uint64_t>(bytes[i]);
    h *= 0x100000001b3ULL;
  }
  return h;
}

inline std::uint64_t mix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline std::string hex_digest(std::uint64_t digest) {
  std::ostringstream oss;
  oss << std::hex << std::setw(16) << std::setfill('0') << digest;
  return oss.str();
}

struct VerifyResult {
  bool ok = false;
  std::uint64_t digest = 0;
  std::map<std::string, double> aux{};
  std::int64_t peak_extra_bytes = -1;
  std::int64_t rss_bytes = -1;
  std::string error{};
};

class Kernel {
 public:
  virtual ~Kernel() = default;
  virtual void restore(std::size_t /*batch*/) {}
  virtual void run_batch(std::size_t batch) = 0;
  virtual VerifyResult verify(std::size_t batch) = 0;
};

struct CaseDef {
  std::string id;
  std::string operation;
  std::map<std::string, std::string> axes;
  std::uint64_t work_units = 1;
  std::string unit = "ops";
  std::vector<std::string> columns;
  std::function<std::unique_ptr<Kernel>(std::string_view column, std::uint64_t seed)> prepare;
};

namespace detail {

inline std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

using JsonVal = std::variant<std::monostate, std::string, std::uint64_t>;

inline void skip_ws(std::string_view s, std::size_t& i) {
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

inline std::string parse_json_str(std::string_view s, std::size_t& i) {
  if (i >= s.size() || s[i] != '"') throw std::runtime_error("expected '\"'");
  ++i;
  std::string out;
  while (i < s.size()) {
    char c = s[i++];
    if (c == '"') return out;
    if (c == '\\') {
      if (i >= s.size()) throw std::runtime_error("unterminated escape");
      char e = s[i++];
      switch (e) {
        case '"':
        case '\\':
        case '/':
          out.push_back(e);
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          if (i + 4 > s.size()) throw std::runtime_error("short \\u escape");
          unsigned code = 0;
          for (int k = 0; k < 4; ++k) {
            char h = s[i++];
            code <<= 4;
            if (h >= '0' && h <= '9')
              code |= static_cast<unsigned>(h - '0');
            else if (h >= 'a' && h <= 'f')
              code |= static_cast<unsigned>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F')
              code |= static_cast<unsigned>(h - 'A' + 10);
            else
              throw std::runtime_error("invalid \\u hex");
          }
          if (code < 0x80) {
            out.push_back(static_cast<char>(code));
          } else if (code < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
          } else {
            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
          }
          break;
        }
        default:
          throw std::runtime_error("invalid escape");
      }
    } else {
      out.push_back(c);
    }
  }
  throw std::runtime_error("unterminated string");
}

inline std::map<std::string, JsonVal> parse_flat_json(std::string_view s) {
  std::size_t i = 0;
  skip_ws(s, i);
  if (i >= s.size() || s[i] != '{') throw std::runtime_error("expected '{'");
  ++i;
  std::map<std::string, JsonVal> obj;
  skip_ws(s, i);
  if (i < s.size() && s[i] == '}') return obj;
  while (i < s.size()) {
    skip_ws(s, i);
    std::string key = parse_json_str(s, i);
    skip_ws(s, i);
    if (i >= s.size() || s[i] != ':') throw std::runtime_error("expected ':'");
    ++i;
    skip_ws(s, i);
    if (i >= s.size()) throw std::runtime_error("unexpected EOF");
    if (s[i] == '"') {
      obj[key] = parse_json_str(s, i);
    } else if (s[i] >= '0' && s[i] <= '9') {
      std::uint64_t v = 0;
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        auto d = static_cast<std::uint64_t>(s[i] - '0');
        if (v > (std::numeric_limits<std::uint64_t>::max() - d) / 10) {
          throw std::runtime_error("u64 overflow in field " + key);
        }
        v = v * 10 + d;
        ++i;
      }
      if (i < s.size() && (s[i] == '.' || s[i] == 'e' || s[i] == 'E')) {
        throw std::runtime_error("expected integer in field " + key);
      }
      obj[key] = v;
    } else {
      throw std::runtime_error("unsupported JSON value type in field " + key);
    }
    skip_ws(s, i);
    if (i < s.size() && s[i] == ',') {
      ++i;
      continue;
    }
    if (i < s.size() && s[i] == '}') {
      ++i;
      break;
    }
    throw std::runtime_error("expected ',' or '}'");
  }
  return obj;
}

inline std::string req_str(const std::map<std::string, JsonVal>& m, const std::string& k) {
  auto it = m.find(k);
  if (it == m.end() || !std::holds_alternative<std::string>(it->second)) {
    throw std::runtime_error("missing or non-string field: " + k);
  }
  return std::get<std::string>(it->second);
}

inline std::uint64_t req_u64(const std::map<std::string, JsonVal>& m, const std::string& k,
                             std::uint64_t def, bool required = false) {
  auto it = m.find(k);
  if (it == m.end()) {
    if (required) throw std::runtime_error("missing u64 field: " + k);
    return def;
  }
  if (!std::holds_alternative<std::uint64_t>(it->second)) {
    throw std::runtime_error("non-u64 field: " + k);
  }
  return std::get<std::uint64_t>(it->second);
}

inline std::string detect_compiler() {
#if defined(__clang__)
  return std::string("clang++ ") + __clang_version__;
#elif defined(__GNUC__)
  return "g++ " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__);
#elif defined(_MSC_VER)
  return "msvc " + std::to_string(_MSC_VER);
#else
  return "c++20";
#endif
}

inline std::string detect_isa() {
#if defined(__aarch64__) || defined(_M_ARM64)
  return "arm64-neon";
#elif defined(__AVX512F__)
  return "x86-64-v4";
#elif defined(__AVX2__)
  return "x86-64-v3";
#elif defined(__x86_64__) || defined(_M_X64)
  return "x86-64";
#else
  return "generic";
#endif
}

}  // namespace detail

class Registry {
 public:
  void set_flags(std::string flags) { flags_ = std::move(flags); }
  void add_case(CaseDef def) { cases_.push_back(std::move(def)); }

  int run_cli(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
      if (std::string_view(argv[i]) == "--worker") return serve_ipc();
    }
    return run_smoke();
  }

 private:
  int run_smoke() {
    for (const auto& c : cases_) {
      for (const auto& col : c.columns) {
        auto k = c.prepare(col, 1);
        k->restore(1);
        clobber_memory();
        auto t0 = std::chrono::steady_clock::now();
        clobber_memory();
        k->run_batch(1);
        clobber_memory();
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
        auto v = k->verify(1);
        if (!v.ok) {
          std::cerr << "[FAIL] " << c.id << " (" << col << "): " << v.error << "\n";
          return 1;
        }
        std::cout << "[OK] " << c.id << " [" << col << "] " << ns
                  << " ns digest=" << hex_digest(v.digest) << "\n";
      }
    }
    return 0;
  }

  int serve_ipc() {
    std::ios::sync_with_stdio(false);
    std::string line;
    std::unique_ptr<Kernel> prepared;
    const CaseDef* prepared_case = nullptr;

    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      try {
        auto req = detail::parse_flat_json(line);
        std::string action = detail::req_str(req, "action");
        if (action == "info") {
          std::cout << "{\"language\":\"cpp\",\"compiler\":\""
                    << detail::json_escape(detail::detect_compiler()) << "\",\"flags\":\""
                    << detail::json_escape(flags_) << "\",\"isa\":\""
                    << detail::json_escape(detail::detect_isa()) << "\"}\n"
                    << std::flush;
        } else if (action == "list") {
          std::ostringstream oss;
          oss << "{\"cases\":[";
          for (std::size_t i = 0; i < cases_.size(); ++i) {
            const auto& c = cases_[i];
            if (i) oss << ",";
            oss << "{\"id\":\"" << detail::json_escape(c.id) << "\",\"operation\":\""
                << detail::json_escape(c.operation) << "\",\"axes\":{";
            std::size_t ai = 0;
            for (const auto& [ak, av] : c.axes) {
              if (ai++) oss << ",";
              oss << "\"" << detail::json_escape(ak) << "\":\"" << detail::json_escape(av) << "\"";
            }
            oss << "},\"work_units\":" << c.work_units << ",\"unit\":\""
                << detail::json_escape(c.unit) << "\",\"columns\":[";
            for (std::size_t ci = 0; ci < c.columns.size(); ++ci) {
              if (ci) oss << ",";
              oss << "\"" << detail::json_escape(c.columns[ci]) << "\"";
            }
            oss << "]}";
          }
          oss << "]}\n";
          std::cout << oss.str() << std::flush;
        } else if (action == "prepare") {
          std::string case_id = detail::req_str(req, "case_id");
          std::string column = detail::req_str(req, "column");
          std::uint64_t seed = detail::req_u64(req, "seed", 1, false);
          if (seed == 0) throw std::runtime_error("seed must be >= 1");
          prepared.reset();
          prepared_case = nullptr;
          for (const auto& c : cases_) {
            if (c.id == case_id) {
              prepared_case = &c;
              break;
            }
          }
          if (!prepared_case) throw std::runtime_error("Unknown case_id: " + case_id);
          bool col_allowed = false;
          for (const auto& allowed : prepared_case->columns) {
            if (allowed == column) col_allowed = true;
          }
          if (!col_allowed) throw std::runtime_error("Unsupported column: " + column);
          prepared = prepared_case->prepare(column, seed);
          if (!prepared) throw std::runtime_error("Failed to prepare column: " + column);
          std::cout << "{\"id\":\"" << detail::json_escape(case_id)
                    << "\",\"work_units\":" << prepared_case->work_units << ",\"ready\":true}\n"
                    << std::flush;
        } else if (action == "batch") {
          if (!prepared || !prepared_case) throw std::runtime_error("batch called before prepare");
          std::string case_id = detail::req_str(req, "case_id");
          if (case_id != prepared_case->id) {
            throw std::runtime_error("batch case_id does not match prepared case");
          }
          auto batch_u64 = detail::req_u64(req, "batch", 0, true);
          if (batch_u64 < 1) throw std::runtime_error("batch must be >= 1");
          auto batch = static_cast<std::size_t>(batch_u64);

          prepared->restore(batch);
          clobber_memory();
          auto t0 = std::chrono::steady_clock::now();
          clobber_memory();
          prepared->run_batch(batch);
          clobber_memory();
          auto t1 = std::chrono::steady_clock::now();
          auto elapsed_ns = std::max<std::int64_t>(
              1, std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

          VerifyResult vr = prepared->verify(batch);
          if (!vr.ok) throw std::runtime_error("Verification failed: " + vr.error);

          std::ostringstream oss;
          oss << "{\"elapsed_ns\":" << elapsed_ns << ",\"batch\":" << batch
              << ",\"work_units_per_call\":" << prepared_case->work_units << ",\"digest\":\""
              << hex_digest(vr.digest) << "\",\"verified\":true,\"aux\":{";
          std::size_t xi = 0;
          for (const auto& [xk, xv] : vr.aux) {
            if (!std::isfinite(xv)) throw std::runtime_error("Non-finite aux metric: " + xk);
            if (xi++) oss << ",";
            oss << "\"" << detail::json_escape(xk) << "\":" << std::setprecision(12) << xv;
          }
          oss << "}";
          if (vr.peak_extra_bytes >= 0 || vr.rss_bytes >= 0) {
            oss << ",\"resources\":{";
            bool first_res = true;
            if (vr.peak_extra_bytes >= 0) {
              oss << "\"peak_extra_bytes\":" << vr.peak_extra_bytes;
              first_res = false;
            }
            if (vr.rss_bytes >= 0) {
              if (!first_res) oss << ",";
              oss << "\"rss_bytes\":" << vr.rss_bytes;
            }
            oss << "}";
          }
          oss << "}\n";
          std::cout << oss.str() << std::flush;
        } else {
          throw std::runtime_error("Unknown IPC action: " + action);
        }
      } catch (const std::exception& ex) {
        std::cout << "{\"error\":\"" << detail::json_escape(ex.what()) << "\"}\n" << std::flush;
        return 1;
      }
    }
    return 0;
  }

  std::string flags_ = "release";
  std::vector<CaseDef> cases_{};
};

}  // namespace benchkit
