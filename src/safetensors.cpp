#include "blackwell/safetensors.hpp"

#include <cctype>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace blackwell {

namespace {

struct JsonCursor {
    const std::string& s;
    size_t             pos = 0;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    char peek() {
        skip_ws();
        if (pos >= s.size()) throw std::runtime_error("Unexpected EOF in safetensors JSON header");
        return s[pos];
    }

    void expect(char c) {
        if (peek() != c) {
            throw std::runtime_error(std::string("Expected '") + c + "' in safetensors JSON header");
        }
        ++pos;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= s.size()) throw std::runtime_error("Unterminated escape in JSON string");
                char e = s[pos++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    uint64_t parse_u64() {
        skip_ws();
        size_t start = pos;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
        if (pos == start) throw std::runtime_error("Expected integer in safetensors JSON header");
        return std::stoull(s.substr(start, pos - start));
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++pos;
            if (peek() == '}') { ++pos; return; }
            for (;;) {
                (void)parse_string();
                expect(':');
                skip_value();
                if (peek() == ',') { ++pos; continue; }
                expect('}');
                return;
            }
        } else if (c == '[') {
            ++pos;
            if (peek() == ']') { ++pos; return; }
            for (;;) {
                skip_value();
                if (peek() == ',') { ++pos; continue; }
                expect(']');
                return;
            }
        } else {
            while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
                   !std::isspace(static_cast<unsigned char>(s[pos]))) {
                ++pos;
            }
        }
    }
};

} // namespace

SafetensorsFile::SafetensorsFile(const std::string& path) : path_(path) {
    std::ifstream f(path_, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open safetensors file: " + path_);

    uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), 8);
    if (!f || header_len == 0 || header_len > 256ULL * 1024 * 1024) {
        throw std::runtime_error("Invalid safetensors header length in: " + path_);
    }

    std::string header(static_cast<size_t>(header_len), '\0');
    f.read(header.data(), static_cast<std::streamsize>(header_len));
    if (!f) throw std::runtime_error("Failed to read safetensors header in: " + path_);
    data_base_ = 8ULL + header_len;

    JsonCursor cur{header, 0};
    cur.expect('{');
    if (cur.peek() == '}') return;

    for (;;) {
        std::string key = cur.parse_string();
        cur.expect(':');
        if (key == "__metadata__") {
            cur.skip_value();
        } else {
            SafetensorInfo ti;
            ti.name = key;
            cur.expect('{');
            if (cur.peek() != '}') {
                for (;;) {
                    std::string field = cur.parse_string();
                    cur.expect(':');
                    if (field == "dtype") {
                        ti.dtype = cur.parse_string();
                    } else if (field == "shape") {
                        cur.expect('[');
                        if (cur.peek() != ']') {
                            for (;;) {
                                ti.shape.push_back(static_cast<int64_t>(cur.parse_u64()));
                                if (cur.peek() == ',') { ++cur.pos; continue; }
                                break;
                            }
                        }
                        cur.expect(']');
                    } else if (field == "data_offsets") {
                        cur.expect('[');
                        ti.data_begin = cur.parse_u64();
                        cur.expect(',');
                        ti.data_end = cur.parse_u64();
                        cur.expect(']');
                    } else {
                        cur.skip_value();
                    }
                    if (cur.peek() == ',') { ++cur.pos; continue; }
                    break;
                }
            }
            cur.expect('}');
            uint64_t ne = 1;
            for (int64_t d : ti.shape) ne *= static_cast<uint64_t>(d);
            ti.n_elems = ne;
            tensors_.emplace(ti.name, std::move(ti));
        }
        if (cur.peek() == ',') { ++cur.pos; continue; }
        break;
    }
    cur.expect('}');
}

bool SafetensorsFile::has_tensor(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const SafetensorInfo& SafetensorsFile::tensor_info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Missing tensor in safetensors: " + name);
    }
    return it->second;
}

std::vector<bf16> SafetensorsFile::read_bf16(const std::string& name) const {
    const auto& ti = tensor_info(name);
    std::ifstream f(path_, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to reopen safetensors: " + path_);
    f.seekg(static_cast<std::streamoff>(data_base_ + ti.data_begin), std::ios::beg);

    std::vector<bf16> out(static_cast<size_t>(ti.n_elems));
    if (ti.dtype == "BF16") {
        f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(ti.data_end - ti.data_begin));
    } else if (ti.dtype == "F32") {
        std::vector<float> tmp(static_cast<size_t>(ti.n_elems));
        f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(ti.data_end - ti.data_begin));
        for (size_t i = 0; i < out.size(); ++i) out[i] = __float2bfloat16_rn(tmp[i]);
    } else if (ti.dtype == "F16") {
        std::vector<__half> tmp(static_cast<size_t>(ti.n_elems));
        f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(ti.data_end - ti.data_begin));
        for (size_t i = 0; i < out.size(); ++i) out[i] = __float2bfloat16_rn(__half2float(tmp[i]));
    } else {
        throw std::runtime_error("Unsupported safetensors dtype " + ti.dtype + " for " + name);
    }
    if (!f) throw std::runtime_error("Failed reading tensor bytes: " + name);
    return out;
}

std::vector<float> SafetensorsFile::read_f32(const std::string& name) const {
    auto bf = read_bf16(name);
    std::vector<float> out(bf.size());
    for (size_t i = 0; i < bf.size(); ++i) out[i] = __bfloat162float(bf[i]);
    return out;
}

} // namespace blackwell
