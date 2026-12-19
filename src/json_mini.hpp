#pragma once
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace q4t {

struct JsonValue {
    using Object = std::map<std::string, JsonValue>;
    using Array = std::vector<JsonValue>;
    using Variant = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;
    Variant v = nullptr;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool() const { return std::holds_alternative<bool>(v); }
    bool is_int() const { return std::holds_alternative<int64_t>(v); }
    bool is_double() const { return std::holds_alternative<double>(v); }
    bool is_str() const { return std::holds_alternative<std::string>(v); }
    bool is_arr() const { return std::holds_alternative<Array>(v); }
    bool is_obj() const { return std::holds_alternative<Object>(v); }

    int64_t as_i64() const {
        if (is_int()) return std::get<int64_t>(v);
        if (is_double()) return (int64_t)std::get<double>(v);
        throw std::runtime_error("JsonValue not int");
    }
    double as_f64() const {
        if (is_double()) return std::get<double>(v);
        if (is_int()) return (double)std::get<int64_t>(v);
        throw std::runtime_error("JsonValue not number");
    }
    const std::string& as_str() const { return std::get<std::string>(v); }
    const Array& as_arr() const { return std::get<Array>(v); }
    const Object& as_obj() const { return std::get<Object>(v); }

    const JsonValue& at(const std::string& k) const { return as_obj().at(k); }
    bool has(const std::string& k) const { return is_obj() && as_obj().count(k) > 0; }
};

class JsonParser {
    static constexpr int MAX_DEPTH = 512;
    const char* p_;
    const char* end_;
    int depth_ = 0;
    JsonParser(const char* p, const char* end) : p_(p), end_(end) {}

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    std::string parse_string() {
        if (p_ >= end_ || *p_ != '"') throw std::runtime_error("Expected '\"'");
        ++p_;
        std::string out;
        while (p_ < end_ && *p_ != '"') {
            if (*p_ == '\\') {
                ++p_;
                if (p_ >= end_) throw std::runtime_error("Unterminated escape");
                switch (*p_) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 >= end_) throw std::runtime_error("Bad \\u");
                        unsigned cp = 0;
                        for (int i = 1; i <= 4; ++i) {
                            char c = p_[i];
                            cp <<= 4;
                            if (c >= '0' && c <= '9') cp |= (c - '0');
                            else if (c >= 'a' && c <= 'f') cp |= (c - 'a' + 10);
                            else if (c >= 'A' && c <= 'F') cp |= (c - 'A' + 10);
                            else throw std::runtime_error("Invalid hex digit in \\u escape");
                        }
                        if (cp < 0x80) out.push_back((char)cp);
                        else if (cp < 0x800) {
                            out.push_back((char)(0xC0 | (cp >> 6)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back((char)(0xE0 | (cp >> 12)));
                            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        }
                        p_ += 4;
                        break;
                    }
                    default: out.push_back(*p_); break;
                }
                ++p_;
            } else {
                const char* start = p_;
                while (p_ < end_ && *p_ != '"' && *p_ != '\\') ++p_;
                out.append(start, p_ - start);
            }
        }
        if (p_ >= end_ || *p_ != '"') throw std::runtime_error("Unterminated string");
        ++p_;
        return out;
    }

    JsonValue parse_number() {
        const char* start = p_;
        if (*p_ == '-') ++p_;
        const char* int_start = p_;
        while (p_ < end_ && std::isdigit((unsigned char)*p_)) ++p_;
        if (p_ == int_start) throw std::runtime_error("Invalid JSON number");
        bool is_float = false;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            const char* frac_start = p_;
            while (p_ < end_ && std::isdigit((unsigned char)*p_)) ++p_;
            if (p_ == frac_start) throw std::runtime_error("Invalid JSON fraction");
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            const char* exp_start = p_;
            while (p_ < end_ && std::isdigit((unsigned char)*p_)) ++p_;
            if (p_ == exp_start) throw std::runtime_error("Invalid JSON exponent");
        }
        std::string s(start, p_ - start);
        JsonValue val;
        if (is_float) val.v = std::strtod(s.c_str(), nullptr);
        else val.v = (int64_t)std::strtoll(s.c_str(), nullptr, 10);
        return val;
    }

    JsonValue parse_val() {
        skip_ws();
        if (p_ >= end_) throw std::runtime_error("Unexpected EOF");
        char c = *p_;
        if (c == '"') {
            JsonValue j; j.v = parse_string(); return j;
        }
        if (c == '{') {
            if (++depth_ > MAX_DEPTH) throw std::runtime_error("JSON nesting depth exceeded");
            ++p_;
            JsonValue::Object obj;
            skip_ws();
            if (p_ < end_ && *p_ == '}') { ++p_; --depth_; JsonValue j; j.v = std::move(obj); return j; }
            while (true) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (p_ >= end_ || *p_ != ':') throw std::runtime_error("Expected ':'");
                ++p_;
                obj.emplace(std::move(k), parse_val());
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == '}') { ++p_; break; }
                throw std::runtime_error("Expected ',' or '}'");
            }
            --depth_;
            JsonValue j; j.v = std::move(obj); return j;
        }
        if (c == '[') {
            if (++depth_ > MAX_DEPTH) throw std::runtime_error("JSON nesting depth exceeded");
            ++p_;
            JsonValue::Array arr;
            skip_ws();
            if (p_ < end_ && *p_ == ']') { ++p_; --depth_; JsonValue j; j.v = std::move(arr); return j; }
            while (true) {
                arr.push_back(parse_val());
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == ']') { ++p_; break; }
                throw std::runtime_error("Expected ',' or ']'");
            }
            --depth_;
            JsonValue j; j.v = std::move(arr); return j;
        }
        if (c == 't' && end_ - p_ >= 4 && std::string_view(p_, 4) == "true") {
            p_ += 4; JsonValue j; j.v = true; return j;
        }
        if (c == 'f' && end_ - p_ >= 5 && std::string_view(p_, 5) == "false") {
            p_ += 5; JsonValue j; j.v = false; return j;
        }
        if (c == 'n' && end_ - p_ >= 4 && std::string_view(p_, 4) == "null") {
            p_ += 4; JsonValue j; j.v = nullptr; return j;
        }
        if (c == '-' || std::isdigit((unsigned char)c)) return parse_number();
        throw std::runtime_error(std::string("Unexpected char in JSON: ") + c);
    }

public:
    static JsonValue parse(const char* data, size_t len) {
        JsonParser parser{data, data + len};
        return parser.parse_val();
    }
    static JsonValue parse(const std::string& s) {
        return parse(s.data(), s.size());
    }
};

} // namespace q4t
