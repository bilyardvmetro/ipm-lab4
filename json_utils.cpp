#include "json_utils.h"

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

JsonValue::JsonValue() : value_(nullptr) {}

JsonValue::JsonValue(Storage value) : value_(std::move(value)) {}

bool JsonValue::is_null() const { return std::holds_alternative<std::nullptr_t>(value_); }
bool JsonValue::is_bool() const { return std::holds_alternative<bool>(value_); }
bool JsonValue::is_number() const { return std::holds_alternative<double>(value_); }
bool JsonValue::is_string() const { return std::holds_alternative<std::string>(value_); }
bool JsonValue::is_array() const { return std::holds_alternative<Array>(value_); }
bool JsonValue::is_object() const { return std::holds_alternative<Object>(value_); }

bool JsonValue::as_bool() const { return std::get<bool>(value_); }
double JsonValue::as_number() const { return std::get<double>(value_); }
const std::string& JsonValue::as_string() const { return std::get<std::string>(value_); }
const JsonValue::Array& JsonValue::as_array() const { return std::get<Array>(value_); }
const JsonValue::Object& JsonValue::as_object() const { return std::get<Object>(value_); }

bool JsonValue::has_key(const std::string& key) const {
    if (!is_object()) {
        return false;
    }
    return as_object().find(key) != as_object().end();
}

const JsonValue& JsonValue::at(const std::string& key) const {
    return as_object().at(key);
}

namespace {

class JsonParser {
public:
    explicit JsonParser(std::string source) : source_(std::move(source)) {}

    JsonValue parse() {
        JsonValue result = parse_value();
        skip_whitespace();
        if (!is_end()) {
            throw error("Unexpected trailing characters");
        }
        return result;
    }

private:
    std::string source_;
    std::size_t position_ = 0;

    JsonValue parse_value() {
        skip_whitespace();
        if (is_end()) {
            throw error("Unexpected end of input");
        }

        const char ch = source_[position_];
        if (ch == '{') {
            return JsonValue(parse_object());
        }
        if (ch == '[') {
            return JsonValue(parse_array());
        }
        if (ch == '"') {
            return JsonValue(parse_string());
        }
        if (ch == 't') {
            consume_literal("true");
            return JsonValue(true);
        }
        if (ch == 'f') {
            consume_literal("false");
            return JsonValue(false);
        }
        if (ch == 'n') {
            consume_literal("null");
            return JsonValue(nullptr);
        }
        if (ch == '-' || std::isdigit(static_cast<unsigned char>(ch))) {
            return JsonValue(parse_number());
        }
        throw error("Unexpected character while parsing JSON");
    }

    JsonValue::Object parse_object() {
        expect('{');
        JsonValue::Object object;
        skip_whitespace();
        if (peek('}')) {
            expect('}');
            return object;
        }

        while (true) {
            skip_whitespace();
            if (!peek('"')) {
                throw error("Expected string key");
            }
            const std::string key = parse_string();
            skip_whitespace();
            expect(':');
            object.emplace(key, parse_value());
            skip_whitespace();
            if (peek('}')) {
                expect('}');
                break;
            }
            expect(',');
        }
        return object;
    }

    JsonValue::Array parse_array() {
        expect('[');
        JsonValue::Array array;
        skip_whitespace();
        if (peek(']')) {
            expect(']');
            return array;
        }

        while (true) {
            array.push_back(parse_value());
            skip_whitespace();
            if (peek(']')) {
                expect(']');
                break;
            }
            expect(',');
        }
        return array;
    }

    std::string parse_string() {
        expect('"');
        std::string result;
        while (!is_end()) {
            const char ch = source_[position_++];
            if (ch == '"') {
                return result;
            }
            if (ch == '\\') {
                if (is_end()) {
                    throw error("Unexpected end of escape sequence");
                }
                const char escaped = source_[position_++];
                switch (escaped) {
                    case '"':
                    case '\\':
                    case '/':
                        result.push_back(escaped);
                        break;
                    case 'b':
                        result.push_back('\b');
                        break;
                    case 'f':
                        result.push_back('\f');
                        break;
                    case 'n':
                        result.push_back('\n');
                        break;
                    case 'r':
                        result.push_back('\r');
                        break;
                    case 't':
                        result.push_back('\t');
                        break;
                    case 'u':
                        throw error("Unicode escape sequences are not supported");
                    default:
                        throw error("Invalid escape sequence");
                }
            } else {
                result.push_back(ch);
            }
        }
        throw error("Unterminated string literal");
    }

    double parse_number() {
        const std::size_t start = position_;
        if (peek('-')) {
            ++position_;
        }
        consume_digits();
        if (peek('.')) {
            ++position_;
            consume_digits();
        }
        if (peek('e') || peek('E')) {
            ++position_;
            if (peek('+') || peek('-')) {
                ++position_;
            }
            consume_digits();
        }
        return std::stod(source_.substr(start, position_ - start));
    }

    void consume_digits() {
        if (is_end() || !std::isdigit(static_cast<unsigned char>(source_[position_]))) {
            throw error("Expected digits");
        }
        while (!is_end() && std::isdigit(static_cast<unsigned char>(source_[position_]))) {
            ++position_;
        }
    }

    void consume_literal(const std::string& literal) {
        if (source_.compare(position_, literal.size(), literal) != 0) {
            throw error("Invalid literal");
        }
        position_ += literal.size();
    }

    void skip_whitespace() {
        while (!is_end() && std::isspace(static_cast<unsigned char>(source_[position_]))) {
            ++position_;
        }
    }

    void expect(char expected) {
        skip_whitespace();
        if (is_end() || source_[position_] != expected) {
            std::ostringstream message;
            message << "Expected '" << expected << "'";
            throw error(message.str());
        }
        ++position_;
    }

    bool peek(char expected) const {
        return !is_end() && source_[position_] == expected;
    }

    bool is_end() const {
        return position_ >= source_.size();
    }

    std::runtime_error error(const std::string& message) const {
        std::ostringstream stream;
        stream << message << " at byte " << position_;
        return std::runtime_error(stream.str());
    }
};

}  // namespace

JsonValue parse_json_file(const fs::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Failed to open JSON file: " + path.string());
    }

    std::ostringstream buffer;
    buffer << input.rdbuf();
    return JsonParser(buffer.str()).parse();
}
