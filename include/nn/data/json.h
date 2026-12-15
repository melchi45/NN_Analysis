// Minimal JSON reader and string escaping, enough for JSON Lines chat data.
//
// Supports objects, arrays, strings (with \n, \", \\, \uXXXX escapes and
// surrogate pairs), numbers, true, false and null. Numbers are kept as their
// text; chat data only needs strings.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace nn {
namespace json {

struct Value {
    enum Type { kNull, kBool, kNumber, kString, kArray, kObject };
    Type type = kNull;
    bool boolean = false;
    std::string text;                      // string value, or the number as written
    std::vector<Value> items;              // array
    std::map<std::string, Value> members;  // object

    bool is_string() const { return type == kString; }
    bool is_array() const { return type == kArray; }
    bool is_object() const { return type == kObject; }
    // Member of an object, or nullptr if missing (or not an object).
    const Value* find(const std::string& key) const;
};

// Parses one JSON document; throws std::runtime_error with the position on
// malformed input or trailing characters.
Value parse(const std::string& s);

// Escapes a UTF-8 string for use between double quotes.
std::string escape(const std::string& s);

}  // namespace json
}  // namespace nn
