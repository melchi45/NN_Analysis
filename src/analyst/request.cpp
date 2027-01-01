#include "nn/analyst/request.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>
#include <utility>

namespace nn {
namespace {

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool is_word(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }

// An ASCII word must stand alone; Korean words take endings.
size_t find_word(const std::string& text, const std::string& word, size_t from = 0) {
    for (size_t i = text.find(word, from); i != std::string::npos; i = text.find(word, i + 1)) {
        const bool open = i == 0 || !is_word(text[i - 1]) || !is_word(word.front());
        const size_t end = i + word.size();
        const bool close = end == text.size() || !is_word(text[end]) || !is_word(word.back());
        if (open && close) return i;
    }
    return std::string::npos;
}

bool has_any(const std::string& text, const std::vector<const char*>& parts) {
    return std::any_of(parts.begin(), parts.end(),
                       [&](const char* p) { return text.find(p) != std::string::npos; });
}

struct Unit {
    const char* text;
    double seconds;
};
// Longer ones first: "min" is the start of "minutes".
const Unit kUnits[] = {{"시간", 3600}, {"분", 60},    {"초", 1},      {"hours", 3600}, {"hour", 3600},
                       {"hrs", 3600},  {"hr", 3600},  {"minutes", 60}, {"minute", 60},  {"mins", 60},
                       {"min", 60},    {"seconds", 1}, {"second", 1},   {"secs", 1},     {"sec", 1},
                       {"h", 3600},    {"m", 60},     {"s", 1}};

// "5분", "1.5 hours" at i: the end of it, and its seconds.
size_t read_time(const std::string& s, size_t i, double& seconds) {
    size_t j = i;
    while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
    if (j == i || j - i > 6) return i;
    if (j + 1 < s.size() && s[j] == '.' && std::isdigit(static_cast<unsigned char>(s[j + 1]))) {
        ++j;
        while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
    }
    const double value = std::strtod(s.substr(i, j - i).c_str(), nullptr);
    while (j < s.size() && (s[j] == ' ' || s[j] == '-')) ++j;
    for (const Unit& u : kUnits) {
        const std::string unit = u.text;
        if (s.compare(j, unit.size(), unit) != 0) continue;
        const size_t end = j + unit.size();
        if (is_word(unit.back()) && end < s.size() && is_word(s[end])) continue;
        seconds = value * u.seconds;
        return end;
    }
    return i;
}

void replace_times(PreparedRequest& p) {
    const std::string s = p.text;
    std::string out;
    for (size_t i = 0; i < s.size();) {
        double seconds = 0;
        const bool starts = std::isdigit(static_cast<unsigned char>(s[i])) &&
                            (i == 0 || (!is_word(s[i - 1]) && s[i - 1] != '.' && s[i - 1] != '@'));
        size_t end = starts ? read_time(s, i, seconds) : i;
        if (end == i) {
            out += s[i++];
            continue;
        }
        // "1시간 30분" is one time.
        for (;;) {
            size_t j = end;
            while (j < s.size() && s[j] == ' ') ++j;
            double more = 0;
            const size_t next = read_time(s, j, more);
            if (next == j) break;
            seconds += more;
            end = next;
        }
        p.seconds.push_back(seconds);
        out += "$" + std::to_string(p.seconds.size());
        i = end;
    }
    p.text = out;
}

void replace_camera(PreparedRequest& p, size_t at, size_t length, const std::string& id) {
    auto known = std::find(p.cameras.begin(), p.cameras.end(), id);
    if (known == p.cameras.end()) known = p.cameras.insert(p.cameras.end(), id);
    p.text.replace(at, length, "@" + std::to_string(known - p.cameras.begin() + 1));
}

// "camera b", "카메라 2": by the place in the list.
void replace_places(PreparedRequest& p, const std::vector<CameraName>& cameras) {
    for (const std::string word : {"카메라", "camera", "cam"}) {
        for (size_t i = find_word(p.text, word); i != std::string::npos; i = find_word(p.text, word, i + 1)) {
            size_t j = i + word.size();
            while (j < p.text.size() && (p.text[j] == ' ' || p.text[j] == '-' || p.text[j] == '#')) ++j;
            size_t end = j;
            while (end < p.text.size() && is_word(p.text[end])) ++end;
            const std::string place = p.text.substr(j, end - j);
            size_t n = 0;
            if (place.size() == 1 && place[0] >= 'a' && place[0] <= 'z') n = static_cast<size_t>(place[0] - 'a') + 1;
            else if (!place.empty() && place.size() <= 3 && std::all_of(place.begin(), place.end(), [](char c) { return c >= '0' && c <= '9'; }))
                n = static_cast<size_t>(std::atoi(place.c_str()));
            // "a camera a person ...": the article, not a place.
            if (n == 1 && place == "a" && end < p.text.size() && p.text[end] == ' ' && word != "카메라" &&
                find_word(p.text, "person", end) == end + 1)
                n = 0;
            if (n >= 1 && n <= cameras.size()) replace_camera(p, i, end - i, cameras[n - 1].id);
        }
    }
}

const std::vector<std::pair<const char*, std::vector<const char*>>> kObjects = {
    {"truck", {"트럭", "truck"}},
    {"bus", {"버스", "bus"}},
    {"motorcycle", {"오토바이", "motorcycle", "motorbike"}},
    {"bicycle", {"자전거", "bicycle", "bike"}},
    {"vehicle", {"차량", "자동차", "vehicle", "traffic", "차가", "차를", "차는", "차 "}},
    {"car", {"승용차", "cars", "car "}},
    {"person", {"사람", "인물", "누가", "누군가", "인원", "보행자", "행인", "person", "people", "somebody", "someone", "anybody", "anyone", "pedestrian", "human", "who"}},
};

}  // namespace

const char* Request::kind_name(Kind k) {
    static const char* const names[] = {"none", "find", "count", "loiter", "same"};
    return names[k];
}

PreparedRequest prepare_request(const std::string& text, const std::vector<CameraName>& cameras) {
    PreparedRequest p;
    p.text = lower(text);
    // The longest names first: "gate 10" is not "gate 1".
    std::vector<std::pair<std::string, std::string>> names;
    for (const CameraName& c : cameras)
        for (const std::string& n : {c.name, c.id})
            if (n.size() >= 2) names.emplace_back(lower(n), c.id);
    std::stable_sort(names.begin(), names.end(), [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    for (const auto& n : names)
        for (size_t i = find_word(p.text, n.first); i != std::string::npos; i = find_word(p.text, n.first, i + 1))
            replace_camera(p, i, n.first.size(), n.second);
    replace_places(p, cameras);
    replace_times(p);
    return p;
}

std::string choose_by_keywords(const PreparedRequest& p) {
    const std::string text = p.text + " ";
    std::string object;
    for (const auto& o : kObjects) {
        if (object.empty() && has_any(text, o.second)) object = o.first;
    }
    std::string kind;
    if (has_any(text, {"같은", "동일", "다른 카메라", "재식별", "식별", "identif", "same", "another camera", "other camera", "also on"})) kind = "same";
    else if (has_any(text, {"배회", "서성", "머무", "머물", "오래", "loiter", "linger", "stay", " hang", "wander"}) || !p.seconds.empty()) kind = "loiter";
    else if (has_any(text, {"몇", "세어", "세줘", "수를", "수는", "count", "how many", "number of"})) kind = "count";
    else if (has_any(text, {"찾", "있", "보이", "나오", "분석", "확인", "show", "find", "which", "see", "detect", "where", "any", "is there", "are there"})) kind = "find";
    if (object.empty() && (kind == "loiter" || kind == "same")) object = "person";
    if (kind.empty() || object.empty()) return "none";
    return complete_choice(kind + " " + object, p);
}

std::string complete_choice(const std::string& kind_and_object, const PreparedRequest& p) {
    std::string out = kind_and_object;
    if (!p.cameras.empty()) out += " @1";
    if (out.compare(0, 6, "loiter") == 0 && !p.seconds.empty()) out += " $1";
    return out;
}

Request read_choice(const std::string& choice, const PreparedRequest& p) {
    std::istringstream in(choice);
    std::string kind, object, more;
    in >> kind >> object;
    Request r;
    for (const Request::Kind k : {Request::kFind, Request::kCount, Request::kLoiter, Request::kSame})
        if (kind == Request::kind_name(k)) r.kind = k;
    if (r.kind == Request::kNone) return r;
    if (std::none_of(kObjects.begin(), kObjects.end(), [&](const auto& o) { return object == o.first; })) return Request();
    r.object = object;
    while (in >> more) {
        const size_t n = more.size() > 1 ? static_cast<size_t>(std::atoi(more.c_str() + 1)) : 0;
        if (more[0] == '@' && n >= 1 && n <= p.cameras.size()) r.camera = p.cameras[n - 1];
        else if (more[0] == '$' && n >= 1 && n <= p.seconds.size()) r.seconds = p.seconds[n - 1];
        else if (more[0] != '@' && more[0] != '$') return Request();
    }
    return r;
}

bool object_matches(const std::string& object, const std::string& type) {
    if (object == "vehicle") return type == "car" || type == "truck" || type == "bus" || type == "motorcycle";
    return object == type;
}

}  // namespace nn
