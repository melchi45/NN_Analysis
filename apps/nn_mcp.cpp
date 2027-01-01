// Video analysis on request for camera programs, as an MCP server (chapter 10).
//
//   nn_mcp                       one JSON-RPC message per line on stdin and stdout
//
// Tools: analyze {request | session, cameras}, stop {session}, status {}.
// Nothing but messages goes to stdout; stderr is for the log.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <stdio.h>
#endif

#include "nn/analyst/analyst.h"
#include "nn/data/json.h"

using namespace nn;

namespace {

const char* const kVersion = "0.1.0";
const char* const kProtocols[] = {"2025-06-18", "2025-03-26", "2024-11-05"};
constexpr size_t kMaxLine = 64u * 1024 * 1024;
constexpr size_t kMaxCameras = 64, kMaxObjects = 300, kMaxVector = 4096, kMaxSessions = 16, kMaxRequest = 1000;
constexpr double kSessionIdle = 600;  // seconds without a call

struct RpcError {
    int code;
    std::string message;
};

std::string quote(const std::string& s) { return "\"" + json::escape(s) + "\""; }

std::string num(double v) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream o;
    o.precision(6);
    o << v;
    return o.str();
}

double number(const json::Value* v, double fallback) {
    if (v == nullptr || v->type != json::Value::kNumber) return fallback;
    const double d = std::strtod(v->text.c_str(), nullptr);
    return std::isfinite(d) ? d : fallback;
}

std::string text(const json::Value* v) { return v != nullptr && v->is_string() ? v->text : std::string(); }

double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

const char* const kTools = R"([
{"name":"analyze","title":"Analyze cameras","description":"Answers a request in plain words (Korean or English) about what cameras see now: which cameras show people or vehicles, how many, whether somebody stays longer than a time, or whether a person is also on another camera (by clothes and shape; a suggestion, not an identification). Send 'request' first. When the answer has 'continues': true, call again every few seconds with its 'session' and new data, and no request.","inputSchema":{"type":"object","properties":{"request":{"type":"string","description":"What to find out. Left out when 'session' is given."},"session":{"type":"string"},"cameras":{"type":"array","items":{"type":"object","properties":{"id":{"type":"string"},"name":{"type":"string"},"time":{"type":"number","description":"Of the picture, in milliseconds"},"objects":{"type":"array","description":"What was found in the picture; positions are parts of it, 0 to 1","items":{"type":"object","properties":{"type":{"type":"string","enum":["person","car","truck","bus","motorcycle","bicycle"]},"confidence":{"type":"number"},"x":{"type":"number"},"y":{"type":"number"},"width":{"type":"number"},"height":{"type":"number"},"track":{"type":"integer","description":"The same number for the same object in later calls"},"vector":{"type":"array","items":{"type":"number"},"description":"Clothes and shape of a person, to compare"}},"required":["type","x","y","width","height"]}}},"required":["id"]}}},"required":["cameras"]}},
{"name":"stop","title":"Stop a request","description":"Ends a request that goes on and forgets everybody it followed.","inputSchema":{"type":"object","properties":{"session":{"type":"string"}},"required":["session"]}},
{"name":"status","title":"Status","description":"Version, and what this build can do.","inputSchema":{"type":"object","properties":{}},"annotations":{"readOnlyHint":true}}
])";

class Server {
public:
    // The answer as one line, empty for a notification.
    std::string handle(const std::string& line) {
        std::string id = "null";
        try {
            json::Value message;
            try {
                message = json::parse(line);
            } catch (const std::exception& e) {
                throw RpcError{-32700, e.what()};
            }
            const json::Value* given = message.find("id");
            if (given != nullptr && given->is_string()) id = quote(given->text);
            else if (given != nullptr && given->type == json::Value::kNumber) id = given->text;
            const std::string method = text(message.find("method"));
            if (given == nullptr) return "";  // a notification
            if (method.empty()) throw RpcError{-32600, "no method"};
            const std::string result = call(method, message.find("params"));
            return "{\"jsonrpc\":\"2.0\",\"id\":" + id + ",\"result\":" + result + "}";
        } catch (const RpcError& e) {
            return "{\"jsonrpc\":\"2.0\",\"id\":" + id + ",\"error\":{\"code\":" + std::to_string(e.code) + ",\"message\":" + quote(e.message) + "}}";
        }
    }

private:
    struct Open {
        Session session;
        double used;
    };

    std::string call(const std::string& method, const json::Value* params) {
        if (method == "initialize") {
            std::string version = params != nullptr ? text(params->find("protocolVersion")) : "";
            bool known = false;
            for (const char* p : kProtocols) known = known || version == p;
            if (!known) version = kProtocols[0];
            return "{\"protocolVersion\":" + quote(version) + ",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"nn-analysis\",\"title\":\"NN_Analysis\",\"version\":" + quote(kVersion) + "}}";
        }
        if (method == "ping") return "{}";
        if (method == "tools/list") {
            std::string tools = kTools;
            for (size_t i = tools.find('\n'); i != std::string::npos; i = tools.find('\n', i)) tools.erase(i, 1);
            return "{\"tools\":" + tools + "}";
        }
        if (method != "tools/call") throw RpcError{-32601, "unknown method " + method};
        const std::string name = params != nullptr ? text(params->find("name")) : "";
        static const json::Value none;
        const json::Value* given = params != nullptr ? params->find("arguments") : nullptr;
        const json::Value& args = given != nullptr ? *given : none;
        try {
            if (name == "analyze") return analyze(args);
            if (name == "stop") return stop(args);
            if (name == "status") return status();
        } catch (const std::invalid_argument& e) {
            return "{\"content\":[{\"type\":\"text\",\"text\":" + quote(e.what()) + "}],\"isError\":true}";
        }
        throw RpcError{-32602, "unknown tool " + name};
    }

    static std::string result(const std::string& summary, const std::string& structured) {
        return "{\"content\":[{\"type\":\"text\",\"text\":" + quote(summary) + "}],\"structuredContent\":" + structured + "}";
    }

    static std::string status() {
        return result(std::string("NN_Analysis ") + kVersion + ": requests understood by keywords, no pictures",
                      std::string("{\"version\":") + quote(kVersion) + ",\"understands\":\"keywords\",\"pictures\":false}");
    }

    std::string stop(const json::Value& args) {
        const bool was = sessions_.erase(text(args.find("session"))) > 0;
        return result(was ? "Stopped" : "No such session", std::string("{\"stopped\":") + (was ? "true" : "false") + "}");
    }

    static std::vector<CameraView> read_cameras(const json::Value& args) {
        const json::Value* list = args.find("cameras");
        if (list == nullptr || !list->is_array() || list->items.empty()) throw std::invalid_argument("'cameras' is missing");
        if (list->items.size() > kMaxCameras) throw std::invalid_argument("at most " + std::to_string(kMaxCameras) + " cameras");
        std::vector<CameraView> views;
        for (const json::Value& c : list->items) {
            CameraView v;
            v.id = text(c.find("id"));
            if (v.id.empty()) throw std::invalid_argument("a camera without 'id'");
            v.name = text(c.find("name"));
            const double ms = number(c.find("time"), -1);
            v.time = ms >= 0 ? ms / 1000 : now_seconds();
            const json::Value* objects = c.find("objects");
            if (objects != nullptr && objects->is_array()) {
                for (const json::Value& o : objects->items) {
                    if (v.objects.size() >= kMaxObjects) break;
                    SeenObject s;
                    s.type = text(o.find("type"));
                    s.confidence = number(o.find("confidence"), 1);
                    s.x = number(o.find("x"), -1);
                    s.y = number(o.find("y"), -1);
                    s.width = number(o.find("width"), -1);
                    s.height = number(o.find("height"), -1);
                    if (s.type.empty() || s.width <= 0 || s.height <= 0 || s.width > 1 || s.height > 1 || s.x < -1 || s.y < -1 || s.x > 1 || s.y > 1)
                        throw std::invalid_argument("an object of camera " + v.id + " has no type or position between 0 and 1");
                    const double track = number(o.find("track"), 0);
                    s.track = track > 0 && track < 2e9 ? static_cast<int>(track) : 0;
                    const json::Value* vector = o.find("vector");
                    if (vector != nullptr && vector->is_array() && vector->items.size() <= kMaxVector)
                        for (const json::Value& x : vector->items) s.vector.push_back(static_cast<float>(number(&x, 0)));
                    v.objects.push_back(std::move(s));
                }
            }
            views.push_back(std::move(v));
        }
        return views;
    }

    std::string analyze(const json::Value& args) {
        const double now = now_seconds();
        for (auto it = sessions_.begin(); it != sessions_.end();) it = now - it->second.used > kSessionIdle ? sessions_.erase(it) : std::next(it);

        const std::vector<CameraView> cameras = read_cameras(args);
        std::string key = text(args.find("session"));
        const std::string request = text(args.find("request"));
        if (!key.empty()) {
            const auto open = sessions_.find(key);
            if (open == sessions_.end()) throw std::invalid_argument("no such session: it was stopped, or not used for 10 minutes");
            open->second.used = now;
            return answer(open->second.session.analyze(cameras), key, cameras);
        }
        if (request.empty() || request.size() > kMaxRequest) throw std::invalid_argument("'request' is missing or longer than " + std::to_string(kMaxRequest) + " bytes");

        std::vector<CameraName> names;
        for (const CameraView& c : cameras) names.push_back({c.id, c.name});
        const PreparedRequest prepared = prepare_request(request, names);
        const Request understood = read_choice(choose_by_keywords(prepared), prepared);
        if (understood.kind == Request::kNone)
            return result("The request was not understood. Ask which cameras show people or vehicles, how many, whether somebody stays longer than a time, or whether a person is also on another camera.",
                          "{\"understood\":{\"kind\":\"none\"},\"continues\":false,\"cameras\":[]}");
        Session session(understood);
        const Answer a = session.analyze(cameras);
        if (!understood.continues()) return answer(a, "", cameras);
        if (sessions_.size() >= kMaxSessions) throw std::invalid_argument("too many requests go on at once; stop one");
        key = "s" + std::to_string(++last_session_);
        sessions_.emplace(key, Open{std::move(session), now});
        return answer(a, key, cameras);
    }

    static std::string answer(const Answer& a, const std::string& session, const std::vector<CameraView>& views) {
        const Request& r = a.request;
        std::ostringstream o;
        o << "{\"understood\":{\"kind\":\"" << Request::kind_name(r.kind) << "\",\"object\":" << quote(r.object);
        if (!r.camera.empty()) o << ",\"camera\":" << quote(r.camera);
        if (r.kind == Request::kLoiter) o << ",\"seconds\":" << num(r.seconds > 0 ? r.seconds : kLoiterSeconds);
        o << "},\"continues\":" << (session.empty() ? "false" : "true");
        if (!session.empty()) o << ",\"session\":" << quote(session);
        if (a.needs_vectors) o << ",\"needsVectors\":true";
        o << ",\"cameras\":[";
        std::ostringstream s;
        size_t found = 0;
        for (size_t i = 0; i < a.cameras.size(); ++i) {
            const CameraAnswer& c = a.cameras[i];
            o << (i > 0 ? "," : "") << "{\"id\":" << quote(c.camera) << ",\"count\":" << c.count << ",\"matches\":[";
            for (size_t k = 0; k < c.matches.size(); ++k) {
                const Match& m = c.matches[k];
                o << (k > 0 ? "," : "") << "{\"type\":" << quote(m.object.type) << ",\"confidence\":" << num(m.object.confidence) << ",\"x\":" << num(m.object.x)
                  << ",\"y\":" << num(m.object.y) << ",\"width\":" << num(m.object.width) << ",\"height\":" << num(m.object.height) << ",\"id\":" << m.id
                  << ",\"seconds\":" << num(m.seconds) << ",\"new\":" << (m.is_new ? "true" : "false");
                if (m.object.track > 0) o << ",\"track\":" << m.object.track;
                if (!m.like_camera.empty()) o << ",\"likeness\":" << num(m.likeness) << ",\"like\":{\"camera\":" << quote(m.like_camera) << ",\"id\":" << m.like_id << "}";
                o << "}";
            }
            o << "]}";
            if (c.matches.empty()) continue;
            std::string name = c.camera;
            for (const CameraView& v : views)
                if (v.id == c.camera && !v.name.empty()) name = v.name;
            s << (found++ > 0 ? "; " : "") << name << ": " << c.matches.size() << " " << r.object;
            if (r.kind == Request::kLoiter) s << " longer than " << num(r.seconds > 0 ? r.seconds : kLoiterSeconds) << " s";
            if (r.kind == Request::kSame) s << " also elsewhere (by clothes and shape, a suggestion)";
        }
        o << "]}";
        return result(found == 0 ? "Nothing found" : s.str(), o.str());
    }

    std::map<std::string, Open> sessions_;
    int last_session_ = 0;
};

// False at the end of the input. A line that is too long is skipped and read as empty.
bool read_line(std::string& line) {
    line.clear();
    bool too_long = false;
    for (int c = std::cin.get(); c != EOF; c = std::cin.get()) {
        if (c == '\n') {
            if (too_long) line = "{";  // answered as a parse error
            return true;
        }
        if (line.size() >= kMaxLine) too_long = true;
        else if (c != '\r') line += static_cast<char>(c);
    }
    return !line.empty();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        const bool asks_version = std::string(argv[1]) == "--version";
        (asks_version ? std::cout : std::cerr) << (asks_version ? kVersion : "nn_mcp is an MCP server: it reads messages from stdin. Options: --version") << "\n";
        return asks_version ? 0 : 2;
    }
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::ios::sync_with_stdio(false);
    Server server;
    std::string line;
    while (read_line(line)) {
        if (line.empty()) continue;
        const std::string out = server.handle(line);
        if (!out.empty()) std::cout << out << "\n" << std::flush;
    }
    return 0;
}
