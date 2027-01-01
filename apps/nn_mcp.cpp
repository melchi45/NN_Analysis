// Video analysis on request for camera programs, as an MCP server (chapter 10).
//
//   nn_mcp [--model requests.ckpt] [--chat tools.ckpt] [--detector yolox_nano.onnx] [--device auto|cpu|cuda]
//
// One JSON-RPC message per line on stdin and stdout. Without --model requests
// are read by keywords; without --detector pictures are not looked at; without
// --chat there is no tool `ask`.
// Tools: analyze {request | session, cameras}, stop {session}, status {},
// ask {question, cameras} (chapter 10.7).
// Nothing but messages goes to stdout; stderr is for the log.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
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
#include "nn/analyst/detector.h"
#include "nn/analyst/request_model.h"
#include "nn/args.h"
#include "nn/data/chat.h"
#include "nn/data/json.h"
#include "nn/tools/calls.h"
#include "nn/tools/choose.h"
#include "nn/tools/detect.h"

using namespace nn;

namespace {

const char* const kVersion = "0.1.1";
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
{"name":"analyze","title":"Analyze cameras","description":"Answers a request in plain words (Korean or English) about what cameras see now: which cameras show people or vehicles, how many, whether somebody stays longer than a time, or whether a person is also on another camera (by clothes and shape; a suggestion, not an identification). Send 'request' first. When the answer has 'continues': true, call again every few seconds with its 'session' and new data, and no request.","inputSchema":{"type":"object","properties":{"request":{"type":"string","description":"What to find out. Left out when 'session' is given."},"session":{"type":"string"},"cameras":{"type":"array","items":{"type":"object","properties":{"id":{"type":"string"},"name":{"type":"string"},"time":{"type":"number","description":"Of the picture, in milliseconds"},"picture":{"type":"object","description":"A JPEG in base64, looked at when 'objects' is left out","properties":{"mimeType":{"type":"string","enum":["image/jpeg"]},"data":{"type":"string"}},"required":["mimeType","data"]},"objects":{"type":"array","description":"What was found in the picture; positions are parts of it, 0 to 1","items":{"type":"object","properties":{"type":{"type":"string","enum":["person","car","truck","bus","motorcycle","bicycle"]},"confidence":{"type":"number"},"x":{"type":"number"},"y":{"type":"number"},"width":{"type":"number"},"height":{"type":"number"},"track":{"type":"integer","description":"The same number for the same object in later calls"},"vector":{"type":"array","items":{"type":"number"},"description":"Clothes and shape of a person, to compare"}},"required":["type","x","y","width","height"]}}},"required":["id"]}}},"required":["cameras"]}},
{"name":"stop","title":"Stop a request","description":"Ends a request that goes on and forgets everybody it followed.","inputSchema":{"type":"object","properties":{"session":{"type":"string"}},"required":["session"]}},
{"name":"status","title":"Status","description":"Version, and what this build can do.","inputSchema":{"type":"object","properties":{}},"annotations":{"readOnlyHint":true}}
])";

// Listed only with --chat.
const char* const kAsk = R"({"name":"ask","title":"Ask a question","description":"Answers one question in a sentence, in Korean or English: how many people or vehicles there are, whether there are any, or a calculation. The numbers come from the objects, the detector or the calculator, listed in 'calls'. Nothing is remembered. To watch cameras for longer, use analyze.","inputSchema":{"type":"object","properties":{"question":{"type":"string"},"cameras":{"type":"array","description":"As for analyze: 'objects', or a 'picture' to look at","items":{"type":"object","properties":{"id":{"type":"string"},"name":{"type":"string"},"picture":{"type":"object"},"objects":{"type":"array","items":{"type":"object"}}},"required":["id"]}}},"required":["question"]},"annotations":{"readOnlyHint":true}})";

class Server {
public:
    std::unique_ptr<RequestModel> model;
    std::unique_ptr<Detector> detector;

    // The model that words the answers of `ask`.
    void use_chat(const std::string& checkpoint) {
        std::unique_ptr<Tokenizer> tokenizer;
        std::unique_ptr<LanguageModel> chat = load_language_model(checkpoint, tokenizer);
        const ChatTokenizer* tok = dynamic_cast<const ChatTokenizer*>(tokenizer.get());
        if (tok == nullptr) throw std::runtime_error(checkpoint + " is not a chat checkpoint");
        chat_ = std::move(chat);
        chat_tokenizer_ = std::move(tokenizer);
        chat_tok_ = tok;
    }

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
            if (chat_) tools.insert(tools.size() - 1, std::string(",") + kAsk);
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
            if (name == "ask" && chat_) return ask(args);
            if (name == "status") return status();
        } catch (const std::invalid_argument& e) {
            return "{\"content\":[{\"type\":\"text\",\"text\":" + quote(e.what()) + "}],\"isError\":true}";
        }
        throw RpcError{-32602, "unknown tool " + name};
    }

    static std::string result(const std::string& summary, const std::string& structured) {
        return "{\"content\":[{\"type\":\"text\",\"text\":" + quote(summary) + "}],\"structuredContent\":" + structured + "}";
    }

    std::string status() const {
        const std::string reads = model ? "model" : "keywords";
        return result(std::string("NN_Analysis ") + kVersion + ": requests are read by " + (model ? "a language model" : "keywords") + ", pictures " + (detector ? "on the " + detector->device() : "not at all"),
                      std::string("{\"version\":") + quote(kVersion) + ",\"understands\":" + quote(reads) + ",\"pictures\":" + (detector ? "true,\"device\":" + quote(detector->device()) : "false") + ",\"asks\":" + (chat_ ? "true" : "false") + "}");
    }

    // One question, one sentence. Rules choose what to look up (chapter 11.7), the
    // model words it, and a sentence that does not fit the result is left out.
    std::string ask(const json::Value& args) {
        const std::string question = text(args.find("question"));
        if (question.empty() || question.size() > kMaxRequest) throw std::invalid_argument("'question' is missing or longer than " + std::to_string(kMaxRequest) + " bytes");
        std::vector<const json::Value*> pictures;
        std::vector<CameraView> cameras;
        const json::Value* given = args.find("cameras");
        if (given != nullptr && given->is_array() && !given->items.empty()) cameras = read_cameras(args, pictures);

        // A camera named in the question is the only one that is looked at.
        std::vector<CameraName> names;
        for (const CameraView& c : cameras) names.push_back({c.id, c.name});
        const PreparedRequest prepared = prepare_request(question, names);
        const std::string only = prepared.cameras.empty() ? std::string() : prepared.cameras[0];
        if (!only.empty())
            for (size_t i = cameras.size(); i-- > 0;)
                if (cameras[i].id != only) {
                    cameras.erase(cameras.begin() + static_cast<std::ptrdiff_t>(i));
                    pictures.erase(pictures.begin() + static_cast<std::ptrdiff_t>(i));
                }

        const std::vector<std::string> chosen = choose_tools_by_keywords(question, static_cast<int>(cameras.size()));
        std::vector<ToolValue> images;
        for (size_t i = 0; i < cameras.size(); ++i) {
            const std::string call = "detect(@" + std::to_string(i + 1) + ")";
            if (pictures[i] != nullptr && std::find(chosen.begin(), chosen.end(), call) != chosen.end()) cameras[i].objects = look(*pictures[i], cameras[i].id);
            Picture stands_for;  // the camera: the tool below has its objects already
            stands_for.width = stands_for.height = 1;
            stands_for.rgb.resize(3);
            images.push_back(ToolValue::of(std::move(stands_for)));
        }
        Tool detect;
        detect.name = "detect";
        detect.inputs = {{"image", ToolValue::kImage}};
        detect.run = [&](const std::vector<ToolValue>& in) {
            for (size_t i = 0; i < images.size(); ++i)
                if (images[i].image == in[0].image) return describe_objects(cameras[i].objects);
            throw std::runtime_error("no such picture");
        };

        std::string calls, found;
        std::vector<std::string> said;
        for (size_t i = 0; i < cameras.size(); ++i) {
            if (std::find(chosen.begin(), chosen.end(), "detect(@" + std::to_string(i + 1) + ")") == chosen.end()) continue;
            said.push_back(describe_objects(cameras[i].objects));
            calls += (calls.empty() ? "" : ",") + std::string("{\"tool\":\"detect\",\"camera\":") + quote(cameras[i].id) + ",\"result\":" + quote(said.back()) + "}";
            found += (found.empty() ? "" : "; ") + (cameras[i].name.empty() ? cameras[i].id : cameras[i].name) + ": " + said.back();
        }
        // The model has learned to speak about one or two pictures. With more, or
        // when they don't fit into its context, the results stand for themselves.
        std::string sentence;
        if (said.size() <= 2) {
            if (said.empty() || images.size() > 2) images.resize(std::min<size_t>(images.size(), 2));
            ToolRegistry registry;
            registry.add(detect);
            ToolCalls tools(std::move(registry), images);
            const std::string marked = tools.mark(question);
            size_t tokens = chat_tok_->encode(marked, true).size() + 64;
            for (const std::string& s : said) tokens += s.size() + 14;
            if (tokens <= static_cast<size_t>(chat_->context_size())) {
                SamplingOptions greedy;
                greedy.top_k = 1;
                Rng rng(1);
                std::string raw;
                sentence = chat_reply_after(*chat_, *chat_tok_, {{"user", marked}}, chosen, 64, greedy, rng, CalculatorMode(true, true), &raw, tools);
                if (!agrees_with_results(sentence, said)) sentence.clear();
                raw = tools.strip(raw);
                std::string sum, sum_result;  // the last calculation
                for (size_t at = raw.find("<<"); at != std::string::npos; at = raw.find("<<", at + 2)) {
                    const size_t eq = raw.find('=', at), end = raw.find(">>", at);
                    if (eq == std::string::npos || end == std::string::npos || eq > end) break;
                    sum = raw.substr(at + 2, eq - at - 2);
                    sum_result = raw.substr(eq + 1, end - eq - 1);
                    calls += (calls.empty() ? "" : ",") + std::string("{\"tool\":\"calc\",\"input\":") + quote(sum) + ",\"result\":" + quote(sum_result) + "}";
                }
                if (!sum.empty() && !holds_number(sentence, sum_result)) {
                    sentence.clear();
                    found += (found.empty() ? "" : "; ") + sum + " = " + sum_result;
                }
            } else if (said.empty()) {
                throw std::invalid_argument("the question is too long for this model");
            }
        }
        if (sentence.empty() && found.empty()) found = "I can count people and vehicles on the cameras, and calculate.";
        const std::string answer = sentence.empty() ? found : sentence;
        return result(sentence.empty() || said.empty() ? answer : answer + " (" + found + ")", "{\"answer\":" + quote(answer) + ",\"worded\":" + (sentence.empty() ? "false" : "true") + ",\"calls\":[" + calls + "]}");
    }

    std::string choose(const PreparedRequest& prepared) {
        const std::string choice = model ? model->choose(prepared) : "";
        return choice.empty() ? choose_by_keywords(prepared) : choice;
    }

    std::vector<SeenObject> look(const json::Value& picture, const std::string& camera) {
        if (!detector) throw std::invalid_argument("camera " + camera + " has no 'objects', and this nn_mcp was started without --detector");
        if (text(picture.find("mimeType")) != "image/jpeg") throw std::invalid_argument("camera " + camera + ": only image/jpeg is read");
        try {
            return detector->find(decode_jpeg(decode_base64(text(picture.find("data")))));
        } catch (const std::exception& e) {
            throw std::invalid_argument("camera " + camera + ": " + e.what());
        }
    }

    std::string stop(const json::Value& args) {
        const bool was = sessions_.erase(text(args.find("session"))) > 0;
        return result(was ? "Stopped" : "No such session", std::string("{\"stopped\":") + (was ? "true" : "false") + "}");
    }

    // The cameras with their objects. pictures[i] is the picture of camera i when
    // it has no objects, else null: look_at() turns those into objects.
    static std::vector<CameraView> read_cameras(const json::Value& args, std::vector<const json::Value*>& pictures) {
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
            const json::Value* picture = c.find("picture");
            pictures.push_back(objects == nullptr || !objects->is_array() ? picture : nullptr);
            views.push_back(std::move(v));
        }
        return views;
    }

    // Looks at the pictures this request needs: when it names a camera, only at
    // that one, unless it compares the camera with the others.
    void look_at(const Request& request, std::vector<CameraView>& cameras, const std::vector<const json::Value*>& pictures) {
        for (size_t i = 0; i < cameras.size(); ++i) {
            if (pictures[i] == nullptr) continue;
            if (!request.camera.empty() && request.kind != Request::kSame && cameras[i].id != request.camera) continue;
            cameras[i].objects = look(*pictures[i], cameras[i].id);
        }
    }

    std::string analyze(const json::Value& args) {
        const double now = now_seconds();
        for (auto it = sessions_.begin(); it != sessions_.end();) it = now - it->second.used > kSessionIdle ? sessions_.erase(it) : std::next(it);

        std::vector<const json::Value*> pictures;
        std::vector<CameraView> cameras = read_cameras(args, pictures);
        std::string key = text(args.find("session"));
        const std::string request = text(args.find("request"));
        if (!key.empty()) {
            const auto open = sessions_.find(key);
            if (open == sessions_.end()) throw std::invalid_argument("no such session: it was stopped, or not used for 10 minutes");
            open->second.used = now;
            look_at(open->second.session.request(), cameras, pictures);
            return answer(open->second.session.analyze(cameras), key, cameras);
        }
        if (request.empty() || request.size() > kMaxRequest) throw std::invalid_argument("'request' is missing or longer than " + std::to_string(kMaxRequest) + " bytes");

        std::vector<CameraName> names;
        for (const CameraView& c : cameras) names.push_back({c.id, c.name});
        const PreparedRequest prepared = prepare_request(request, names);
        // The small model has not seen arithmetic and reads "8 / 5" as a search.
        const Request understood = is_sum(request) ? Request() : read_choice(choose(prepared), prepared);
        if (understood.kind == Request::kNone)
            return result("The request was not understood. Ask which cameras show people or vehicles, how many, whether somebody stays longer than a time, or whether a person is also on another camera.",
                          "{\"understood\":{\"kind\":\"none\"},\"continues\":false,\"cameras\":[]}");
        look_at(understood, cameras, pictures);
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

    std::unique_ptr<Tokenizer> chat_tokenizer_;
    const ChatTokenizer* chat_tok_ = nullptr;  // chat_tokenizer_
    std::unique_ptr<LanguageModel> chat_;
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
    Server server;
    try {
        Args args(argc, argv);
        if (args.has("version") || args.has("help")) {
            std::cout << (args.has("version") ? kVersion : "usage: nn_mcp [--model CKPT] [--chat CKPT] [--detector ONNX] [--device auto|cpu|cuda]\nAn MCP server: it reads messages from stdin.") << "\n";
            return 0;
        }
        // Without one that can't be used the server still does the rest, and "status" tells.
        try {
            if (args.has("model")) server.model.reset(new RequestModel(args.str("model", "")));
        } catch (const std::exception& e) {
            std::cerr << "nn_mcp: requests are read by keywords: " << e.what() << "\n";
        }
        try {
            if (args.has("chat")) server.use_chat(args.str("chat", ""));
        } catch (const std::exception& e) {
            std::cerr << "nn_mcp: no answers in sentences: " << e.what() << "\n";
        }
        try {
            if (args.has("detector")) server.detector.reset(new Detector(args.str("detector", ""), args.str("device", "auto")));
        } catch (const std::exception& e) {
            std::cerr << "nn_mcp: pictures are not looked at: " << e.what() << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "nn_mcp: " << e.what() << "\n";
        return 1;
    }
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::ios::sync_with_stdio(false);
    std::string line;
    while (read_line(line)) {
        if (line.empty()) continue;
        const std::string out = server.handle(line);
        if (!out.empty()) std::cout << out << "\n" << std::flush;
    }
    return 0;
}
