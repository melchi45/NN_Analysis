#include "nn/data/chat.h"

#include <algorithm>
#include <fstream>
#include <istream>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "nn/data/calculator.h"
#include "nn/tools/calls.h"
#include "nn/data/json.h"
#include "nn/loss.h"
#include "nn/serialize.h"

namespace nn {

// ---------------------------------------------------------------------------
// ChatTokenizer
// ---------------------------------------------------------------------------
const char* ChatTokenizer::special_text(int s) {
    switch (s) {
        case kUser: return "<|user|>";
        case kAssistant: return "<|assistant|>";
        case kEnd: return "<|end|>";
        default: return "<|?|>";
    }
}

ChatTokenizer::ChatTokenizer(std::unique_ptr<Tokenizer> inner) : inner_(std::move(inner)) {
    if (!inner_) throw std::invalid_argument("ChatTokenizer: no inner tokenizer");
    if (inner_->kind() == "chat") throw std::invalid_argument("ChatTokenizer: already a chat tokenizer");
    base_ = inner_->vocab_size();
    for (int k = 0; k < kNumSpecial; ++k) ids_[k] = base_ + k;
}

ChatTokenizer::ChatTokenizer(std::unique_ptr<Tokenizer> inner, int user_id, int assistant_id, int end_id)
    : ChatTokenizer(std::move(inner)) {
    const int ids[kNumSpecial] = {user_id, assistant_id, end_id};
    for (int k = 0; k < kNumSpecial; ++k) {
        if (ids[k] < 0 || ids[k] >= base_) throw std::invalid_argument("ChatTokenizer: special id outside the vocabulary");
        for (int j = 0; j < k; ++j)
            if (ids[j] == ids[k]) throw std::invalid_argument("ChatTokenizer: special ids must differ");
        ids_[k] = ids[k];
    }
    mapped_ = true;
}

std::vector<int> ChatTokenizer::encode(const std::string& text, bool skip_unknown) const {
    return inner_->encode(text, skip_unknown);
}

std::string ChatTokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    std::vector<int> run;
    for (int id : ids) {
        const int k = special_index(id);
        if (k >= 0) {
            out += inner_->decode(run);
            run.clear();
            out += special_text(k);
        } else {
            run.push_back(id);
        }
    }
    return out + inner_->decode(run);
}

std::string ChatTokenizer::token_text(int id) const {
    const int k = special_index(id);
    return k >= 0 ? std::string(special_text(k)) : inner_->token_text(id);
}

// Format: string inner kind, inner tokenizer, u32 number of special tokens
// (3: appended after the inner vocabulary), or kMappedTag | 3 followed by
// the three inner ids they use.
namespace {
constexpr uint32_t kMappedTag = 0x100;
}

void ChatTokenizer::save(std::ostream& out) const {
    io::write_string(out, inner_->kind());
    inner_->save(out);
    if (!mapped_) {
        io::write_u32(out, static_cast<uint32_t>(kNumSpecial));
        return;
    }
    io::write_u32(out, kMappedTag | static_cast<uint32_t>(kNumSpecial));
    for (int k = 0; k < kNumSpecial; ++k) io::write_u32(out, static_cast<uint32_t>(ids_[k]));
}

ChatTokenizer ChatTokenizer::load(std::istream& in) {
    const std::string kind = io::read_string(in);
    if (kind == "chat") throw std::runtime_error("chat tokenizer: nested chat tokenizer");
    std::unique_ptr<Tokenizer> inner = load_tokenizer(kind, in);
    const uint32_t n = io::read_u32(in);
    if (n == static_cast<uint32_t>(kNumSpecial)) return ChatTokenizer(std::move(inner));
    if (n != (kMappedTag | static_cast<uint32_t>(kNumSpecial)))
        throw std::runtime_error("chat tokenizer: unexpected number of special tokens");
    int ids[kNumSpecial];
    for (int k = 0; k < kNumSpecial; ++k) ids[k] = static_cast<int>(io::read_u32(in));
    return ChatTokenizer(std::move(inner), ids[0], ids[1], ids[2]);
}

// ---------------------------------------------------------------------------
// JSON Lines
// ---------------------------------------------------------------------------
namespace {

// One JSON Lines record's "messages" (and "task"); roles alternate from user.
Conversation ParseConversation(const json::Value& v, const std::string& where) {
    const json::Value* msgs = v.find("messages");
    if (!msgs || !msgs->is_array() || msgs->items.empty())
        throw std::runtime_error(where + "\"messages\" must be a non-empty array");
    Conversation c;
    if (const json::Value* task = v.find("task")) {
        if (task->is_string()) c.task = task->text;
    }
    for (size_t k = 0; k < msgs->items.size(); ++k) {
        const json::Value* role = msgs->items[k].find("role");
        const json::Value* content = msgs->items[k].find("content");
        if (!role || !role->is_string() || !content || !content->is_string())
            throw std::runtime_error(where + "each message needs string \"role\" and \"content\"");
        const char* expected = k % 2 == 0 ? "user" : "assistant";
        if (role->text != expected)
            throw std::runtime_error(where + "message " + std::to_string(k) + " must have role \"" + expected +
                                     "\" (roles alternate, starting with user)");
        c.messages.push_back({role->text, content->text});
    }
    return c;
}

// Calls f(value, where) for every non-blank line of a JSON Lines file.
template <typename F>
void ForEachJsonLine(const std::string& path, F f) {
    std::istringstream lines(read_text_file(path));  // CRLF and BOM removed
    std::string line;
    int lineno = 0;
    while (std::getline(lines, line)) {
        ++lineno;
        if (line.find_first_not_of(" \t") == std::string::npos) continue;
        const std::string where = path + ":" + std::to_string(lineno) + ": ";
        json::Value v;
        try {
            v = json::parse(line);
        } catch (const std::exception& e) {
            throw std::runtime_error(where + e.what());
        }
        f(v, where);
    }
}

}  // namespace

std::vector<Conversation> read_chat_jsonl(const std::string& path) {
    std::vector<Conversation> out;
    ForEachJsonLine(path, [&out](const json::Value& v, const std::string& where) {
        out.push_back(ParseConversation(v, where));
    });
    return out;
}

std::vector<PreferencePair> read_preference_jsonl(const std::string& path) {
    std::vector<PreferencePair> out;
    ForEachJsonLine(path, [&out](const json::Value& v, const std::string& where) {
        Conversation c = ParseConversation(v, where);
        if (c.messages.back().role != "user")
            throw std::runtime_error(where + "the last message must be the user's (the answers follow it)");
        const json::Value* chosen = v.find("chosen");
        const json::Value* rejected = v.find("rejected");
        if (!chosen || !chosen->is_string() || !rejected || !rejected->is_string())
            throw std::runtime_error(where + "need string \"chosen\" and \"rejected\"");
        out.push_back({std::move(c.messages), chosen->text, rejected->text, c.task});
    });
    return out;
}

std::string preference_to_json(const PreferencePair& p) {
    std::string s = chat_to_json({p.prompt, p.task});
    s.pop_back();  // the closing brace
    return s + ",\"chosen\":\"" + json::escape(p.chosen) + "\",\"rejected\":\"" + json::escape(p.rejected) + "\"}";
}

std::vector<Conversation> preference_side(const std::vector<PreferencePair>& pairs, bool chosen) {
    std::vector<Conversation> out;
    out.reserve(pairs.size());
    for (const PreferencePair& p : pairs) {
        Conversation c{p.prompt, p.task};
        c.messages.push_back({"assistant", chosen ? p.chosen : p.rejected});
        out.push_back(std::move(c));
    }
    return out;
}

std::string chat_to_json(const Conversation& c) {
    std::string s = "{";
    if (!c.task.empty()) s += "\"task\":\"" + json::escape(c.task) + "\",";
    s += "\"messages\":[";
    for (size_t k = 0; k < c.messages.size(); ++k) {
        if (k) s += ",";
        s += "{\"role\":\"" + json::escape(c.messages[k].role) + "\",\"content\":\"" +
             json::escape(c.messages[k].content) + "\"}";
    }
    return s + "]}";
}

std::string chat_corpus_text(const std::vector<Conversation>& convs) {
    std::string s;
    for (const auto& c : convs)
        for (const auto& m : c.messages) {
            s += m.content;
            s += '\n';
        }
    return s;
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------
namespace {

// Clears train[first..] of the tokens that lie within the result of a call,
// "<<call=result>>", its ">>" included.
void skip_results(const ChatTokenizer& tok, const std::vector<int>& ids, size_t first, std::vector<char>& train) {
    std::vector<size_t> end;  // where each token of the answer ends in its text
    std::vector<int> head;
    std::string text;
    for (size_t i = first; i < ids.size(); ++i) {
        head.push_back(ids[i]);
        text = tok.decode(head);
        end.push_back(text.size());
    }
    for (size_t at = text.find("<<"); at != std::string::npos; at = text.find("<<", at + 2)) {
        const size_t eq = text.find('=', at);
        const size_t close = eq == std::string::npos ? eq : text.find(">>", eq);
        if (close == std::string::npos) break;
        for (size_t k = 0; k < end.size(); ++k)
            if ((k == 0 ? 0 : end[k - 1]) > eq && end[k] <= close + 2) train[first + k] = 0;
        at = close;
    }
}

}  // namespace

void render_chat(const ChatTokenizer& tok, const std::vector<ChatMessage>& messages, std::vector<int>& ids,
                 std::vector<char>& is_answer, bool without_results) {
    ids.clear();
    is_answer.clear();
    for (const ChatMessage& m : messages) {
        const bool answer = m.role == "assistant";
        ids.push_back(tok.special_id(answer ? ChatTokenizer::kAssistant : ChatTokenizer::kUser));
        is_answer.push_back(0);  // the role token is given, not predicted
        const size_t first = ids.size();
        for (int id : tok.encode(m.content, true)) {
            ids.push_back(id);
            is_answer.push_back(answer ? 1 : 0);
        }
        if (answer && without_results && m.content.find("<<") != std::string::npos) skip_results(tok, ids, first, is_answer);
        if (answer) {
            ids.push_back(tok.special_id(ChatTokenizer::kEnd));
            is_answer.push_back(1);  // learning to stop is part of the answer
        }
    }
}

std::vector<int> chat_prompt(const ChatTokenizer& tok, const std::vector<ChatMessage>& history) {
    std::vector<int> ids;
    std::vector<char> mask;
    render_chat(tok, history, ids, mask);
    ids.push_back(tok.special_id(ChatTokenizer::kAssistant));
    return ids;
}

// ---------------------------------------------------------------------------
// ChatDataset
// ---------------------------------------------------------------------------
ChatDataset::ChatDataset(const ChatTokenizer& tok, const std::vector<Conversation>& convs, int T, bool loss_on_all,
                         bool without_results)
    : T_(T), pad_(tok.special_id(ChatTokenizer::kEnd)) {
    if (T < 1) throw std::invalid_argument("ChatDataset: block size must be positive");
    for (const Conversation& c : convs) {
        Row r;
        render_chat(tok, c.messages, r.ids, r.train, without_results);
        if (loss_on_all) std::fill(r.train.begin(), r.train.end(), char(1));
        r.train[0] = 0;  // nothing predicts the first token
        if (r.ids.size() > static_cast<size_t>(T) + 1) {
            r.ids.resize(static_cast<size_t>(T) + 1);
            r.train.resize(static_cast<size_t>(T) + 1);
            ++truncated_;
        }
        for (char t : r.train) trained_ += t ? 1 : 0;
        rows_.push_back(std::move(r));
    }
    if (rows_.empty()) throw std::invalid_argument("ChatDataset: no conversations");
}

void ChatDataset::row(size_t r, int* x, int* y) const {
    const Row& row = rows_[r];
    const size_t n = row.ids.size();
    for (size_t t = 0; t < static_cast<size_t>(T_); ++t) {
        x[t] = t < n ? row.ids[t] : pad_;
        const size_t next = t + 1;
        y[t] = next < n && row.train[next] ? row.ids[next] : SoftmaxCrossEntropy::kIgnore;
    }
}

void ChatDataset::random_batch(int B, Rng& rng, std::vector<int>& x, std::vector<int>& y) const {
    x.resize(static_cast<size_t>(B) * T_);
    y.resize(x.size());
    for (int b = 0; b < B; ++b) {
        const size_t r = static_cast<size_t>(rng.randint(static_cast<int>(rows_.size())));
        row(r, x.data() + static_cast<size_t>(b) * T_, y.data() + static_cast<size_t>(b) * T_);
    }
}

void ChatDataset::rows(const std::vector<size_t>& idx, std::vector<int>& x, std::vector<int>& y) const {
    x.resize(idx.size() * static_cast<size_t>(T_));
    y.resize(x.size());
    for (size_t b = 0; b < idx.size(); ++b)
        row(idx[b] % rows_.size(), x.data() + b * static_cast<size_t>(T_), y.data() + b * static_cast<size_t>(T_));
}

void ChatDataset::fixed_batch(size_t first, int B, std::vector<int>& x, std::vector<int>& y) const {
    x.resize(static_cast<size_t>(B) * T_);
    y.resize(x.size());
    for (int b = 0; b < B; ++b) {
        const size_t r = (first + static_cast<size_t>(b)) % rows_.size();
        row(r, x.data() + static_cast<size_t>(b) * T_, y.data() + static_cast<size_t>(b) * T_);
    }
}

// ---------------------------------------------------------------------------
// Answers and exact match
// ---------------------------------------------------------------------------
namespace {

std::string answer_text(const ChatTokenizer& tok, const std::vector<int>& out, size_t prompt_len) {
    std::vector<int> ans(out.begin() + static_cast<std::ptrdiff_t>(prompt_len), out.end());
    if (!ans.empty() && ans.back() == tok.special_id(ChatTokenizer::kEnd)) ans.pop_back();
    // Any other special token inside an answer is shown as text by decode().
    return tok.decode(ans);
}

// Tokens that continue an answer with exactly `piece`. Encoded on its own,
// the piece may get a word marker in front: a Metaspace tokenizer (KoGPT2,
// sp_bpe.h) puts "▁" before every text, so "12>>" would read " 12>>", which
// training never showed. The piece is therefore encoded after a character
// whose tokens are then dropped, the first character for which what is left
// decodes to the answer followed by the piece; otherwise it is encoded alone.
std::vector<int> continuation(const ChatTokenizer& tok, const std::vector<int>& answer, const std::string& text,
                              const std::string& piece) {
    for (const char* lead : {"=", "<", ">", "(", "#"}) {
        const std::vector<int> all = tok.encode(lead + piece, true);
        for (size_t k = 1; k < all.size(); ++k) {
            if (tok.decode(std::vector<int>(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k))) != lead) continue;
            std::vector<int> rest(all.begin() + static_cast<std::ptrdiff_t>(k), all.end());
            std::vector<int> joined = answer;
            joined.insert(joined.end(), rest.begin(), rest.end());
            if (tok.decode(joined) == text + piece) return rest;
            break;
        }
    }
    return tok.encode(piece, true);
}

// The text of the last user message in a chat prompt.
std::string last_user_message(const ChatTokenizer& tok, const std::vector<int>& prompt) {
    const int user = tok.special_id(ChatTokenizer::kUser);
    size_t u = prompt.size();
    while (u > 0 && prompt[u - 1] != user) --u;
    if (u == 0) return "";
    size_t e = u;
    while (e < prompt.size() && !tok.is_special(prompt[e])) ++e;
    return tok.decode(std::vector<int>(prompt.begin() + static_cast<std::ptrdiff_t>(u),
                                       prompt.begin() + static_cast<std::ptrdiff_t>(e)));
}

// SamplingOptions::restrict_tokens for answers with tools: see chat.h.
std::function<bool(Tensor&, const std::vector<int>&)> call_restriction(const ChatTokenizer& tok, const ToolCalls& tools,
                                                                       bool calculator) {
    for (const std::string& c : tools.calls()) {
        const std::string text = "<<" + c + "=";
        if (tok.decode(tok.encode(text, true)) != text)
            throw std::runtime_error("the checkpoint's tokenizer cannot write the tool call " + text);
    }
    // What each token adds to a text, and the tokens that can begin a call.
    const std::vector<int> lead = tok.encode("<", true);
    const size_t skip = tok.decode(lead).size();
    std::vector<std::string> adds(static_cast<size_t>(tok.vocab_size()));
    std::vector<int> begins;
    std::vector<int> two = lead;
    two.push_back(0);
    for (int id = 0; id < tok.vocab_size(); ++id) {
        if (tok.is_special(id)) continue;
        two.back() = id;
        adds[static_cast<size_t>(id)] = tok.decode(two).substr(skip);
        if (adds[static_cast<size_t>(id)].find('<') != std::string::npos) begins.push_back(id);
    }
    const int user = tok.special_id(ChatTokenizer::kUser), assistant = tok.special_id(ChatTokenizer::kAssistant);
    const int end = tok.special_id(ChatTokenizer::kEnd);
    return [&tok, &tools, calculator, adds, begins, user, assistant, end](Tensor& logits, const std::vector<int>& seq) {
        size_t a = seq.size();
        while (a > 0 && seq[a - 1] != assistant) --a;
        const std::string text = tok.decode(std::vector<int>(seq.begin() + static_cast<std::ptrdiff_t>(a), seq.end()));
        real* z = logits.data();
        z[user] = z[assistant] = real(-1e9);  // the answer is found by its marker: no second one
        const size_t open = ToolCalls::inside(text);
        if (open == std::string::npos) {
            const std::string last = text.empty() ? text : text.substr(text.size() - 1);
            const bool nothing = !calculator && tools.calls().empty();
            for (const int id : begins)
                if (nothing || !tools.may_begin(last + adds[static_cast<size_t>(id)], calculator)) z[id] = real(-1e9);
            return false;
        }
        const std::string from = text.substr(open);
        bool any = false;
        for (int id = 0; id < tok.vocab_size(); ++id) {
            const std::string& add = adds[static_cast<size_t>(id)];
            if (!add.empty() && tools.may_begin(from + add, calculator)) any = true;
            else if (id != end) z[id] = real(-1e9);
        }
        if (any) z[end] = real(-1e9);  // only when nothing fits may the answer end here
        return true;
    };
}

}  // namespace

std::vector<std::vector<int>> generate_chat_answers(LanguageModel& model, const ChatTokenizer& tok,
                                                    std::vector<std::vector<int>> prompts, int max_new_tokens,
                                                    const SamplingOptions& opt, Rng& rng, CalculatorMode calculator,
                                                    std::vector<int>* calls, std::vector<int>* failed,
                                                    std::vector<int>* repaired, ToolCalls* tools) {
    const size_t n = prompts.size();
    if (calls) calls->assign(n, 0);
    if (failed) failed->assign(n, 0);
    if (repaired) repaired->assign(n, 0);
    const int end_id = tok.special_id(ChatTokenizer::kEnd);
    SamplingOptions so = opt;
    so.stop_tokens = {end_id};
    if ((!calculator && !tools) || n == 0) return generate_batch(model, std::move(prompts), max_new_tokens, so, rng);

    if (tools) so.restrict_tokens = call_restriction(tok, *tools, calculator.on);

    // Generation also pauses after every token whose text contains '=': the
    // end of an open call, if the answer so far ends with "<<expr=".
    std::vector<char> pause(static_cast<size_t>(tok.vocab_size()), 0);
    for (int id = 0; id < tok.vocab_size(); ++id)
        if (!tok.is_special(id) && tok.decode({id}).find('=') != std::string::npos) {
            pause[static_cast<size_t>(id)] = 1;
            so.stop_tokens.push_back(id);
        }
    std::vector<size_t> limit(n);
    std::vector<size_t> plen(n);
    std::vector<std::string> request(n);  // the last user message, for calculator.check
    for (size_t i = 0; i < n; ++i) {
        plen[i] = prompts[i].size();
        if (calculator.check) request[i] = last_user_message(tok, prompts[i]);
        limit[i] = plen[i] + static_cast<size_t>(std::max(0, max_new_tokens));
    }
    std::vector<std::vector<int>> seqs = std::move(prompts);
    std::vector<char> done(n, max_new_tokens <= 0 ? 1 : 0);
    for (;;) {
        std::vector<size_t> active;
        size_t budget = 0;
        for (size_t i = 0; i < n; ++i)
            if (!done[i]) {
                active.push_back(i);
                budget = std::max(budget, limit[i] - seqs[i].size());
            }
        if (active.empty()) break;
        // One batch for all paused answers, each re-read from the start (its
        // prompt and answer so far). A sequence that runs past its own limit
        // is cut there: greedy, that is what it would have generated alone.
        std::vector<std::vector<int>> in;
        in.reserve(active.size());
        for (size_t i : active) in.push_back(seqs[i]);
        std::vector<std::vector<int>> outs = generate_batch(model, std::move(in), static_cast<int>(budget), so, rng);
        for (size_t a = 0; a < active.size(); ++a) {
            const size_t i = active[a];
            std::vector<int>& out = outs[a];
            if (out.size() > limit[i]) out.resize(limit[i]);
            seqs[i] = std::move(out);
            const std::vector<int>& s = seqs[i];
            if (s.size() >= limit[i] || s.size() == plen[i] || s.back() == end_id ||
                !pause[static_cast<size_t>(s.back())]) {
                done[i] = 1;
                continue;
            }
            std::string expr;
            bool is_tool = false;  // expr is a call of `tools`, not an expression
            const auto open_call = [&](const std::string& t) {
                is_tool = tools && tools->open(t, expr);
                return is_tool || (calculator.on && open_calculator_call(t, expr));
            };
            std::vector<int> answer(s.begin() + static_cast<std::ptrdiff_t>(plen[i]), s.end());
            std::string text = tok.decode(answer);
            std::string piece;  // what follows the answer: the result and ">>"
            if (!open_call(text)) {
                // A token may hold the '=' of a call and more (KoGPT2 has "=1"):
                // then that token is replaced by its text up to the '='.
                const size_t eq = text.rfind('=');
                std::vector<int> head(answer.begin(), answer.end() - 1);
                const std::string head_text = tok.decode(head);
                if (eq == std::string::npos || eq < head_text.size() ||
                    text.compare(0, head_text.size(), head_text) != 0 ||
                    !open_call(text.substr(0, eq + 1)))
                    continue;  // an '=' of the text: go on
                piece = text.substr(head_text.size(), eq + 1 - head_text.size());
                answer = std::move(head);
                text = head_text;
            }
            if (calculator.check && !is_tool) {
                // The call "<<expr=" is text + piece. If its numbers are
                // repaired, the answer is cut back to the last token that
                // ends at or before "<<", and the rest is written anew.
                const std::string full = text + piece;
                const size_t open = full.rfind("<<");
                std::string fixed = expr;
                if (repair_call_numbers(request[i], full.substr(0, open), fixed)) {
                    size_t k = answer.size();
                    std::string head = text;
                    while (k > 0 && (head.size() > open + 2 || full.compare(0, head.size(), head) != 0))
                        head = tok.decode(std::vector<int>(answer.begin(), answer.begin() + static_cast<std::ptrdiff_t>(--k)));
                    if (k == 0) head.clear();
                    piece = full.substr(head.size(), open + 2 - head.size()) + fixed + "=";
                    answer.resize(k);
                    text = head;
                    expr = fixed;
                    if (repaired) ++(*repaired)[i];
                }
            }
            std::string result;
            bool bad = false;
            if (is_tool) {
                result = tools->run(expr, bad);  // "error" when it failed
            } else {
                double v = 0;
                bad = !evaluate_expression(expr, v);
                result = format_number(v);
            }
            if (bad && failed) ++(*failed)[i];
            if (bad && !is_tool) continue;  // the model writes the result itself
            if (!bad && calls) ++(*calls)[i];
            seqs[i].resize(plen[i] + answer.size());  // drops a token cut back above
            piece += result + ">>";
            for (int t : continuation(tok, answer, text, piece)) {
                if (seqs[i].size() >= limit[i]) break;
                seqs[i].push_back(t);
            }
            if (seqs[i].size() >= limit[i]) done[i] = 1;
        }
    }
    return seqs;
}

std::string chat_reply(LanguageModel& model, const ChatTokenizer& tok, const std::vector<ChatMessage>& history,
                       int max_new_tokens, const SamplingOptions& opt, Rng& rng, CalculatorMode calculator,
                       std::string* raw, ToolCalls* tools) {
    std::vector<int> prompt = chat_prompt(tok, history);
    const size_t n = prompt.size();
    std::vector<std::vector<int>> out =
        generate_chat_answers(model, tok, {std::move(prompt)}, max_new_tokens, opt, rng, calculator, nullptr, nullptr, nullptr, tools);
    const std::string text = answer_text(tok, out[0], n);
    if (raw) *raw = text;
    return strip_calculator_calls(tools ? tools->strip(text) : text);
}

std::string chat_reply_after(LanguageModel& model, const ChatTokenizer& tok, const std::vector<ChatMessage>& history,
                             const std::vector<std::string>& chosen, int max_new_tokens, const SamplingOptions& opt,
                             Rng& rng, CalculatorMode calculator, std::string* raw, ToolCalls& tools) {
    const std::vector<std::string> exist = tools.calls();
    std::string begin;
    for (const std::string& call : chosen) {
        if (std::find(exist.begin(), exist.end(), call) == exist.end()) continue;
        bool failed = false;
        begin += "<<" + call + "=" + tools.run(call, failed) + ">>";
    }
    std::vector<int> prompt = chat_prompt(tok, history);
    const size_t n = prompt.size();
    if (!begin.empty())
        for (const int id : tok.encode(begin, true)) prompt.push_back(id);
    ToolCalls none(ToolRegistry(), {});  // no call of its own, and none that it makes up
    if (std::find(chosen.begin(), chosen.end(), "calc") == chosen.end()) calculator = CalculatorMode();
    const std::vector<std::vector<int>> out =
        generate_chat_answers(model, tok, {std::move(prompt)}, max_new_tokens, opt, rng, calculator, nullptr, nullptr, nullptr, &none);
    const std::string text = answer_text(tok, out[0], n);
    if (raw) *raw = text;
    return strip_calculator_calls(tools.strip(text));
}

bool has_repeated_ngram(const std::vector<int>& ids, size_t from, int n) {
    if (n <= 0 || from >= ids.size() || ids.size() - from < 2 * static_cast<size_t>(n) - 1) return false;
    std::set<std::vector<int>> seen;
    for (size_t i = from; i + static_cast<size_t>(n) <= ids.size(); ++i)
        if (!seen.insert(std::vector<int>(ids.begin() + static_cast<std::ptrdiff_t>(i),
                                          ids.begin() + static_cast<std::ptrdiff_t>(i) + n))
                 .second)
            return true;
    return false;
}

ExactMatch evaluate_exact_match(LanguageModel& model, const ChatTokenizer& tok,
                                const std::vector<Conversation>& convs, int max_new_tokens, int limit, int batch,
                                const SamplingOptions& controls, CalculatorMode calculator) {
    ExactMatch r;
    SamplingOptions so;
    so.top_k = 1;  // greedy: the most likely answer, no randomness
    so.repetition_penalty = controls.repetition_penalty;
    so.no_repeat_ngram = controls.no_repeat_ngram;
    so.penalize_prompt = controls.penalize_prompt;
    Rng rng(1);  // unused by greedy decoding, required by the interface
    size_t n = convs.size();
    if (limit > 0) n = std::min(n, static_cast<size_t>(limit));
    for (size_t start = 0; start < n; start += static_cast<size_t>(batch)) {
        const size_t end = std::min(n, start + static_cast<size_t>(batch));
        std::vector<std::vector<int>> prompts;
        std::vector<size_t> plen;
        std::vector<std::string> refs;
        for (size_t i = start; i < end; ++i) {
            const auto& m = convs[i].messages;
            // History up to the last assistant message (or all, if none).
            size_t last = m.size();
            while (last > 0 && m[last - 1].role != "assistant") --last;
            if (last == 0) continue;  // no reference answer
            std::vector<ChatMessage> history(m.begin(), m.begin() + static_cast<std::ptrdiff_t>(last - 1));
            prompts.push_back(chat_prompt(tok, history));
            plen.push_back(prompts.back().size());
            refs.push_back(m[last - 1].content);
        }
        if (prompts.empty()) continue;
        std::vector<int> calls, failed, repaired;
        std::vector<std::vector<int>> outs = generate_chat_answers(model, tok, prompts, max_new_tokens, so, rng,
                                                                   calculator, &calls, &failed, &repaired);
        size_t k = 0;
        for (size_t i = start; i < end; ++i) {
            const auto& m = convs[i].messages;
            if (std::none_of(m.begin(), m.end(), [](const ChatMessage& x) { return x.role == "assistant"; }))
                continue;
            const int end_id = tok.special_id(ChatTokenizer::kEnd);
            const bool ended = outs[k].size() > plen[k] && outs[k].back() == end_id;
            r.unfinished += ended ? 0 : 1;
            r.repeated += has_repeated_ngram(outs[k], plen[k], 4) ? 1 : 0;
            r.answer_tokens += static_cast<long long>(outs[k].size() - plen[k]);
            std::string raw = answer_text(tok, outs[k], plen[k]);
            std::string answer = strip_calculator_calls(raw);
            const bool ok = answer == strip_calculator_calls(refs[k]);
            r.calls.push_back(calls[k]);
            r.calculator_calls += calls[k];
            r.calculator_failed += failed[k];
            r.calculator_repaired += repaired[k];
            r.raw.push_back(std::move(raw));
            ++k;
            ++r.total;
            r.correct += ok ? 1 : 0;
            r.index.push_back(i);
            r.answers.push_back(std::move(answer));
            r.finished.push_back(ended ? 1 : 0);
            auto& t = r.per_task[convs[i].task.empty() ? "all" : convs[i].task];
            t.first += ok ? 1 : 0;
            ++t.second;
        }
    }
    return r;
}

}  // namespace nn
