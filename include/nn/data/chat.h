// Chat format for supervised fine-tuning (SFT).
//
// A conversation is a list of messages (user, assistant, user, ...). It is
// rendered into one token sequence with three special tokens:
//
//   <|user|> request <|assistant|> answer <|end|> <|user|> ...
//
// The model is trained to predict only the answer tokens and <|end|> (the
// "loss mask"); the request tokens are context. At chat time the prompt ends
// with <|assistant|>, and generation stops when the model writes <|end|>.
//
// ChatTokenizer adds the special tokens after the vocabulary of an ordinary
// tokenizer (char or bpe). encode() never produces them, so a user who types
// "<|end|>" gets the characters, not the control token.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "nn/data/calculator.h"
#include "nn/data/tokenizer.h"
#include "nn/models/language_model.h"
#include "nn/random.h"

namespace nn {

class ToolCalls;  // nn/tools/calls.h

class ChatTokenizer : public Tokenizer {
public:
    enum Special { kUser = 0, kAssistant = 1, kEnd = 2, kNumSpecial = 3 };
    static const char* special_text(int s);  // "<|user|>", "<|assistant|>", "<|end|>"

    // The three special tokens get new ids after the inner vocabulary.
    explicit ChatTokenizer(std::unique_ptr<Tokenizer> inner);
    // The special tokens are ids the inner vocabulary already has (KoGPT2:
    // <usr>, <sys>, </s>); the vocabulary does not grow.
    ChatTokenizer(std::unique_ptr<Tokenizer> inner, int user_id, int assistant_id, int end_id);

    std::string kind() const override { return "chat"; }
    int vocab_size() const override { return mapped_ ? base_ : base_ + kNumSpecial; }
    // Ordinary text only: special-token text is encoded as plain characters.
    std::vector<int> encode(const std::string& text, bool skip_unknown = false) const override;
    // Special tokens are written as their text form.
    std::string decode(const std::vector<int>& ids) const override;
    std::string token_text(int id) const override;
    void save(std::ostream& out) const override;
    static ChatTokenizer load(std::istream& in);

    int special_id(Special s) const { return ids_[static_cast<int>(s)]; }
    bool is_special(int id) const { return special_index(id) >= 0; }
    int special_index(int id) const {  // kUser, kAssistant, kEnd or -1
        for (int k = 0; k < kNumSpecial; ++k)
            if (ids_[k] == id) return k;
        return -1;
    }
    bool mapped() const { return mapped_; }
    const Tokenizer& inner() const { return *inner_; }

private:
    std::unique_ptr<Tokenizer> inner_;
    int base_;
    int ids_[kNumSpecial];
    bool mapped_ = false;
};

struct ChatMessage {
    std::string role;  // "user" | "assistant"
    std::string content;
};

struct Conversation {
    std::vector<ChatMessage> messages;
    std::string task;  // optional label, used to report results per task
};

// Reads JSON Lines: one object per line with "messages": [{"role", "content"}]
// and an optional "task". Roles must alternate, starting with "user".
std::vector<Conversation> read_chat_jsonl(const std::string& path);
std::string chat_to_json(const Conversation& c);  // one line, no newline

// Preference data for DPO, one JSON Lines object per pair: "messages" up to
// and including the last user message, the better answer "chosen", the worse
// "rejected", and an optional "task".
struct PreferencePair {
    std::vector<ChatMessage> prompt;
    std::string chosen, rejected;
    std::string task;
};
std::vector<PreferencePair> read_preference_jsonl(const std::string& path);
std::string preference_to_json(const PreferencePair& p);  // one line, no newline
// The conversations prompt + chosen (or prompt + rejected), in pair order.
std::vector<Conversation> preference_side(const std::vector<PreferencePair>& pairs, bool chosen);

// All message contents joined by newlines: the text a new tokenizer is built from.
std::string chat_corpus_text(const std::vector<Conversation>& convs);

// Renders a conversation. is_answer[i] is 1 for the tokens the model learns
// to write (assistant content and its <|end|>), 0 otherwise. Characters the
// tokenizer does not know are skipped. without_results: 0 also for the results of
// calls, "12>>" in "<<7+5=12>>12", which the program writes and not the model.
void render_chat(const ChatTokenizer& tok, const std::vector<ChatMessage>& messages, std::vector<int>& ids,
                 std::vector<char>& is_answer, bool without_results = false);

// Prompt for the next answer: the rendered history followed by <|assistant|>.
std::vector<int> chat_prompt(const ChatTokenizer& tok, const std::vector<ChatMessage>& history);

// Fixed-length training rows, one conversation per row starting at position 0
// (as at chat time). Row r: x = ids[0..T), y = ids[1..T+1) where y is
// SoftmaxCrossEntropy::kIgnore at prompt tokens (unless loss_on_all) and at
// padding. Conversations longer than T+1 tokens are cut.
class ChatDataset {
public:
    ChatDataset(const ChatTokenizer& tok, const std::vector<Conversation>& convs, int T, bool loss_on_all = false,
                bool without_results = false);

    // B random conversations.
    void random_batch(int B, Rng& rng, std::vector<int>& x, std::vector<int>& y) const;
    // The conversations idx[0], idx[1], ...: one row each.
    void rows(const std::vector<size_t>& idx, std::vector<int>& x, std::vector<int>& y) const;
    // Conversations first, first+1, ... (wrapping around): fixed evaluation batches.
    void fixed_batch(size_t first, int B, std::vector<int>& x, std::vector<int>& y) const;

    size_t size() const { return rows_.size(); }
    size_t truncated() const { return truncated_; }
    size_t trained_tokens() const { return trained_; }  // targets that are not ignored
    int block() const { return T_; }

private:
    void row(size_t r, int* x, int* y) const;
    struct Row {
        std::vector<int> ids;
        std::vector<char> train;  // train[i]: predict ids[i] from ids[0..i)
    };
    std::vector<Row> rows_;
    int T_;
    int pad_;
    size_t truncated_ = 0, trained_ = 0;
};

// Answers to several chat prompts (generate_batch, stopping at <|end|>).
// With calculator, an answer that writes an open call "<<expr=" (see
// calculator.h) stops there; the program appends the result and ">>" as
// tokens and generation goes on, until <|end|> or max_new_tokens tokens after
// the prompt, the appended ones included. Each output is the prompt and its
// answer tokens, as with generate_batch. calls[i] counts the results appended
// to answer i, failed[i] the open calls that were not valid expressions.
// With calculator.check, each open call's numbers are first checked against
// the last user message of the prompt (repair_call_numbers); a repaired call
// replaces the model's tokens of the call before the result is appended, and
// repaired[i] counts such calls.
// With tools (chapter 11.6), the model can also call those: a call stops at its
// '=' in the same way and gets the tool's result. All prompts share the tools'
// inputs. While a call is being written, only tokens that lead to a call that
// exists (or, with calculator, to an expression) can be chosen. calls and
// failed count both kinds. Throws std::runtime_error when the tokenizer cannot
// write a call. Without tools, nothing differs from before.
std::vector<std::vector<int>> generate_chat_answers(LanguageModel& model, const ChatTokenizer& tok,
                                                    std::vector<std::vector<int>> prompts, int max_new_tokens,
                                                    const SamplingOptions& opt, Rng& rng, CalculatorMode calculator,
                                                    std::vector<int>* calls = nullptr,
                                                    std::vector<int>* failed = nullptr,
                                                    std::vector<int>* repaired = nullptr,
                                                    ToolCalls* tools = nullptr);

// Greedy (or sampled) answer to the last user message. Generation stops at
// <|end|> or after max_new_tokens; the returned text excludes <|end|>.
// Complete calculator calls are removed from it (strip_calculator_calls);
// with calculator, the model's calls are computed (generate_chat_answers),
// and raw, if given, receives the answer with its calls. With tools, the
// request should have been marked (ToolCalls::mark); their calls are removed too.
std::string chat_reply(LanguageModel& model, const ChatTokenizer& tok, const std::vector<ChatMessage>& history,
                       int max_new_tokens, const SamplingOptions& opt, Rng& rng, CalculatorMode calculator = {},
                       std::string* raw = nullptr, ToolCalls* tools = nullptr);

// The same when the program has chosen the calls (choose_tools_by_keywords): the
// answer begins with them and their results, and the model only goes on from
// there. It can't call these tools itself, and can write calculator calls only when
// "calc" is among the chosen. Other calls that `tools` does not have are left out.
std::string chat_reply_after(LanguageModel& model, const ChatTokenizer& tok, const std::vector<ChatMessage>& history,
                             const std::vector<std::string>& chosen, int max_new_tokens, const SamplingOptions& opt,
                             Rng& rng, CalculatorMode calculator, std::string* raw, ToolCalls& tools);

struct ExactMatch {
    int correct = 0, total = 0;
    std::map<std::string, std::pair<int, int>> per_task;  // task -> (correct, total)
    std::vector<size_t> index;         // conversation scored, in order
    std::vector<std::string> answers;  // the generated answer for each
    std::vector<char> finished;        // 1 if that answer ended with the end token
    std::vector<std::string> raw;      // the answer with its calculator calls
    std::vector<int> calls;            // calculator results appended to it
    int calculator_calls = 0, calculator_failed = 0, calculator_repaired = 0;
    // Repetition: answers that hit max_new_tokens without the end token, and
    // answers in which some 4-gram of tokens occurs twice; generated tokens in all.
    int unfinished = 0, repeated = 0;
    long long answer_tokens = 0;
    double rate() const { return total ? static_cast<double>(correct) / total : 0.0; }
};

// True if some n-gram of ids[from..] occurs at least twice.
bool has_repeated_ngram(const std::vector<int>& ids, size_t from, int n);

// For each conversation, the history up to its last assistant message is the
// prompt and that message is the reference. Answers are generated greedily
// in batches of `batch`; an answer counts when it equals the reference
// exactly, both with their complete calculator calls removed. calculator:
// the model's calls are computed (generate_chat_answers).
// limit > 0 evaluates only the first `limit` conversations. Decoding stays
// greedy; only the repetition controls of `controls` (repetition_penalty,
// no_repeat_ngram, penalize_prompt) are used.
ExactMatch evaluate_exact_match(LanguageModel& model, const ChatTokenizer& tok,
                                const std::vector<Conversation>& convs, int max_new_tokens, int limit = 0,
                                int batch = 64, const SamplingOptions& controls = SamplingOptions(),
                                CalculatorMode calculator = {});

}  // namespace nn
