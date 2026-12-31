// A fixed request set for chat models (M6 phase 5): requests with a
// reference answer and automatic checks, scored the same way after every
// training step so results can be compared.
//
// One JSON Lines object per request:
//
//   {"id": "fact-01", "category": "fact",
//    "request": "What is the capital of France?",
//    "reference": "The capital of France is Paris.",
//    "include": [["paris"]], "exclude": ["london"], "max_words": 0}
//
// include  groups of alternatives: the answer must contain one alternative of
//          every group (case-insensitive for ASCII letters; an alternative
//          that starts or ends with an ASCII letter or digit only matches
//          where the neighbouring character is not one, so "4" does not
//          match inside "14")
// exclude  none of these may occur (same matching)
// max_words  > 0: at most this many words (runs of non-space characters)
// case_sensitive  true: include and exclude match ASCII letters exactly
//
// Requests without include or exclude (open-ended ones) are scored by chrF
// against the reference only and left for a person or a stronger model to
// judge; a max_words limit can only make such an answer wrong.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "nn/data/chat.h"

namespace nn {

struct EvalRequest {
    std::string id, category, request, reference;
    std::vector<std::vector<std::string>> include;
    std::vector<std::string> exclude;
    int max_words = 0;
    bool case_sensitive = false;
    bool checked() const { return !include.empty() || !exclude.empty(); }
};

std::vector<EvalRequest> read_request_set(const std::string& path);

enum class Verdict { kCorrect, kPartly, kWrong, kUnchecked };
const char* verdict_name(Verdict v);

// correct: every include group matched, no exclude, length within max_words.
// wrong: an exclude matched, or include groups exist and none matched, or
//        an unchecked request's answer is longer than max_words.
// partly: everything else (some groups matched, or all matched but too long).
// unchecked: no include or exclude, and within max_words.
Verdict check_answer(const EvalRequest& r, const std::string& answer);

// True if `needle` occurs in `text` under the matching rules above.
bool contains_term(const std::string& text, const std::string& needle, bool case_sensitive = false);

// Character n-gram F-score (Popovic, 2015) in 0..100: n = 1..6, beta = 2,
// spaces removed, over Unicode code points. Equal to tools/answer_quality.py.
double chrf(const std::string& hyp, const std::string& ref);

// True if some n-gram of code points occurs twice (a repeated phrase,
// independent of the tokenizer; tools/answer_quality.py uses n = 10).
bool has_repeated_chars(const std::string& s, int n = 10);

struct RequestSetResult {
    struct Item {
        size_t request = 0;  // index into the request set
        std::string answer;
        Verdict verdict = Verdict::kUnchecked;
        double chrf = 0;
        bool finished = false;  // ended with the end token
        bool repeated = false;  // a repeated character 10-gram
        std::string raw;        // the answer with its calculator calls
        int calls = 0;          // calculator results appended to it
    };
    struct Tally {
        int correct = 0, partly = 0, wrong = 0, unchecked = 0, unfinished = 0, repeated = 0, total = 0;
        double chrf_sum = 0;
        int checked() const { return correct + partly + wrong; }
        // (correct + partly / 2) / checked
        double score() const { return checked() ? (correct + 0.5 * partly) / checked() : 0.0; }
        double chrf_mean() const { return total ? chrf_sum / total : 0.0; }
    };
    std::vector<Item> items;
    std::map<std::string, Tally> per_category;
    Tally all;
    int calculator_calls = 0, calculator_failed = 0, calculator_repaired = 0;
};

// Answers every request greedily (only the repetition controls of `controls`
// are used, as in evaluate_exact_match) and scores the answers, with their
// calculator calls removed. calculator: the model's calls are computed.
RequestSetResult evaluate_request_set(LanguageModel& model, const ChatTokenizer& tok,
                                      const std::vector<EvalRequest>& requests, int max_new_tokens,
                                      int batch = 64, const SamplingOptions& controls = SamplingOptions(),
                                      CalculatorMode calculator = {});

// Scores given answers (one per request, in order); `finished` may be empty
// (then every answer counts as finished).
RequestSetResult score_answers(const std::vector<EvalRequest>& requests, const std::vector<std::string>& answers,
                               const std::vector<char>& finished = {});

// 64-bit FNV-1a of a file's bytes as 16 hex digits: names the request set
// version in a report.
std::string file_fingerprint(const std::string& path);

}  // namespace nn
