// Synthetic instruction tasks for chat fine-tuning (M6 phase 1).
//
//   chat_tasks --out tasks --train 20000 --val 500 --test 1000
//
// writes tasks_train.jsonl, tasks_val.jsonl and tasks_test.jsonl. Each line is
// one conversation: the user names a task and gives an input, the assistant
// answers. One model learns all tasks; the instruction word chooses which
// processing it applies:
//
//   reverse: hello        -> olleh
//   sort: dbca            -> abcd
//   upper: abc            -> ABC
//   add: 37 45            -> 82
//   count c: abcbc        -> 2      (how often the letter occurs; letters a-e)
//   second: ab cde fg     -> cde
//
// Every (task, input) pair occurs at most once over all three files, so the
// validation and test requests are never seen in training. The generator uses
// the project's own RNG, so the files are the same on every platform.

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nn/args.h"
#include "nn/data/chat.h"
#include "nn/random.h"

using namespace nn;

namespace {

const char* const kAllTasks = "reverse,sort,upper,add,count,second";

std::vector<std::string> Split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream is(s);
    while (std::getline(is, cur, sep))
        if (!cur.empty()) out.push_back(cur);
    return out;
}

std::string Letters(Rng& rng, int len, char last = 'z') {
    std::string s;
    for (int i = 0; i < len; ++i) s += static_cast<char>('a' + rng.randint(last - 'a' + 1));
    return s;
}

// One request/answer pair of the given task.
void Make(const std::string& task, Rng& rng, int min_len, int max_len, std::string& request, std::string& answer) {
    const int len = min_len + rng.randint(max_len - min_len + 1);
    if (task == "reverse") {
        const std::string s = Letters(rng, len);
        request = "reverse: " + s;
        answer.assign(s.rbegin(), s.rend());
    } else if (task == "sort") {
        const std::string s = Letters(rng, len);
        request = "sort: " + s;
        answer = s;
        std::sort(answer.begin(), answer.end());
    } else if (task == "upper") {
        const std::string s = Letters(rng, len);
        request = "upper: " + s;
        answer = s;
        for (char& c : answer) c = static_cast<char>(c - 'a' + 'A');
    } else if (task == "add") {
        const int a = rng.randint(100), b = rng.randint(100);
        request = "add: " + std::to_string(a) + " " + std::to_string(b);
        answer = std::to_string(a + b);
    } else if (task == "count") {
        const std::string s = Letters(rng, len, 'e');
        const char c = static_cast<char>('a' + rng.randint(5));
        request = std::string("count ") + c + ": " + s;
        answer = std::to_string(std::count(s.begin(), s.end(), c));
    } else if (task == "second") {
        std::string w[3];
        for (auto& x : w) x = Letters(rng, 2 + rng.randint(3));
        request = "second: " + w[0] + " " + w[1] + " " + w[2];
        answer = w[1];
    } else {
        throw std::invalid_argument("unknown task: " + task);
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv);
    if (args.has("help")) {
        std::cout << "usage: chat_tasks [options]\n"
                     "  --out PREFIX    writes PREFIX_train.jsonl, PREFIX_val.jsonl, PREFIX_test.jsonl [tasks]\n"
                     "  --tasks LIST    comma-separated subset of " << kAllTasks << " [all]\n"
                     "  --train N       training conversations   [20000]\n"
                     "  --val N         validation conversations [500]\n"
                     "  --test N        test conversations       [1000]\n"
                     "  --min-len N     shortest letter string   [3]\n"
                     "  --max-len N     longest letter string    [8]\n"
                     "  --seed N        random seed              [1]\n";
        return 0;
    }
    const std::vector<std::string> tasks = Split(args.str("tasks", kAllTasks), ',');
    const int min_len = args.i("min-len", 3), max_len = args.i("max-len", 8);
    if (tasks.empty() || min_len < 1 || max_len < min_len) {
        std::cerr << "need at least one task and 1 <= min-len <= max-len\n";
        return 2;
    }
    const std::string prefix = args.str("out", "tasks");
    Rng rng(static_cast<uint64_t>(args.i("seed", 1)));
    std::set<std::string> seen;  // task + request over all files
    const char* names[3] = {"train", "val", "test"};
    const int counts[3] = {args.i("train", 20000), args.i("val", 500), args.i("test", 1000)};
    try {
        for (int f = 0; f < 3; ++f) {
            const std::string path = prefix + "_" + names[f] + ".jsonl";
            std::ofstream out(path, std::ios::binary);
            if (!out) throw std::runtime_error("cannot write " + path);
            int written = 0;
            for (int n = 0; n < counts[f]; ++n) {
                const std::string& task = tasks[static_cast<size_t>(n) % tasks.size()];  // balanced
                std::string request, answer;
                int tries = 0;
                do {  // draw until the request is new
                    Make(task, rng, min_len, max_len, request, answer);
                    if (++tries > 1000) throw std::runtime_error("task " + task + ": no new requests left");
                } while (!seen.insert(task + "\n" + request).second);
                Conversation c;
                c.task = task;
                c.messages = {{"user", request}, {"assistant", answer}};
                out << chat_to_json(c) << "\n";
                ++written;
            }
            std::printf("wrote %d conversations to %s\n", written, path.c_str());
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 2;
    }
    return 0;
}
