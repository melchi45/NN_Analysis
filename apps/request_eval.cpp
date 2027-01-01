// How well requests about cameras are read (chapter 10.5): by keywords, and by
// the language model if a checkpoint is given.
//
//   request_eval --set eval/camera_requests.jsonl [--model requests.ckpt] [--show]
//                [--target X]    exit code 1 if the model reads less than X of them

#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "nn/analyst/request_model.h"
#include "nn/args.h"
#include "nn/data/json.h"

using namespace nn;

int main(int argc, char** argv) {
    try {
        Args args(argc, argv);
        if (args.has("help")) {
            std::printf("usage: request_eval --set FILE [--model CKPT] [--show] [--target X]\n");
            return 0;
        }
        const std::string path = args.str("set", "eval/camera_requests.jsonl");
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open " + path);
        // The cameras that the requests of the set name.
        const std::vector<CameraName> cameras = {{"cam-1", "Gate"}, {"cam-2", "Gate 2"}, {"cam-3", "주차장"}, {"cam-4", "Lobby"}};
        std::unique_ptr<RequestModel> model;
        if (args.has("model")) model.reset(new RequestModel(args.str("model", "")));
        int total = 0, by_keywords = 0, by_model = 0;
        double seconds = 0;
        for (std::string line; std::getline(in, line);) {
            if (line.empty()) continue;
            const json::Value row = json::parse(line);
            const std::string text = row.find("request")->text, expected = row.find("choice")->text;
            const PreparedRequest prepared = prepare_request(text, cameras);
            const std::string keywords = choose_by_keywords(prepared);
            ++total;
            by_keywords += keywords == expected;
            std::string choice;
            if (model) {
                const auto start = std::chrono::steady_clock::now();
                choice = model->choose(prepared);
                seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                by_model += choice == expected;
            }
            if (args.has("show") && (keywords != expected || (model && choice != expected)))
                std::printf("%s\n    expected %-22s keywords %-22s model %s\n", text.c_str(), expected.c_str(), keywords.c_str(), choice.c_str());
        }
        std::printf("%d requests: keywords %d right (%.1f %%)\n", total, by_keywords, 100.0 * by_keywords / total);
        if (model) std::printf("model %d right (%.1f %%), %.1f ms each\n", by_model, 100.0 * by_model / total, 1000 * seconds / total);
        return model && by_model < args.d("target", 0) * total ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
