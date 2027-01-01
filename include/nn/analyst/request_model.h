// The language model that reads requests (chapter 10.5): a small GPT trained
// on tools/request_tasks.py. It gets the prepared text and writes the kind and
// the object, "loiter person"; the program adds the camera and the time.
#pragma once

#include <memory>
#include <string>

#include "nn/analyst/request.h"
#include "nn/data/chat.h"
#include "nn/models/language_model.h"

namespace nn {

class RequestModel {
public:
    // A chat checkpoint of gpt_train; throws std::runtime_error.
    explicit RequestModel(const std::string& checkpoint);
    // As choose_by_keywords(): "loiter person @1 $1". Empty if the model wrote
    // nothing that can be read.
    std::string choose(const PreparedRequest& prepared);

private:
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<LanguageModel> model_;
    const ChatTokenizer* chat_ = nullptr;
};

}  // namespace nn
