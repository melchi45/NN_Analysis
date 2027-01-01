#include "nn/analyst/request_model.h"

#include <stdexcept>
#include <vector>

namespace nn {

RequestModel::RequestModel(const std::string& checkpoint) {
    model_ = load_language_model(checkpoint, tokenizer_);
    chat_ = dynamic_cast<const ChatTokenizer*>(tokenizer_.get());
    if (chat_ == nullptr) throw std::runtime_error(checkpoint + " is not a chat checkpoint");
    model_->set_training(false);
}

std::string RequestModel::choose(const PreparedRequest& prepared) {
    SamplingOptions greedy;
    greedy.temperature = 0;
    // The prompt and the answer must fit into the context.
    std::string text;
    const size_t room = model_->context_size() > 32 ? static_cast<size_t>(model_->context_size()) - 32 : 0;
    std::vector<int> ids = chat_->encode(prepared.text, true);
    if (ids.empty()) return "";
    if (ids.size() > room) ids.resize(room);
    text = chat_->decode(ids);
    Rng rng(1);
    const std::string answer = chat_reply(*model_, *chat_, {{"user", text}}, 24, greedy, rng);
    if (answer == "none") return answer;
    const PreparedRequest nothing;
    const Request r = read_choice(answer, nothing);
    if (r.kind == Request::kNone) return "";
    return complete_choice(answer, prepared);
}

}  // namespace nn
