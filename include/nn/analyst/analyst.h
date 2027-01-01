// Answers requests about what cameras see (chapter 10). The caller sends, for
// each camera, the objects that were found; sessions follow them from call to
// call. In memory only.
#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "nn/analyst/request.h"

namespace nn {

struct SeenObject {
    std::string type;
    double confidence = 0;
    double x = 0, y = 0, width = 0, height = 0;  // parts of the picture, 0 to 1
    int track = 0;                               // the client's number for it, 0 = none
    std::vector<float> vector;                   // clothes and shape, for kSame
};

struct CameraView {
    std::string id;
    std::string name;
    double time = 0;  // seconds, any clock that runs on
    std::vector<SeenObject> objects;
};

struct Match {
    SeenObject object;
    int id = 0;              // of the session: the same for the same person on one camera
    double seconds = 0;      // how long it has been there
    bool is_new = false;     // first told now
    double likeness = 0;     // kSame
    std::string like_camera; // kSame: where the other one is or was
    int like_id = 0;
};

struct CameraAnswer {
    std::string camera;
    int count = 0;
    std::vector<Match> matches;
};

struct Answer {
    Request request;
    std::vector<CameraAnswer> cameras;
    // kSame without any vector: nothing could be compared.
    bool needs_vectors = false;
};

class Session {
public:
    explicit Session(Request request) : request_(std::move(request)) {}
    Answer analyze(const std::vector<CameraView>& cameras);
    const Request& request() const { return request_; }

private:
    struct Followed {
        int id;
        int track;
        SeenObject object;
        double first, last;
        std::vector<float> sum;
        int vectors = 0;
        bool told = false;
        std::string told_like;
    };
    std::vector<size_t> follow(const CameraView& view);
    void find_same(Answer& answer, const std::map<std::string, std::vector<size_t>>& now);

    Request request_;
    std::map<std::string, std::vector<Followed>> followed_;
    int next_id_ = 1;
};

// Someone who was not seen for this long has left.
constexpr double kGapSeconds = 10;
// kLoiter without a time in the request.
constexpr double kLoiterSeconds = 60;
// Below this, clothes and shape are not alike. Measured with YoutuReID by
// wisenet-camera-discovery: others are below 0.61 in 95 % of the cases.
constexpr double kMinLikeness = 0.6;
// kSame looks back so far.
constexpr double kMemorySeconds = 3600;

}  // namespace nn
