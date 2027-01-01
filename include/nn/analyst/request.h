// A request in plain words (Korean or English) as something a program can do.
//
//   "카메라 A에서 사람이 5분 이상 배회하는지 확인해줘"
//     -> text "@1에서 사람이 $1 이상 배회하는지 확인해줘", cameras {"a"}, seconds {300}
//     -> "loiter person @1 $1"                  (keywords or the language model)
//     -> Request{kLoiter, "person", "a", 300}
//
// Names of cameras and times are replaced before the choice and put back after
// it: small language models copy numbers and names wrongly (chapter 6.42).
#pragma once

#include <string>
#include <vector>

namespace nn {

struct Request {
    enum Kind { kNone, kFind, kCount, kLoiter, kSame };
    Kind kind = kNone;
    std::string object;  // "person", "vehicle" (any of four), "car", ...
    std::string camera;  // id of the one that was named, else empty: all
    double seconds = 0;  // kLoiter

    static const char* kind_name(Kind k);
    // Goes on with new pictures until it is stopped.
    bool continues() const { return kind == kLoiter || kind == kSame; }
};

struct CameraName {
    std::string id;
    std::string name;
};

struct PreparedRequest {
    std::string text;
    std::vector<std::string> cameras;  // ids of @1, @2, ...
    std::vector<double> seconds;       // of $1, $2, ...
};

// A camera is named by its name or id, or as "camera A", "카메라 1": the n-th
// of the list, when no name fits.
PreparedRequest prepare_request(const std::string& text, const std::vector<CameraName>& cameras);

// The choice by keywords, in the form "loiter person @1 $1"; "none" if nothing fits.
std::string choose_by_keywords(const PreparedRequest& prepared);

// "loiter person" -> "loiter person @1 $1", with what the request names.
std::string complete_choice(const std::string& kind_and_object, const PreparedRequest& prepared);

// Reads that form. A name or time that does not exist is left out; anything
// else that is unknown gives kNone.
Request read_choice(const std::string& choice, const PreparedRequest& prepared);

// True if an object of class `type` is meant by `object`.
bool object_matches(const std::string& object, const std::string& type);

}  // namespace nn
