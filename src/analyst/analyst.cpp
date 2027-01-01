#include "nn/analyst/analyst.h"

#include <algorithm>
#include <cmath>

namespace nn {
namespace {

constexpr size_t kMaxFollowed = 300;  // for each camera

// How far apart two boxes are, in heights of the larger one. 0 = same centre.
double distance(const SeenObject& a, const SeenObject& b) {
    const double size = std::max({a.height, b.height, 1e-6});
    const double dx = (a.x + a.width / 2) - (b.x + b.width / 2), dy = (a.y + a.height / 2) - (b.y + b.height / 2);
    return std::sqrt(dx * dx + dy * dy) / size;
}

double likeness(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size()) return 0;
    double dot = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * b[i];
        aa += double(a[i]) * a[i];
        bb += double(b[i]) * b[i];
    }
    return aa > 0 && bb > 0 ? dot / std::sqrt(aa * bb) : 0;
}

}  // namespace

// Places in followed_[view.id] of those who are in the picture now.
std::vector<size_t> Session::follow(const CameraView& view) {
    std::vector<Followed>& known = followed_[view.id];
    const double keep = request_.kind == Request::kSame ? kMemorySeconds : kGapSeconds;
    known.erase(std::remove_if(known.begin(), known.end(), [&](const Followed& f) { return view.time - f.last > keep; }), known.end());

    std::vector<const SeenObject*> open;
    for (const SeenObject& o : view.objects)
        if (object_matches(request_.object, o.type)) open.push_back(&o);
    std::vector<bool> taken(known.size(), false);
    std::vector<size_t> now;
    const auto continue_with = [&](size_t k, const SeenObject& o) {
        Followed& f = known[k];
        taken[k] = true;
        f.object = o;
        f.track = o.track;
        f.last = view.time;
        now.push_back(k);
    };
    // 1. The client follows better: it sees many more pictures.
    for (const SeenObject*& o : open) {
        if (o->track == 0) continue;
        for (size_t k = 0; k < taken.size(); ++k) {
            if (taken[k] || known[k].track != o->track || view.time - known[k].last > kGapSeconds) continue;
            continue_with(k, *o);
            o = nullptr;
            break;
        }
    }
    // 2. The nearest one that was lost a moment ago.
    struct Pair { double d; size_t k, o; };
    std::vector<Pair> pairs;
    for (size_t k = 0; k < taken.size(); ++k)
        for (size_t o = 0; o < open.size(); ++o)
            if (open[o] != nullptr && !taken[k] && view.time - known[k].last <= kGapSeconds) {
                const double d = distance(known[k].object, *open[o]);
                if (d <= 1) pairs.push_back({d, k, o});
            }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.d < b.d; });
    for (const Pair& p : pairs) {
        if (taken[p.k] || open[p.o] == nullptr) continue;
        continue_with(p.k, *open[p.o]);
        open[p.o] = nullptr;
    }
    // 3. New ones.
    for (const SeenObject* o : open) {
        if (o == nullptr || known.size() >= kMaxFollowed) continue;
        known.push_back({next_id_++, o->track, *o, view.time, view.time, {}, 0, false, ""});
        now.push_back(known.size() - 1);
    }
    for (const size_t k : now) {
        Followed& f = known[k];
        const std::vector<float>& v = f.object.vector;
        if (v.empty() || (!f.sum.empty() && f.sum.size() != v.size())) continue;
        if (f.sum.empty()) f.sum.assign(v.size(), 0.0f);
        for (size_t i = 0; i < v.size(); ++i) f.sum[i] += v[i];
        ++f.vectors;
    }
    return now;
}

void Session::find_same(Answer& answer, const std::map<std::string, std::vector<size_t>>& now) {
    answer.needs_vectors = true;
    for (const auto& c : followed_)
        for (const Followed& f : c.second)
            if (f.vectors > 0) answer.needs_vectors = false;
    for (CameraAnswer& a : answer.cameras) {
        for (const size_t k : now.at(a.camera)) {
            Followed& f = followed_[a.camera][k];
            const std::string* where = nullptr;
            const Followed* best = nullptr;
            double top = kMinLikeness;
            for (const auto& c : followed_) {
                // With a camera in the request: who is there, and who was there.
                if (c.first == a.camera) continue;
                if (!request_.camera.empty() && a.camera != request_.camera && c.first != request_.camera) continue;
                for (const Followed& other : c.second) {
                    const double l = likeness(f.sum, other.sum);
                    if (l < top) continue;
                    top = l;
                    best = &other;
                    where = &c.first;
                }
            }
            if (best == nullptr) continue;
            Match m;
            m.object = f.object;
            m.id = f.id;
            m.seconds = f.last - f.first;
            m.likeness = top;
            m.like_camera = *where;
            m.like_id = best->id;
            const std::string key = *where + "/" + std::to_string(best->id);
            m.is_new = f.told_like != key;
            f.told_like = key;
            a.matches.push_back(m);
        }
    }
}

Answer Session::analyze(const std::vector<CameraView>& cameras) {
    Answer answer;
    answer.request = request_;
    std::map<std::string, std::vector<size_t>> now;
    for (const CameraView& view : cameras) {
        // kSame compares the named camera with the others, so it needs them all.
        if (!request_.camera.empty() && request_.kind != Request::kSame && view.id != request_.camera) continue;
        if (now.count(view.id)) continue;
        const std::vector<size_t>& here = now[view.id] = follow(view);
        CameraAnswer a;
        a.camera = view.id;
        a.count = static_cast<int>(here.size());
        if (request_.kind != Request::kSame) {
            const double limit = request_.kind == Request::kLoiter ? (request_.seconds > 0 ? request_.seconds : kLoiterSeconds) : 0;
            for (const size_t k : here) {
                Followed& f = followed_[view.id][k];
                const double seconds = f.last - f.first;
                if (seconds < limit) continue;
                Match m;
                m.object = f.object;
                m.id = f.id;
                m.seconds = seconds;
                m.is_new = !f.told;
                f.told = true;
                a.matches.push_back(m);
            }
        }
        answer.cameras.push_back(a);
    }
    if (request_.kind == Request::kSame) find_same(answer, now);
    return answer;
}

}  // namespace nn
