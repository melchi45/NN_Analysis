// Video analysis on request (chapter 10): requests, sessions.

#include <cmath>
#include <string>
#include <vector>

#include "nn/analyst/analyst.h"
#include "test_util.h"

using namespace nn;

static const std::vector<CameraName> kCameras = {{"10.0.0.1/1", "Gate"}, {"10.0.0.2/1", "Gate 2"}, {"10.0.0.3/1", "주차장"}};

static std::string choice(const std::string& text) { return choose_by_keywords(prepare_request(text, kCameras)); }

static Request understood(const std::string& text) {
    const PreparedRequest p = prepare_request(text, kCameras);
    return read_choice(choose_by_keywords(p), p);
}

static void TestRequests() {
    std::printf("[requests]\n");
    // The owner's own examples.
    CHECK(choice("영상에 사람이 있는 영상을 분석해줘") == "find person");
    CHECK(choice("사람이 5분 이상의 배회하는지 확인해줘") == "loiter person $1");
    CHECK(choice("카메라 A 의 사람이 다른 카메라에서 Identification 되는 지 확인 해줘") == "same person @1");

    CHECK(choice("Which cameras show a truck?") == "find truck");
    CHECK(choice("주차장에 차량이 몇 대 있어?") == "count vehicle @1");
    CHECK(choice("how many people are at gate 2") == "count person @1");
    CHECK(choice("오늘 날씨 어때?") == "none");
    CHECK(choice("") == "none");

    Request r = understood("Tell me if someone stays at Gate for 1 hour 30 min");
    CHECK(r.kind == Request::kLoiter && r.camera == "10.0.0.1/1" && r.seconds == 5400);
    r = understood("gate 2에서 90초 넘게 서성이는 사람");
    CHECK(r.kind == Request::kLoiter && r.camera == "10.0.0.2/1" && r.seconds == 90);
    CHECK(understood("camera 3 how many cars").camera == "10.0.0.3/1");
    CHECK(understood("카메라 9에 사람 있어?").camera.empty());
    CHECK(understood("10.0.0.2/1 에 사람이 있어?").camera == "10.0.0.2/1");
    CHECK(prepare_request("0.5 hours, 5x, v2.5", {}).seconds == std::vector<double>{1800});

    // What a language model may write wrongly is never acted on.
    const PreparedRequest p = prepare_request("gate 5분", kCameras);
    CHECK(read_choice("loiter person @1 $1", p).seconds == 300);
    CHECK(read_choice("loiter person @7 $3", p).camera.empty());
    CHECK(read_choice("loiter person @x $", p).seconds == 0);
    for (const char* wrong : {"", "none", "delete person", "find", "find ghost", "find person now"})
        CHECK(read_choice(wrong, p).kind == Request::kNone);
    CHECK(object_matches("vehicle", "bus") && !object_matches("vehicle", "person") && !object_matches("car", "bus"));
}

static SeenObject person(double x, int track = 0, std::vector<float> vector = {}) {
    SeenObject o;
    o.type = "person";
    o.confidence = 0.9;
    o.x = x;
    o.y = 0.3;
    o.width = 0.1;
    o.height = 0.3;
    o.track = track;
    o.vector = std::move(vector);
    return o;
}

static CameraView view(const std::string& id, double time, std::vector<SeenObject> objects) { return {id, "", time, std::move(objects)}; }

static void TestSessions() {
    std::printf("[sessions]\n");
    Request find;
    find.kind = Request::kFind;
    find.object = "person";
    SeenObject car = person(0.5);
    car.type = "car";
    Answer a = Session(find).analyze({view("a", 0, {person(0.1), car}), view("b", 0, {car})});
    CHECK(a.cameras.size() == 2 && a.cameras[0].matches.size() == 1 && a.cameras[1].count == 0);

    Request loiter;
    loiter.kind = Request::kLoiter;
    loiter.object = "person";
    loiter.seconds = 300;
    {
        // One stays (with another number of the client after a while), one walks by.
        Session s(loiter);
        int told = 0;
        for (int t = 0; t <= 320; t += 2) {
            std::vector<SeenObject> seen = {person(0.5 + 0.02 * std::sin(t), t < 100 ? 7 : 8)};
            if (t < 20) seen.push_back(person(0.02 * t, 9));
            a = s.analyze({view("a", t, seen)});
            if (t < 300) CHECK(a.cameras[0].matches.empty());
            for (const Match& m : a.cameras[0].matches) told += m.is_new;
        }
        CHECK(a.cameras[0].matches.size() == 1 && a.cameras[0].matches[0].seconds == 320 && told == 1);
        // Gone for longer than the gap: starts again.
        a = s.analyze({view("a", 340, {person(0.5)})});
        CHECK(a.cameras[0].matches.empty() && a.cameras[0].count == 1);
    }
    {
        // Somebody who wanders over the whole picture is followed by the client's number.
        Session s(loiter);
        for (int t = 0; t <= 300; t += 5) a = s.analyze({view("a", t, {person(t % 10 == 0 ? 0.0 : 0.9, 3)})});
        CHECK(a.cameras[0].matches.size() == 1);
    }
    {
        // Two people who stand side by side don't change places.
        Session s(loiter);
        a = s.analyze({view("a", 0, {person(0.1), person(0.4)})});
        a = s.analyze({view("a", 2, {person(0.41), person(0.11)})});
        CHECK(a.cameras[0].count == 2);
        a = s.analyze({view("a", 300, {person(0.1)})});
        CHECK(a.cameras[0].count == 1 && a.cameras[0].matches.empty());
    }

    Request same;
    same.kind = Request::kSame;
    same.object = "person";
    same.camera = "a";
    {
        Session s(same);
        a = s.analyze({view("a", 0, {person(0.1)}), view("b", 0, {person(0.1)})});
        CHECK(a.needs_vectors && a.cameras[0].matches.empty());
        a = s.analyze({view("a", 1, {person(0.1, 1, {1, 0, 0})}), view("b", 1, {person(0.1, 1, {0, 1, 0})}), view("c", 1, {person(0.1, 1, {0, 1, 0})})});
        CHECK(!a.needs_vectors);
        for (const CameraAnswer& c : a.cameras) CHECK(c.matches.empty());  // b and c are alike, but a was asked for
        // Later, when nobody is on a any more, the person comes to c.
        a = s.analyze({view("a", 100, {}), view("c", 100, {person(0.6, 5, {0.9f, 0.1f, 0})})});
        CHECK(a.cameras[1].matches.size() == 1);
        const Match& m = a.cameras[1].matches[0];
        CHECK(m.like_camera == "a" && m.likeness > 0.95 && m.is_new);
        a = s.analyze({view("c", 102, {person(0.6, 5, {0.9f, 0.1f, 0})})});
        CHECK(a.cameras[0].matches.size() == 1 && !a.cameras[0].matches[0].is_new);
        // Vectors of another length are not compared.
        a = s.analyze({view("c", 103, {person(0.2, 6, {1, 0})})});
        CHECK(a.cameras[0].matches.empty());
    }
}

int main() {
    TestRequests();
    TestSessions();
    return test::finish("test_analyst");
}
