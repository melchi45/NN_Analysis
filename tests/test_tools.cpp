// Tools a language model may call (chapter 11): registry, calculator, counts.

#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "nn/tools/detect.h"
#include "nn/tools/registry.h"
#include "test_util.h"

using namespace nn;

template <class E, class F>
static bool throws(F f) {
    try {
        f();
    } catch (const E&) {
        return true;
    } catch (...) {
    }
    return false;
}

static Tool says(const std::string& name, const std::string& result) {
    Tool t;
    t.name = name;
    t.run = [result](const std::vector<ToolValue>&) { return result; };
    return t;
}

static void TestRegistry() {
    std::printf("[registry]\n");
    ToolRegistry r;
    r.add(calculator_tool());
    CHECK(r.find("calc") != nullptr && r.find("calc")->signature() == "calc(expression)");
    CHECK(r.find("detect") == nullptr);
    CHECK(r.run("calc", {ToolValue::of(std::string("17*23"))}) == "391");
    CHECK(r.run("calc", {ToolValue::of(std::string("sqrt(2)"))}) == "1.414214");

    // Only what is registered runs, and only with its own inputs.
    using Bad = std::invalid_argument;
    CHECK(throws<Bad>([&] { r.run("rm", {}); }));
    CHECK(throws<Bad>([&] { r.run("calc", {}); }));
    Picture p;
    p.width = p.height = 1;
    p.rgb = {0, 0, 0};
    CHECK(throws<Bad>([&] { r.run("calc", {ToolValue::of(p)}); }));
    CHECK(throws<std::runtime_error>([&] { r.run("calc", {ToolValue::of(std::string("1/0"))}); }));

    CHECK(throws<Bad>([&] { r.add(calculator_tool()); }));
    for (const char* name : {"", "Detect", "1x", "a b", "a(", "a<<"}) CHECK(throws<Bad>([&] { r.add(says(name, "x")); }));
    Tool empty;
    empty.name = "empty";
    CHECK(throws<Bad>([&] { r.add(empty); }));

    // A result must be able to stand in an answer.
    const std::vector<std::string> bad = {"", "a\nb", "a\tb", "a>>b", "<<1", std::string(kMaxToolResult + 1, 'x')};
    for (size_t i = 0; i < bad.size(); ++i) {
        const std::string name = "bad" + std::to_string(i);
        r.add(says(name, bad[i]));
        CHECK(throws<std::runtime_error>([&] { r.run(name, {}); }));
    }
    r.add(says("korean", "사람 3명"));
    CHECK(r.run("korean", {}) == "사람 3명");

    Tool look = says("look", "seen");
    look.inputs = {{"image", ToolValue::kImage}};
    r.add(look);
    CHECK(r.run("look", {ToolValue::of(p)}) == "seen");
    ToolValue none;
    none.type = ToolValue::kImage;
    CHECK(throws<Bad>([&] { r.run("look", {none}); }));
}

static void TestCounts() {
    std::printf("[counts]\n");
    const auto objects = [](const std::vector<std::string>& types) {
        std::vector<SeenObject> v(types.size());
        for (size_t i = 0; i < types.size(); ++i) v[i].type = types[i];
        return v;
    };
    CHECK(describe_objects({}) == "nothing");
    CHECK(describe_objects(objects({"car", "person", "person", "person"})) == "3 persons, 1 car");
    CHECK(describe_objects(objects({"truck", "bus", "bus", "bicycle"})) == "1 bicycle, 2 buses, 1 truck");
    CHECK(throws<std::invalid_argument>([] { detect_tool(nullptr); }));
}

int main() {
    TestRegistry();
    TestCounts();
    return test::finish("test_tools");
}
