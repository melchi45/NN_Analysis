#include "nn/tools/detect.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace nn {

std::string describe_objects(const std::vector<SeenObject>& objects) {
    static const std::pair<const char*, const char*> kNames[] = {{"person", "persons"},           {"bicycle", "bicycles"}, {"car", "cars"},
                                                                 {"motorcycle", "motorcycles"}, {"bus", "buses"},        {"truck", "trucks"}};
    std::string s;
    for (const auto& name : kNames) {
        const auto n = std::count_if(objects.begin(), objects.end(), [&](const SeenObject& o) { return o.type == name.first; });
        if (n > 0) s += (s.empty() ? "" : ", ") + std::to_string(n) + " " + (n == 1 ? name.first : name.second);
    }
    return s.empty() ? "nothing" : s;
}

Tool detect_tool(std::shared_ptr<Detector> detector) {
    if (!detector) throw std::invalid_argument("detect_tool: no detector");
    Tool t;
    t.name = "detect";
    t.description = "counts people and vehicles in a picture";
    t.inputs = {{"image", ToolValue::kImage}};
    t.run = [detector](const std::vector<ToolValue>& in) { return describe_objects(detector->find(*in[0].image)); };
    return t;
}

}  // namespace nn
