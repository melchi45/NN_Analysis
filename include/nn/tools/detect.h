// detect(image): people and vehicles in a picture, as text (chapter 11). In the
// library nn_detector, because it needs the Detector of chapter 10.6.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "nn/analyst/detector.h"
#include "nn/tools/registry.h"

namespace nn {

// "3 persons, 1 car": a count for each type that is there, always in the order
// person, bicycle, car, motorcycle, bus, truck; "nothing" when none is.
std::string describe_objects(const std::vector<SeenObject>& objects);

Tool detect_tool(std::shared_ptr<Detector> detector);

}  // namespace nn
