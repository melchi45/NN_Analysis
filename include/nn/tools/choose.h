// Which tools a request needs, by fixed rules: what a language model that calls
// them itself is measured against (chapter 11.7).
#pragma once

#include <string>
#include <vector>

namespace nn {

// "calc" for arithmetic; "detect(@1)", ... when pictures are given and the
// rules of nn_mcp (choose_by_keywords) read "find" or "count": on the picture
// the request names, else on all; nothing otherwise.
std::vector<std::string> choose_tools_by_keywords(const std::string& request, int pictures);

// Whether a request is arithmetic and nothing about cameras: it names no kind of
// object and no camera.
bool is_sum(const std::string& request);

// Whether what an answer says about people and vehicles fits the results of
// detect ("3 persons, 1 bus"), in English or Korean: "3 people", "버스가 1대", "no
// cars". With several results, one of them must fit. Numbers of other things are
// not looked at. Small models miscopy; such a sentence should not be shown.
bool agrees_with_results(const std::string& answer, const std::vector<std::string>& results);

// Whether an answer holds the number that the calculator gave, as it is or
// rounded: "14.3" for 14.285714, but not "1485". True when `result` is no number.
bool holds_number(const std::string& answer, const std::string& result);

}  // namespace nn
