// A calculator the model calls while it writes an answer.
//
// The call is written inline as in the GSM8K solutions (Cobbe et al., 2021):
//
//   7 plus 5 is <<7+5=12>>12.
//
// The model writes "<<7+5=". Generation stops there, the program computes
// 7+5 and appends "12>>", and the model goes on writing. What the user sees
// has the calls removed: "7 plus 5 is 12.".
//
// Expressions: numbers (123, 2.5), + - * / ^ (power, right-associative),
// unary minus, parentheses and sqrt(x). Nothing else is evaluated.
#pragma once

#include <string>

namespace nn {

// Evaluates expr; false if it is not a valid expression or the result is not
// a finite number (division by zero, sqrt of a negative number, overflow).
bool evaluate_expression(const std::string& expr, double& value);

// The result as the calculator writes it: an integer without a decimal point
// when it is one (|v| < 1e15), otherwise at most 6 decimals, trailing zeros
// removed ("2.5", "0.333333").
std::string format_number(double v);

// If text ends with an open call "<<expr=" (no ">>" after the last "<<"),
// sets expr and returns true.
bool open_calculator_call(const std::string& text, std::string& expr);

// The text with every complete call "<<expr=value>>" removed, where expr
// uses only the calculator's characters: what the user is shown.
std::string strip_calculator_calls(const std::string& text);

}  // namespace nn
