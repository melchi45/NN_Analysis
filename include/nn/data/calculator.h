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

// Whether text has only the calculator's characters (empty: true).
bool is_expression_text(const std::string& text);

// The text with every complete call "<<expr=value>>" removed, where expr
// uses only the calculator's characters: what the user is shown.
std::string strip_calculator_calls(const std::string& text);

// Checks the numbers of an open call against the request (chapter 6.43).
// A number of expr is supported if the request has it (each occurrence of a
// request number supports one number of expr) or if it is the result of a
// complete call in answer (the text before the open call). If some numbers
// are unsupported and exactly as many request numbers are left unused, each
// unsupported number is replaced by one of them, the assignment with the
// smallest total edit distance among those where every pair looks like a
// miscopy: both integers or both decimals, lengths differing by at most one
// digit, and at most half the digits (rounded up) changed. Up to 4 numbers.
// Returns true and rewrites expr if it replaced something. A number the
// request does not write in digits ("three boxes", half of 64 as "64/2")
// leaves no unused request number, so such calls are not touched.
bool repair_call_numbers(const std::string& request, const std::string& answer, std::string& expr);

// The calculator setting of the chat functions (chat.h): off, on, or on with
// every call checked against the request first (repair_call_numbers). A bool
// converts to it, so `true` means on without the check.
struct CalculatorMode {
    bool on = false;
    bool check = false;
    CalculatorMode(bool on_ = false, bool check_ = false) : on(on_), check(on_ && check_) {}  // NOLINT: implicit
    explicit operator bool() const { return on; }
};

}  // namespace nn
