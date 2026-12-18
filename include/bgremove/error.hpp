#pragma once

#include <exception>
#include <stdexcept>
#include <string>

namespace bgremove {

// The values double as the command-line tool's exit codes.
enum class ErrorKind {
  BadArgs = 2,
  BadInput = 3,  // unsupported, corrupt or oversized
  Model = 4,     // model missing or damaged, or ONNX Runtime failed
  Output = 5,    // the output couldn't be written
};

class Error : public std::runtime_error {
 public:
  Error(ErrorKind kind, const std::string& message) : std::runtime_error(message), kind_(kind) {}
  ErrorKind kind() const noexcept { return kind_; }
  int exit_code() const noexcept { return static_cast<int>(kind_); }

 private:
  ErrorKind kind_;
};

// Thrown when work is cancelled, e.g. when the app's user opens another image
// before the last one finished. It isn't an Error because it isn't a failure.
class Cancelled : public std::exception {
 public:
  const char* what() const noexcept override { return "cancelled"; }
};

}  // namespace bgremove
