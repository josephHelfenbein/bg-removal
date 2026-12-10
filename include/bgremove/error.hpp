#pragma once

#include <exception>
#include <stdexcept>
#include <string>

namespace bgremove {

// The values are the CLI exit codes.
enum class ErrorKind {
  BadArgs = 2,
  BadInput = 3,  // unsupported, corrupt or oversized
  Model = 4,     // model missing, hash mismatch, or execution provider failure
  Output = 5,    // output could not be written
};

class Error : public std::runtime_error {
 public:
  Error(ErrorKind kind, const std::string& message) : std::runtime_error(message), kind_(kind) {}
  ErrorKind kind() const noexcept { return kind_; }
  int exit_code() const noexcept { return static_cast<int>(kind_); }

 private:
  ErrorKind kind_;
};

// Thrown when a cancel flag stops work in progress, as the desktop app does
// when a new image arrives. Not an Error: it has no exit code.
class Cancelled : public std::exception {
 public:
  const char* what() const noexcept override { return "cancelled"; }
};

}  // namespace bgremove
