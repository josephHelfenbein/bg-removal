#pragma once

#include <QString>

namespace bgremove::gui {

// Where the app's model file is, in this order:
//   1. BGREMOVE_APP_MODEL, if set (for the tests);
//   2. inside the installed app: Contents/Resources/models on macOS,
//      ../share/bgremove/models on Linux;
//   3. the build tree, so the app runs straight after building.
struct ModelFile {
  QString path;
  bool check_hash = true;  // false for BGREMOVE_APP_MODEL
};

// Throws Error(Model) if none of them has the model.
ModelFile find_model();

// Checks the model's SHA-256 against the one baked in at build time, so a
// damaged file gives a clear message instead of a crash in ONNX Runtime.
// Hashing 929 MB takes a few seconds, so a file that passed is remembered
// (by path, size and date) and not hashed again. Throws Error(Model).
void check_model(const QString& path);

}  // namespace bgremove::gui
