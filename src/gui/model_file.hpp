#pragma once

#include <QString>

namespace bgremove::gui {

// The model file the app runs, found in this order:
//   1. BGREMOVE_APP_MODEL, for development and the tests, used as given;
//   2. the copy bundled with the app: Contents/Resources/models on macOS,
//      ../share/bgremove/models on Linux, models next to the .exe on Windows;
//   3. the user's model cache, where `bgremove download-model` puts it.
struct ModelFile {
  QString path;
  bool check_hash = true;  // false for BGREMOVE_APP_MODEL
};

// Throws Error(Model) if none of them has the model.
ModelFile find_model();

// Checks the model's SHA-256 against tools/MODEL.lock. It's 929 MB, so a
// file that passed is remembered (by path, size and modification time, in
// QSettings) and not hashed again. Throws Error(Model) on a mismatch.
void check_model(const QString& path);

}  // namespace bgremove::gui
