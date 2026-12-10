#include "gui/model_file.hpp"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QSettings>

#include "bgremove/error.hpp"
#include "embedded.hpp"
#include "infer/session.hpp"
#include "io/sha256.hpp"

namespace bgremove::gui {
namespace {

const embedded::Model& general_model() { return *named_model("general"); }

// Where the installed app keeps its model, relative to the executable.
QString bundled_model_dir() {
  const QDir exe(QCoreApplication::applicationDirPath());
#if defined(__APPLE__)
  return exe.filePath("../Resources/models");
#elif defined(_WIN32)
  return exe.filePath("models");
#else
  return exe.filePath("../share/bgremove/models");
#endif
}

// What a checked file is remembered by: if any of it changes, it's hashed again.
QString fingerprint(const QFileInfo& file) {
  return QString("%1 %2 %3 %4")
      .arg(file.canonicalFilePath())
      .arg(file.size())
      .arg(file.lastModified().toMSecsSinceEpoch())
      .arg(general_model().sha256);
}

}  // namespace

ModelFile find_model() {
  const QString override_path = qEnvironmentVariable("BGREMOVE_APP_MODEL");
  if (!override_path.isEmpty()) {
    if (!QFileInfo(override_path).isFile()) {
      throw Error(ErrorKind::Model, "BGREMOVE_APP_MODEL points at " + override_path.toStdString() +
                                        ", which isn't a file");
    }
    return {override_path, false};
  }
  const QString name = general_model().file;
  for (const QString& dir : {bundled_model_dir(), QString::fromStdString(model_cache_dir())}) {
    const QFileInfo file(QDir(dir).filePath(name));
    if (file.isFile()) return {file.canonicalFilePath(), true};
  }
  throw Error(ErrorKind::Model, "the model " + name.toStdString() +
                                    " isn't in the app or in the model cache. Run bgremove download-model, "
                                    "or reinstall the app.");
}

void check_model(const QString& path) {
  const QFileInfo file(path);
  QSettings settings;
  const QString key = "verified_model";
  if (settings.value(key).toString() == fingerprint(file)) return;
  std::string digest;
  try {
    digest = sha256_file(path.toStdString());
  } catch (const std::exception& e) {
    throw Error(ErrorKind::Model, e.what());
  }
  if (digest != general_model().sha256) {
    throw Error(ErrorKind::Model, path.toStdString() + " is damaged: its SHA-256 doesn't match tools/MODEL.lock. "
                                                       "Reinstall the app, or run bgremove download-model.");
  }
  settings.setValue(key, fingerprint(file));
}

}  // namespace bgremove::gui
