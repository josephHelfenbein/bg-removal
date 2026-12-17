#include "gui/model_file.hpp"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QSettings>

#include "bgremove/error.hpp"
#include "embedded.hpp"
#include "io/sha256.hpp"

namespace bgremove::gui {
namespace {

// Where the installed app keeps its model, relative to the executable.
QString bundled_model_dir() {
  const QDir exe(QCoreApplication::applicationDirPath());
#if defined(__APPLE__)
  return exe.filePath("../Resources/models");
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
      .arg(embedded::kModelSha256);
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
  for (const QString& path : {QDir(bundled_model_dir()).filePath(embedded::kModelFile),
                              QString::fromUtf8(embedded::kBuildModel)}) {
    const QFileInfo file(path);
    if (file.isFile()) return {file.canonicalFilePath(), true};
  }
  throw Error(ErrorKind::Model, std::string("the model ") + embedded::kModelFile +
                                    " isn't in the app. Reinstall the app.");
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
  if (digest != embedded::kModelSha256) {
    throw Error(ErrorKind::Model, path.toStdString() + " is damaged: its SHA-256 isn't the one it was built with. "
                                                       "Reinstall the app.");
  }
  settings.setValue(key, fingerprint(file));
}

}  // namespace bgremove::gui
