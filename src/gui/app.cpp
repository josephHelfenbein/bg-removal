#include "gui/app.hpp"

#include <QFileOpenEvent>

namespace bgremove::gui {

App::App(int& argc, char** argv) : QApplication(argc, argv) {}

bool App::event(QEvent* event) {
  if (event->type() == QEvent::FileOpen) {
    // A URL that isn't a file has no path; there's nothing to open.
    const QString file = static_cast<QFileOpenEvent*>(event)->file();
    if (!file.isEmpty()) emit file_open_requested(file);
    return true;
  }
  return QApplication::event(event);
}

}  // namespace bgremove::gui
