#pragma once

#include <QApplication>
#include <QString>

namespace bgremove::gui {

// The application, which also passes on macOS's requests to open a file: an
// image dropped on the Dock icon, or opened with the app from the Finder.
class App : public QApplication {
  Q_OBJECT

 public:
  App(int& argc, char** argv);

 signals:
  void file_open_requested(const QString& path);

 protected:
  bool event(QEvent* event) override;
};

}  // namespace bgremove::gui
