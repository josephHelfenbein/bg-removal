// BG Remove, the desktop app: drop an image in, see the cutout, save it.
//
//   BG Remove [IMAGE]                 opens IMAGE, like dropping it in
//   BG Remove --check IMAGE OUTPUT    no window: cuts out IMAGE, saves it as
//                                     OUTPUT and exits, 0 if that worked
//
// --check is how the packaging script tests an app bundle end to end: it
// finds and checks the bundled model, runs it and saves through the same
// window code as a dropped image, without dialogs.

#include <QStringList>

#include <cstdio>

#include "bgremove/version.hpp"
#include "gui/app.hpp"
#include "gui/main_window.hpp"

using bgremove::gui::App;
using bgremove::gui::MainWindow;

namespace {

// Exit codes for --check, like the bgremove command's.
constexpr int kCheckBadArgs = 2;
constexpr int kCheckSaveFailed = 5;
constexpr int kCheckModelFailed = 4;
constexpr int kCheckOpenFailed = 3;

int check(MainWindow& window, const QString& image, const QString& output) {
  window.set_dialogs(false);
  QObject::connect(&window, &MainWindow::model_failed, [] { App::exit(kCheckModelFailed); });
  QObject::connect(&window, &MainWindow::open_failed, [] { App::exit(kCheckOpenFailed); });
  QObject::connect(&window, &MainWindow::result_shown, [&] { window.save_to(output); });
  QObject::connect(&window, &MainWindow::save_done, [](const QString& path, bool ok) {
    if (ok) std::fprintf(stderr, "BG Remove: saved %s\n", qUtf8Printable(path));
    App::exit(ok ? 0 : kCheckSaveFailed);
  });
  // Queued, so it runs inside the event loop: App::exit() does nothing before
  // exec(), and a folder fails straight away.
  QMetaObject::invokeMethod(&window, [&] { window.open_file(image); }, Qt::QueuedConnection);
  return App::exec();
}

}  // namespace

int main(int argc, char** argv) {
  App::setOrganizationName("bgremove");
  App::setOrganizationDomain("josephhelfenbein.com");
  App::setApplicationName("BG Remove");
  App::setApplicationVersion(bgremove::version());
  App app(argc, argv);
  App::setApplicationDisplayName("BG Remove");
  // On Linux, the .desktop file the window belongs to, for its name and icon
  // under Wayland.
  App::setDesktopFileName("com.josephhelfenbein.bgremove");

  MainWindow window;
  const QStringList args = App::arguments();
  if (args.size() > 1 && args[1] == "--check") {
    if (args.size() != 4) {
      std::fputs("usage: BG Remove --check IMAGE OUTPUT\n", stderr);
      return kCheckBadArgs;
    }
    return check(window, args[2], args[3]);
  }

  QObject::connect(&app, &App::file_open_requested, &window, &MainWindow::open_file);
  window.show();
  // An image named on the command line opens like a dropped one.
  if (args.size() > 1 && !args[1].startsWith('-')) window.open_file(args[1]);
  return App::exec();
}
