// BG Remove, the desktop app: drop an image in, see the cutout, save it.

#include <QStringList>

#include "bgremove/version.hpp"
#include "gui/app.hpp"
#include "gui/main_window.hpp"

using bgremove::gui::App;
using bgremove::gui::MainWindow;

int main(int argc, char** argv) {
  App::setOrganizationName("bgremove");
  App::setOrganizationDomain("josephhelfenbein.com");
  App::setApplicationName("BG Remove");
  App::setApplicationVersion(bgremove::version());
  App app(argc, argv);
  App::setApplicationDisplayName("BG Remove");

  MainWindow window;
  QObject::connect(&app, &App::file_open_requested, &window, &MainWindow::open_file);
  window.show();
  // An image named on the command line opens like a dropped one.
  const QStringList args = App::arguments();
  if (args.size() > 1 && !args[1].startsWith('-')) window.open_file(args[1]);
  return App::exec();
}
