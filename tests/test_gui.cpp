// Drives the app's window without a screen (QT_QPA_PLATFORM=offscreen): opens
// images the way a drop does, waits for the cutout, saves it, and compares the
// file with what the bgremove command writes; checks what it does with files
// it can't open or save, a model that won't load, and an image opened before
// the model is ready; and runs the app's --check mode. Needs the model,
// through BGREMOVE_APP_MODEL. Dialogs are off, so problems go to stderr.
// BGREMOVE_GUI_SNAPSHOT_DIR, if set, gets a picture of the window for each
// image. Each test sets up what it needs, so any of them can run alone.
#include <QApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSignalSpy>
#include <QStringList>
#include <QTemporaryDir>
#include <QtTest>
#include <sys/wait.h>

#include <cstdlib>
#include <memory>

#include "gui/main_window.hpp"

using bgremove::gui::MainWindow;

namespace {

constexpr int kModelTimeoutMs = 120'000;
constexpr int kImageTimeoutMs = 300'000;

QString golden(const QString& rel) { return QString(BGREMOVE_GOLDEN_DIR) + "/" + rel; }

QByteArray read_file(const QString& path) {
  QFile f(path);
  return f.open(QIODevice::ReadOnly) ? f.readAll() : QByteArray();
}

QString quoted(const QString& s) { return "'" + s + "'"; }

int run(const QString& cmd) {
  const int status = std::system(cmd.toUtf8().constData());
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

// What the bgremove command writes for `input`, in the format `output` names.
QByteArray cli_output(const QString& input, const QString& output) {
  const QString cmd = QString("%1 %2 -o %3 --overwrite --device cpu --model %4 2>/dev/null")
                          .arg(quoted(BGREMOVE_EXE), quoted(input), quoted(output),
                               quoted(qEnvironmentVariable("BGREMOVE_APP_MODEL")));
  return run(cmd) == 0 ? read_file(output) : QByteArray();
}

// The app's exit code for `BG Remove --check ARGS`, with `env` (NAME=VALUE ...)
// in front of the command.
int app_check(const QStringList& args, const QString& env = {}) {
  QString cmd = env + " " + quoted(BGREMOVE_APP) + " --check";
  for (const QString& arg : args) cmd += " " + quoted(arg);
  return run(cmd + " 2>/dev/null");
}

// A file named like a model that ONNX Runtime can't parse.
QString broken_model(const QTemporaryDir& dir) {
  const QString path = dir.filePath("broken.onnx");
  QFile f(path);
  if (f.open(QIODevice::WriteOnly)) f.write("not a model");
  return path;
}

// Opens `path` the way a drop does and waits for its cutout.
bool open_and_wait(MainWindow& window, const QString& path) {
  QSignalSpy shown(&window, &MainWindow::result_shown);
  window.open_file(path);
  return shown.wait(kImageTimeoutMs) && window.result() && window.result()->path == path;
}

// Saves the cutout being shown to `path` and waits: true if it was saved. A
// refused name is reported before save_to returns, so the spy may have it already.
bool save_and_wait(MainWindow& window, const QString& path) {
  QSignalSpy done(&window, &MainWindow::save_done);
  window.save_to(path);
  if (done.isEmpty() && !done.wait(kImageTimeoutMs)) return false;
  return done.first().at(1).toBool();
}

void snapshot(MainWindow& window, const QString& name) {
  const QString dir = qEnvironmentVariable("BGREMOVE_GUI_SNAPSHOT_DIR");
  if (!dir.isEmpty()) window.grab().save(QDir(dir).filePath(name + ".png"));
}

}  // namespace

class GuiTest : public QObject {
  Q_OBJECT

 private slots:
  void initTestCase() {
    QCoreApplication::setApplicationName("BG Remove Tests");  // its own settings
    QVERIFY2(!qEnvironmentVariable("BGREMOVE_APP_MODEL").isEmpty(), "set BGREMOVE_APP_MODEL to the model");
    window_ = std::make_unique<MainWindow>();
    window_->set_dialogs(false);
    window_->resize(1000, 760);
    window_->show();
    QSignalSpy ready(window_.get(), &MainWindow::model_ready);
    QVERIFY(ready.wait(kModelTimeoutMs));
    snapshot(*window_, "0_idle");
  }

  void cleanupTestCase() { window_.reset(); }

  // Open, show, save: the saved file is the bytes the command writes for the
  // same image and format. WebP is 8-bit only, so a 16-bit image is cut out
  // again at 8 bits, which is what the command does for a .webp output too.
  void saves_like_the_cli_data() {
    QTest::addColumn<QString>("image");
    QTest::addColumn<QString>("output");
    QTest::newRow("rotated jpeg") << "01_jpeg_exif6.jpg" << "png";
    QTest::newRow("16-bit display p3 png") << "02_png16_p3.png" << "png";
    QTest::newRow("16-bit png as 8-bit webp") << "02_png16_p3.png" << "webp";
  }
  void saves_like_the_cli() {
    QFETCH(QString, image);
    QFETCH(QString, output);
    const QString input = golden("synthetic/" + image);
    // Rows for the same image reuse its cutout rather than run the model again.
    if (!window_->result() || window_->result()->path != input) QVERIFY(open_and_wait(*window_, input));
    const auto result = window_->result();
    QVERIFY(!result->preview.isNull());
    QCOMPARE(result->cutout.width, result->matte.source.width);
    QCOMPARE(result->cutout.height, result->matte.source.height);
    snapshot(*window_, QFileInfo(image).completeBaseName());

    const QTemporaryDir dir;
    const QString saved = dir.filePath("app." + output);
    QVERIFY(save_and_wait(*window_, saved));
    const QByteArray want = cli_output(input, dir.filePath("cli." + output));
    QVERIFY(!want.isEmpty());
    QVERIFY(read_file(saved) == want);
  }

  // A name without a format it writes, or a folder that isn't there, is
  // refused and leaves no file behind.
  void refuses_saves_it_cant_do() {
    if (!window_->result()) QVERIFY(open_and_wait(*window_, golden("synthetic/04_gray.png")));
    const QTemporaryDir dir;
    for (const QString& path : {dir.filePath("cutout.jpg"), dir.filePath("no/such/folder/cutout.png")}) {
      QVERIFY2(!save_and_wait(*window_, path), qPrintable(path));
    }
    QCOMPARE(QDir(dir.path()).entryList(QDir::NoDotAndDotDot | QDir::AllEntries).size(), 0);
  }

  // A file that isn't an image it reads fails, and the window goes back to
  // waiting for one, with nothing to save.
  void a_failed_open_goes_back_to_idle_data() {
    QTest::addColumn<QString>("path");
    QTest::newRow("gif") << golden("decode/bad_other.gif");
    QTest::newRow("truncated jpeg") << golden("decode/bad_jpeg_truncated.jpg");
    QTest::newRow("missing") << golden("decode/no_such_file.png");
  }
  void a_failed_open_goes_back_to_idle() {
    QFETCH(QString, path);
    QSignalSpy failed(window_.get(), &MainWindow::open_failed);
    window_->open_file(path);
    QVERIFY(failed.wait(kImageTimeoutMs));
    QVERIFY(!window_->result());
    QCOMPARE(window_->windowTitle(), QApplication::applicationDisplayName());
  }

  // A folder is refused before anything starts, so the cutout being shown
  // stays.
  void folders_are_refused_and_the_cutout_stays() {
    if (!window_->result()) QVERIFY(open_and_wait(*window_, golden("synthetic/04_gray.png")));
    const auto shown = window_->result();
    QSignalSpy failed(window_.get(), &MainWindow::open_failed);
    window_->open_file(golden("decode"));
    QCOMPARE(failed.count(), 1);
    QCOMPARE(window_->result(), shown);
  }

  // A second image dropped while the first is still running replaces it.
  void a_new_image_cancels_the_last() {
    const QString first = golden("synthetic/03_png_rgba.png"), second = golden("synthetic/04_gray.png");
    QSignalSpy shown(window_.get(), &MainWindow::result_shown);
    QSignalSpy failed(window_.get(), &MainWindow::open_failed);
    window_->open_file(first);
    QTest::qWait(500);  // well into the first image's model run
    window_->open_file(second);
    QVERIFY(shown.wait(kImageTimeoutMs));
    QCOMPARE(window_->result()->path, second);
    QTest::qWait(500);  // nothing more arrives from the first
    QCOMPARE(shown.count(), 1);
    QCOMPARE(failed.count(), 0);
  }

  // An image given before the model has loaded, as when it's dropped on the
  // Dock icon to launch the app, opens as soon as the model is ready.
  void opens_an_image_given_before_the_model_is_ready() {
    MainWindow window;
    window.set_dialogs(false);
    QSignalSpy ready(&window, &MainWindow::model_ready);
    QSignalSpy shown(&window, &MainWindow::result_shown);
    window.open_file(golden("synthetic/04_gray.png"));
    QCOMPARE(ready.count(), 0);  // still loading
    QVERIFY(shown.wait(kModelTimeoutMs + kImageTimeoutMs));
    QCOMPARE(ready.count(), 1);
    QCOMPARE(window.result()->path, golden("synthetic/04_gray.png"));
  }

  // A model file that ONNX Runtime can't load is reported, and an image opened
  // afterwards isn't kept waiting for a model that won't come.
  void a_broken_model_is_reported() {
    const QTemporaryDir dir;
    const QByteArray model = qgetenv("BGREMOVE_APP_MODEL");
    qputenv("BGREMOVE_APP_MODEL", broken_model(dir).toUtf8());
    MainWindow window;
    window.set_dialogs(false);
    QSignalSpy failed(&window, &MainWindow::model_failed);
    const bool reported = failed.wait(kModelTimeoutMs);
    qputenv("BGREMOVE_APP_MODEL", model);
    QVERIFY(reported);
    QSignalSpy shown(&window, &MainWindow::result_shown);
    window.open_file(golden("synthetic/04_gray.png"));
    QVERIFY(!shown.wait(500));
  }

  // The app's --check mode, as the packaging script runs it: the command's
  // exit codes, and the file the command writes.
  void check_mode() {
    const QTemporaryDir dir;
    const QString input = golden("synthetic/01_jpeg_exif6.jpg"), out = dir.filePath("check.png");
    QCOMPARE(app_check({input, out}), 0);
    QVERIFY(read_file(out) == cli_output(input, dir.filePath("cli.png")));
    QCOMPARE(app_check({}), 2);
    QCOMPARE(app_check({golden("decode/bad_other.gif"), dir.filePath("x.png")}), 3);
    QCOMPARE(app_check({input, dir.filePath("x.png")}, "BGREMOVE_APP_MODEL=" + quoted(broken_model(dir))), 4);
    QCOMPARE(app_check({input, dir.filePath("x.jpg")}), 5);
  }

 private:
  std::unique_ptr<MainWindow> window_;
};

QTEST_MAIN(GuiTest)
#include "test_gui.moc"
