// Drives the app's window without a screen (QT_QPA_PLATFORM=offscreen): opens
// images the way a drop does, waits for the cutout, saves it, and compares the
// file with what the bgremove command writes. Needs the model, through
// BGREMOVE_APP_MODEL. BGREMOVE_GUI_SNAPSHOT_DIR, if set, gets a picture of the
// window for each image.
#include <QDir>
#include <QSignalSpy>
#include <QTemporaryDir>
#include <QtTest>
#include <sys/wait.h>

#include <cstdlib>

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

// What the bgremove command writes for `input`, as PNG.
QByteArray cli_output(const QString& input, const QString& output) {
  const QString cmd = QString("'%1' '%2' -o '%3' --overwrite --device cpu --model '%4' 2>/dev/null")
                          .arg(BGREMOVE_EXE, input, output, qEnvironmentVariable("BGREMOVE_APP_MODEL"));
  const int status = std::system(cmd.toUtf8().constData());
  return WIFEXITED(status) && WEXITSTATUS(status) == 0 ? read_file(output) : QByteArray();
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
    window_->resize(1000, 760);
    window_->show();
    QSignalSpy ready(window_.get(), &MainWindow::model_ready);
    QVERIFY(ready.wait(kModelTimeoutMs));
    snapshot(*window_, "0_idle");
  }

  void cleanupTestCase() { window_.reset(); }

  // Open, show, save: the saved file is the bytes the command writes.
  void opens_shows_and_saves_like_the_cli_data() {
    QTest::addColumn<QString>("image");
    QTest::newRow("rotated jpeg") << "01_jpeg_exif6.jpg";
    QTest::newRow("16-bit display p3 png") << "02_png16_p3.png";
  }
  void opens_shows_and_saves_like_the_cli() {
    QFETCH(QString, image);
    const QString input = golden("synthetic/" + image);
    QSignalSpy shown(window_.get(), &MainWindow::result_shown);
    window_->open_file(input);
    QVERIFY(shown.wait(kImageTimeoutMs));
    const auto result = window_->result();
    QVERIFY(result);
    QCOMPARE(result->path, input);
    QVERIFY(!result->preview.isNull());
    QCOMPARE(result->cutout.width, result->matte.source.width);
    QCOMPARE(result->cutout.height, result->matte.source.height);
    snapshot(*window_, QFileInfo(image).completeBaseName());

    const QTemporaryDir dir;
    const QString saved = dir.filePath("app.png");
    QSignalSpy done(window_.get(), &MainWindow::save_done);
    window_->save_to(saved);
    QVERIFY(done.wait(kImageTimeoutMs));
    QCOMPARE(done.first().at(1).toBool(), true);
    const QByteArray want = cli_output(input, dir.filePath("cli.png"));
    QVERIFY(!want.isEmpty());
    QVERIFY(read_file(saved) == want);
  }

  // A second image dropped while the first is still running replaces it.
  void a_new_image_cancels_the_last() {
    const QString first = golden("synthetic/03_png_rgba.png"), second = golden("synthetic/04_gray.png");
    QSignalSpy shown(window_.get(), &MainWindow::result_shown);
    QSignalSpy failed(window_.get(), &MainWindow::open_failed);
    window_->open_file(first);
    QTest::qWait(500);
    window_->open_file(second);
    QVERIFY(shown.wait(kImageTimeoutMs));
    QCOMPARE(window_->result()->path, second);
    QTest::qWait(500);  // nothing more arrives from the first
    QCOMPARE(shown.count(), 1);
    QCOMPARE(failed.count(), 0);
  }

 private:
  std::unique_ptr<MainWindow> window_;
};

QTEST_MAIN(GuiTest)
#include "test_gui.moc"
