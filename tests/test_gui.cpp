// Drives the app's window without a screen (QT_QPA_PLATFORM=offscreen): opens
// images the way a drop does, waits for the cutout, saves it, and compares the
// file with what the bgremove command writes; paints on it with the brushes
// and compares the saved file with the library's cutout with the same
// strokes; checks what it does with files it can't open or save, a model that
// won't load, and an image opened before the model is ready; runs the app's
// --check mode; and zooms, pans and paints in the image view. Needs the model,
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

#include "bgremove/params.hpp"
#include "bgremove/remover.hpp"
#include "gui/image_view.hpp"
#include "gui/main_window.hpp"

using bgremove::gui::ImageView;
using bgremove::gui::MainWindow;
using bgremove::gui::Preview;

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

// An opaque preview of `width` x `height`, gray unless `stripes`: then
// one-pixel black and white columns in `full`, which `small` (at most
// kPreviewSide wide) averages to gray, so a view that draws from `small` can't
// show them.
Preview test_preview(int width, int height, bool stripes = false) {
  Preview preview;
  preview.full = QImage(width, height, QImage::Format_ARGB32_Premultiplied);
  preview.full.fill(QColor(128, 128, 128));
  if (stripes) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; x += 2) preview.full.setPixel(x, y, qRgb(0, 0, 0));
      for (int x = 1; x < width; x += 2) preview.full.setPixel(x, y, qRgb(255, 255, 255));
    }
  }
  preview.small = preview.full;
  if (width > bgremove::gui::kPreviewSide) {
    preview.small = QImage(bgremove::gui::kPreviewSide, height * bgremove::gui::kPreviewSide / width,
                           QImage::Format_ARGB32_Premultiplied);
    preview.small.fill(QColor(128, 128, 128));
  }
  return preview;
}

bool near(const QPointF& a, const QPointF& b) { return (a - b).manhattanLength() < 1e-6; }

void send_mouse(QWidget* widget, QEvent::Type type, const QPointF& pos, Qt::MouseButton button,
                Qt::MouseButtons buttons) {
  QMouseEvent event(type, pos, widget->mapToGlobal(pos), button, buttons, Qt::NoModifier);
  QApplication::sendEvent(widget, &event);
}

// A left-button drag through `points`, in widget coordinates.
void drag(QWidget* widget, const QList<QPointF>& points) {
  send_mouse(widget, QEvent::MouseButtonPress, points.first(), Qt::LeftButton, Qt::LeftButton);
  for (const QPointF& p : points.mid(1)) send_mouse(widget, QEvent::MouseMove, p, Qt::NoButton, Qt::LeftButton);
  send_mouse(widget, QEvent::MouseButtonRelease, points.last(), Qt::LeftButton, Qt::NoButton);
}

// A drag across the view from (x0, y0) to (x1, y1), as fractions of its size,
// in a few steps.
void drag_across(QWidget* view, double x0, double y0, double x1, double y1) {
  QList<QPointF> points;
  for (int i = 0; i <= 8; ++i) {
    const double t = i / 8.0;
    points.append(QPointF((x0 + (x1 - x0) * t) * view->width(), (y0 + (y1 - y0) * t) * view->height()));
  }
  drag(view, points);
}

// Paints with `tool` from (x0, y0) to (x1, y1), as fractions of the view, and
// waits until the window shows it.
bool paint_and_wait(MainWindow& window, ImageView::Tool tool, double x0, double y0, double x1, double y1) {
  auto* view = window.findChild<ImageView*>();
  QSignalSpy shown(&window, &MainWindow::edits_shown);
  view->set_tool(tool);
  drag_across(view, x0, y0, x1, y1);
  view->set_tool(ImageView::Tool::Pan);
  return shown.wait(kImageTimeoutMs);
}

// What the library writes for the window's cutout with its strokes, in
// `format`: what saving it from the window should write.
QByteArray library_output(const MainWindow& window, const QString& path, bgremove::OutputFormat format) {
  const bgremove::Matte& matte = window.result()->matte;
  bgremove::Edits edits(matte.source.width, matte.source.height);
  for (const bgremove::Stroke& s : window.strokes()) edits.paint(s);
  bgremove::CutoutOptions o;
  o.edits = &edits;
  if (format == bgremove::OutputFormat::Webp) o.bits = 8;
  const bgremove::Params& params = bgremove::default_params();
  bgremove::save_cutout(bgremove::cutout(matte, params, o), path.toStdString(), format, params.png_level);
  return read_file(path);
}

}  // namespace

class GuiTest : public QObject {
  Q_OBJECT

 private slots:
  void initTestCase() {
    QCoreApplication::setApplicationName("BG Remove Tests");  // its own settings
    QVERIFY2(!qEnvironmentVariable("BGREMOVE_APP_MODEL").isEmpty(), "set BGREMOVE_APP_MODEL to the model");
    // The CPU, as cli_output() runs the command, so the files match byte for
    // byte in a CUDA build too. Set before the first window loads the model;
    // the --check runs inherit it.
    qputenv("BGREMOVE_APP_DEVICE", "cpu");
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
    QVERIFY(window_->findChild<ImageView*>()->has_image());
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

  // Erase and Restore strokes, dragged on the view, change the cutout, and the
  // saved file is the library's cutout with the same strokes: for a 16-bit
  // image saved as 16-bit PNG and as 8-bit WebP (cut out again with the edits).
  void saves_the_edits_data() {
    QTest::addColumn<QString>("image");
    QTest::addColumn<QString>("output");
    QTest::newRow("rotated jpeg") << "01_jpeg_exif6.jpg" << "png";
    QTest::newRow("16-bit png") << "02_png16_p3.png" << "png";
    QTest::newRow("16-bit png as webp") << "02_png16_p3.png" << "webp";
  }
  void saves_the_edits() {
    QFETCH(QString, image);
    QFETCH(QString, output);
    const QString input = golden("synthetic/" + image);
    QVERIFY(open_and_wait(*window_, input));
    QVERIFY(!window_->isWindowModified());
    // An erase across the middle, then a restore across the top.
    QVERIFY(paint_and_wait(*window_, ImageView::Tool::Erase, 0.25, 0.5, 0.75, 0.55));
    QVERIFY(paint_and_wait(*window_, ImageView::Tool::Restore, 0.2, 0.2, 0.8, 0.15));
    QCOMPARE(window_->strokes().size(), size_t(2));
    QCOMPARE(window_->strokes()[0].brush, bgremove::Brush::Erase);
    QCOMPARE(window_->strokes()[1].brush, bgremove::Brush::Restore);
    QVERIFY(window_->isWindowModified());
    snapshot(*window_, QFileInfo(image).completeBaseName() + "_edited");

    const QTemporaryDir dir;
    const QString saved = dir.filePath("app." + output);
    QVERIFY(save_and_wait(*window_, saved));
    QVERIFY(!window_->isWindowModified());
    const auto format = output == "webp" ? bgremove::OutputFormat::Webp : bgremove::OutputFormat::Png;
    const QByteArray want = library_output(*window_, dir.filePath("lib." + output), format);
    QVERIFY(read_file(saved) == want);
    QVERIFY(want != cli_output(input, dir.filePath("cli." + output)));  // the strokes did something
  }

  // Undo takes the last stroke off, Redo puts it back; with all of them
  // undone the file is the command's again, and the window no longer counts
  // as edited.
  void undo_and_redo() {
    const QString input = golden("synthetic/04_gray.png");
    QVERIFY(open_and_wait(*window_, input));
    QVERIFY(paint_and_wait(*window_, ImageView::Tool::Erase, 0.3, 0.5, 0.7, 0.5));
    const QTemporaryDir dir;
    QSignalSpy shown(window_.get(), &MainWindow::edits_shown);
    window_->undo();
    QVERIFY(shown.wait(kImageTimeoutMs));
    QVERIFY(window_->strokes().empty());
    QVERIFY(!window_->isWindowModified());
    QVERIFY(save_and_wait(*window_, dir.filePath("undone.png")));
    QVERIFY(read_file(dir.filePath("undone.png")) == cli_output(input, dir.filePath("cli.png")));
    window_->redo();
    QVERIFY(shown.wait(kImageTimeoutMs));
    QCOMPARE(window_->strokes().size(), size_t(1));
    QVERIFY(window_->isWindowModified());
    QVERIFY(save_and_wait(*window_, dir.filePath("redone.png")));
    QVERIFY(read_file(dir.filePath("redone.png")) ==
            library_output(*window_, dir.filePath("lib.png"), bgremove::OutputFormat::Png));
  }

  // Another image starts with no edits (with dialogs off it doesn't ask).
  void a_new_image_drops_the_edits() {
    QVERIFY(open_and_wait(*window_, golden("synthetic/04_gray.png")));
    QVERIFY(paint_and_wait(*window_, ImageView::Tool::Erase, 0.3, 0.5, 0.7, 0.5));
    QVERIFY(window_->isWindowModified());
    QVERIFY(open_and_wait(*window_, golden("synthetic/03_png_rgba.png")));
    QVERIFY(window_->strokes().empty());
    QVERIFY(!window_->isWindowModified());
  }

  // A save still going when another image opens doesn't count for the new
  // one: it starts unmodified.
  void a_save_of_the_last_image_doesnt_mark_the_next() {
    QVERIFY(open_and_wait(*window_, golden("synthetic/04_gray.png")));
    QVERIFY(paint_and_wait(*window_, ImageView::Tool::Erase, 0.3, 0.5, 0.7, 0.5));
    const QTemporaryDir dir;
    QSignalSpy done(window_.get(), &MainWindow::save_done);
    QSignalSpy shown(window_.get(), &MainWindow::result_shown);
    window_->save_to(dir.filePath("edited.png"));
    window_->open_file(golden("synthetic/03_png_rgba.png"));
    QVERIFY(done.wait(kImageTimeoutMs));
    QVERIFY(done.first().at(1).toBool());
    QVERIFY(!window_->isWindowModified());
    QVERIFY(shown.wait(kImageTimeoutMs));
    QVERIFY(!window_->isWindowModified());
  }

  // The tool's action is checked however the tool was chosen.
  void the_tool_shown_is_the_tool_in_use() {
    auto* view = window_->findChild<ImageView*>();
    QAction* restore = nullptr;
    for (QAction* a : window_->findChildren<QAction*>()) {
      if (a->text() == "&Restore") restore = a;
    }
    QVERIFY(restore);
    view->set_tool(ImageView::Tool::Restore);
    QVERIFY(restore->isChecked());
    view->set_tool(ImageView::Tool::Pan);
    QVERIFY(!restore->isChecked());
  }

  // With a brush, dragging paints a stroke, in image pixels, the brush's size
  // at this zoom, instead of panning; holding Space pans; double-click
  // doesn't zoom.
  void brushes_paint_instead_of_panning() {
    ImageView view;
    view.resize(424, 324);
    view.show_image(test_preview(2000, 1000));
    view.actual_size();
    view.zoom_at(2, QPointF(212, 162));
    view.set_tool(ImageView::Tool::Erase);
    view.set_brush_size(30);
    QSignalSpy strokes(&view, &ImageView::stroke_changed);
    const QPointF from(100, 100), to(300, 200), center = view.image_point(QPointF(212, 162));
    const QPointF image_from = view.image_point(from), image_to = view.image_point(to);
    drag(&view, {from, (from + to) / 2, to});
    QCOMPARE(strokes.count(), 4);  // press, two moves, release
    const auto stroke = strokes.last().at(0).value<bgremove::Stroke>();
    QVERIFY(strokes.last().at(1).toBool());
    QCOMPARE(stroke.brush, bgremove::Brush::Erase);
    QCOMPARE(stroke.radius, 30 / 2 / view.scale());
    QCOMPARE(stroke.points.size(), size_t(3));
    QVERIFY(near(QPointF(stroke.points.front().x, stroke.points.front().y), image_from));
    QVERIFY(near(QPointF(stroke.points.back().x, stroke.points.back().y), image_to));
    QVERIFY(near(view.image_point(QPointF(212, 162)), center));  // it didn't pan

    QTest::keyPress(&view, Qt::Key_Space);
    drag(&view, {to, from});
    QTest::keyRelease(&view, Qt::Key_Space);
    QCOMPARE(strokes.count(), 4);
    QVERIFY(!near(view.image_point(QPointF(212, 162)), center));

    const double scale = view.scale();
    send_mouse(&view, QEvent::MouseButtonDblClick, from, Qt::LeftButton, Qt::LeftButton);
    send_mouse(&view, QEvent::MouseButtonRelease, from, Qt::LeftButton, Qt::NoButton);
    QCOMPARE(view.scale(), scale);
    QCOMPARE(strokes.count(), 6);  // a dab
  }

  // A patch puts new rows into both copies of a preview exactly as a new
  // preview would have them.
  void patches_replace_rows() {
    for (const int width : {300, 6000}) {  // without a small copy, and with
      bgremove::Image image;
      image.width = width;
      image.height = 700;
      image.channels = 3;
      image.has_alpha = true;
      image.allocate();
      for (size_t i = 0; i < image.pixels.size(); ++i) image.pixels[i] = uint8_t(i * 7 % 251);
      bgremove::gui::Preview preview = bgremove::gui::preview_of(image);
      for (int y = 300; y < 420; ++y) std::fill_n(image.row<uint8_t>(y), image.row_bytes(), uint8_t(200));
      bgremove::gui::apply_patch(preview, bgremove::gui::preview_patch(image, 300, 420));
      const bgremove::gui::Preview want = bgremove::gui::preview_of(image);
      QVERIFY(preview.full == want.full);
      QCOMPARE(preview.small.size(), want.small.size());
      int worst = 0;
      for (int y = 0; y < want.small.height(); ++y) {
        for (int x = 0; x < want.small.width(); ++x) {
          const QRgb a = preview.small.pixel(x, y), b = want.small.pixel(x, y);
          worst = std::max({worst, std::abs(qRed(a) - qRed(b)), std::abs(qAlpha(a) - qAlpha(b))});
        }
      }
      QVERIFY2(worst == 0, qPrintable(QString("%1 wide: off by %2").arg(width).arg(worst)));
    }
  }

  // An image starts fitted; zooming keeps the point under the pointer where
  // it is; zooming out past the fit goes back to it.
  void the_view_zooms_around_the_pointer() {
    ImageView view;
    view.resize(424, 324);  // 400 x 300 inside the margins
    view.show_image(test_preview(2000, 1000));
    QVERIFY(view.fitted());
    QCOMPARE(view.scale(), 0.2);

    const QPointF pos(150, 120), under = view.image_point(pos);
    view.zoom_at(3, pos);
    QVERIFY(!view.fitted());
    QCOMPARE(view.scale(), 0.6);
    QVERIFY(near(view.image_point(pos), under));

    view.zoom_at(1 / 4.0, pos);
    QVERIFY(view.fitted());
    QCOMPARE(view.scale(), 0.2);

    view.actual_size();
    QCOMPARE(view.scale(), 1.0);
    view.zoom_at(1000, pos);
    QCOMPARE(view.scale(), ImageView::kMaxScale);
  }

  // Panning stops at the image's edges, and an image that fits is centered
  // and doesn't pan.
  void the_view_pans_within_the_image() {
    ImageView view;
    view.resize(424, 324);
    view.show_image(test_preview(2000, 1000));
    const QPointF center = view.image_point(QPointF(212, 162));
    view.pan_by(QPointF(50, 50));
    QVERIFY(near(view.image_point(QPointF(212, 162)), center));

    view.actual_size();
    view.pan_by(QPointF(1e6, 1e6));  // as far right and down as it goes: the top left corner
    QVERIFY(near(view.image_point(QPointF(0, 0)), QPointF(0, 0)));
    view.pan_by(QPointF(-1e6, -1e6));
    QVERIFY(near(view.image_point(QPointF(424, 324)), QPointF(2000, 1000)));
  }

  // Double-click goes from fit to 100% and back; an image that fits at 100%
  // goes to 200%.
  void double_click_toggles_the_zoom() {
    ImageView view;
    view.resize(424, 324);
    view.show_image(test_preview(2000, 1000));
    view.toggle_zoom(QPointF(100, 100));
    QCOMPARE(view.scale(), 1.0);
    view.toggle_zoom(QPointF(100, 100));
    QVERIFY(view.fitted());

    view.show_image(test_preview(100, 100));
    QCOMPARE(view.scale(), 1.0);
    view.toggle_zoom(QPointF(212, 162));
    QCOMPARE(view.scale(), 2.0);
  }

  // Zoomed in on a big image, the view draws its full-size pixels, not the
  // smaller copy it draws when zoomed out.
  void zoomed_in_shows_every_pixel() {
    ImageView view;
    view.resize(424, 324);
    view.show_image(test_preview(8000, 400, true));
    // The darkest and lightest gray across the middle of the view.
    const auto row_range = [&] {
      const QImage shot = view.grab().toImage();
      int lo = 255, hi = 0;
      for (int x = 20; x < 404; ++x) {  // inside the fitted image, clear of the margins
        const int v = qGray(shot.pixel(x, shot.height() / 2));
        lo = std::min(lo, v);
        hi = std::max(hi, v);
      }
      return std::pair(lo, hi);
    };
    const auto [fit_lo, fit_hi] = row_range();
    QVERIFY(fit_hi - fit_lo < 40);  // fitted: gray
    view.zoom_at(8 / view.scale(), QPointF(212, 162));
    const auto [lo, hi] = row_range();
    QVERIFY2(lo < 20 && hi > 235, qPrintable(QString("%1..%2").arg(lo).arg(hi)));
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
