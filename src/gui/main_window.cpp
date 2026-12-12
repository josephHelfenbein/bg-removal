#include "gui/main_window.hpp"

#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QCloseEvent>
#include <QDir>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QFileDialog>
#include <QFileInfo>
#include <QKeySequence>
#include <QLabel>
#include <QMenuBar>
#include <QMimeData>
#include <QSettings>
#include <QSlider>
#include <QStatusBar>
#include <QToolBar>

#include <cmath>
#include <cstdio>
#include <optional>

#include "bgremove/version.hpp"
#include "gui/image_view.hpp"

namespace bgremove::gui {
namespace {

// The local file a drag carries, or empty. Only the first one counts.
QString dragged_file(const QMimeData* mime) {
  if (!mime || !mime->hasUrls() || mime->urls().isEmpty()) return {};
  const QUrl url = mime->urls().first();
  return url.isLocalFile() ? url.toLocalFile() : QString();
}

// The format a file name asks for, from its extension.
std::optional<OutputFormat> format_of(const QString& path) {
  const QString ext = QFileInfo(path).suffix().toLower();
  if (ext == "png") return OutputFormat::Png;
  if (ext == "webp") return OutputFormat::Webp;
  if (ext == "tif" || ext == "tiff") return OutputFormat::Tiff;
  return std::nullopt;
}

constexpr double kBrushStep = 1.25;  // per Larger or Smaller Brush
constexpr int kBrushSteps = 200;     // the slider's, from the smallest brush to the largest

// The brush slider's position for a size, on a log scale so small brushes
// get as much of it as large ones; and back.
int slider_of(double points) {
  const double t = std::log(points / ImageView::kMinBrush) / std::log(ImageView::kMaxBrush / ImageView::kMinBrush);
  return int(std::lround(t * kBrushSteps));
}
double size_of(int slider) {
  return ImageView::kMinBrush * std::pow(ImageView::kMaxBrush / ImageView::kMinBrush, double(slider) / kBrushSteps);
}

}  // namespace

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent) {
  // The worker's finished() crosses threads, so its argument type has to be
  // known to Qt's queued connections.
  qRegisterMetaType<std::shared_ptr<const Result>>();
  qRegisterMetaType<Preview>();
  qRegisterMetaType<PreviewPatch>();
  setWindowTitle(QApplication::applicationDisplayName());
  setAcceptDrops(true);
  view_ = new ImageView(this);
  setCentralWidget(view_);
  zoom_label_ = new QLabel(this);
  statusBar()->addPermanentWidget(zoom_label_);
  build_menus();
  connect(view_, &ImageView::zoom_changed, this, &MainWindow::on_zoom_changed);
  connect(view_, &ImageView::stroke_changed, this, &MainWindow::on_stroke_changed);
  connect(view_, &ImageView::brush_size_changed, this, &MainWindow::on_brush_size_changed);

  worker_ = new Worker;
  worker_->moveToThread(&thread_);
  connect(&thread_, &QThread::finished, worker_, &QObject::deleteLater);
  connect(worker_, &Worker::status, view_, &ImageView::show_message);
  connect(worker_, &Worker::ready, this, &MainWindow::on_ready);
  connect(worker_, &Worker::load_failed, this, &MainWindow::on_load_failed);
  connect(worker_, &Worker::stage, this, &MainWindow::on_stage);
  connect(worker_, &Worker::finished, this, &MainWindow::on_finished);
  connect(worker_, &Worker::failed, this, &MainWindow::on_failed);
  connect(worker_, &Worker::edited, this, &MainWindow::on_edited);
  connect(worker_, &Worker::saved, this, &MainWindow::on_saved);
  connect(worker_, &Worker::save_failed, this, &MainWindow::on_save_failed);
  thread_.start();
  QMetaObject::invokeMethod(worker_, &Worker::load, Qt::QueuedConnection);

  const QSettings settings;
  if (!restoreGeometry(settings.value("window/geometry").toByteArray())) resize(900, 680);
}

MainWindow::~MainWindow() {
  // Stop a job in progress, then let the worker finish what it's doing. Only
  // loading the model can't be cut short.
  worker_->begin(-1);
  thread_.quit();
  thread_.wait();
}

void MainWindow::build_menus() {
  QMenu* file = menuBar()->addMenu(tr("&File"));
  QAction* open = file->addAction(tr("&Open…"), this, &MainWindow::choose_and_open);
  open->setShortcut(QKeySequence::Open);
  save_action_ = file->addAction(tr("Save &As…"), this, &MainWindow::choose_and_save);
  save_action_->setShortcut(QKeySequence::SaveAs);
  save_action_->setEnabled(false);
  file->addSeparator();
  QAction* close = file->addAction(tr("&Close Window"), this, &QWidget::close);
  close->setShortcut(QKeySequence::Close);
  QMenu* edit = menuBar()->addMenu(tr("&Edit"));
  undo_action_ = edit->addAction(tr("&Undo"), this, &MainWindow::undo);
  undo_action_->setShortcut(QKeySequence::Undo);
  redo_action_ = edit->addAction(tr("&Redo"), this, &MainWindow::redo);
  redo_action_->setShortcut(QKeySequence::Redo);
  edit->addSeparator();
  build_tools(edit);
  update_edit_state();
  QMenu* view = menuBar()->addMenu(tr("&View"));
  const auto add_zoom = [&](const QString& text, const QList<QKeySequence>& keys, void (ImageView::*slot)()) {
    QAction* action = view->addAction(text, view_, slot);
    action->setShortcuts(keys);
    action->setEnabled(false);
    zoom_actions_.append(action);
  };
  // ⌘= as well as ⌘+, which needs Shift on most keyboards.
  add_zoom(tr("Zoom &In"), {QKeySequence::ZoomIn, QKeySequence(Qt::CTRL | Qt::Key_Equal)}, &ImageView::zoom_in);
  add_zoom(tr("Zoom &Out"), {QKeySequence::ZoomOut}, &ImageView::zoom_out);
  add_zoom(tr("&Actual Size"), {QKeySequence(Qt::CTRL | Qt::Key_0)}, &ImageView::actual_size);
  add_zoom(tr("Zoom to &Fit"), {QKeySequence(Qt::CTRL | Qt::Key_9)}, &ImageView::fit);
  QMenu* help = menuBar()->addMenu(tr("&Help"));
  QAction* about = help->addAction(tr("&About %1").arg(QApplication::applicationDisplayName()), this,
                                   &MainWindow::show_about);
  about->setMenuRole(QAction::AboutRole);
}

// The tools, in the Edit menu and a toolbar: Pan, Erase and Restore, and the
// brush's size.
void MainWindow::build_tools(QMenu* edit) {
  QToolBar* bar = addToolBar(tr("Tools"));
  bar->setMovable(false);
  bar->setToolButtonStyle(Qt::ToolButtonTextOnly);
  auto* group = new QActionGroup(this);
  const auto add_tool = [&](const QString& text, Qt::Key key, ImageView::Tool tool, const QString& tip) {
    QAction* action = edit->addAction(text, this, [this, tool] { view_->set_tool(tool); });
    action->setShortcut(QKeySequence(key));
    action->setCheckable(true);
    action->setChecked(view_->tool() == tool);
    action->setToolTip(QString("%1 (%2)").arg(tip, QKeySequence(key).toString(QKeySequence::NativeText)));
    group->addAction(action);
    bar->addAction(action);
    tool_actions_.append(action);
  };
  add_tool(tr("&Pan"), Qt::Key_H, ImageView::Tool::Pan, tr("Drag to move around the image"));
  add_tool(tr("&Erase"), Qt::Key_E, ImageView::Tool::Erase, tr("Paint away what shouldn't be there"));
  add_tool(tr("&Restore"), Qt::Key_R, ImageView::Tool::Restore,
           tr("Paint back what should be there; the original shows faintly"));
  edit->addSeparator();
  QAction* smaller = edit->addAction(tr("&Smaller Brush"), this,
                                     [this] { view_->set_brush_size(view_->brush_size() / kBrushStep); });
  smaller->setShortcut(QKeySequence(Qt::Key_BracketLeft));
  QAction* larger = edit->addAction(tr("&Larger Brush"), this,
                                    [this] { view_->set_brush_size(view_->brush_size() * kBrushStep); });
  larger->setShortcut(QKeySequence(Qt::Key_BracketRight));

  bar->addSeparator();
  bar->addWidget(new QLabel(tr("Brush "), bar));
  brush_slider_ = new QSlider(Qt::Horizontal, bar);
  brush_slider_->setRange(0, kBrushSteps);
  brush_slider_->setFixedWidth(160);
  brush_slider_->setToolTip(tr("Brush size ([ and ])"));
  bar->addWidget(brush_slider_);
  brush_label_ = new QLabel(bar);
  brush_label_->setMinimumWidth(brush_label_->fontMetrics().horizontalAdvance(" 000 pt"));
  bar->addWidget(brush_label_);
  // However the tool changes, its action is the one checked.
  connect(view_, &ImageView::tool_changed, this,
          [this](ImageView::Tool tool) { tool_actions_[int(tool)]->setChecked(true); });
  connect(brush_slider_, &QSlider::valueChanged, this, [this](int value) { view_->set_brush_size(size_of(value)); });
  on_brush_size_changed(view_->brush_size());
}

void MainWindow::on_brush_size_changed(double points) {
  const QSignalBlocker blocker(brush_slider_);  // the slider set it, or will be set to it
  brush_slider_->setValue(slider_of(points));
  brush_label_->setText(tr(" %1 pt").arg(std::lround(points)));
}

std::vector<Stroke> MainWindow::strokes() const {
  std::vector<Stroke> out;
  for (const EditStroke& s : strokes_) out.push_back(s.stroke);
  return out;
}

std::vector<int> MainWindow::stroke_ids() const {
  std::vector<int> ids;
  for (const EditStroke& s : strokes_) ids.push_back(s.id);
  return ids;
}

void MainWindow::reset_edits() {
  strokes_.clear();
  undone_.clear();
  stroke_open_ = false;
  saved_ids_.clear();
  update_edit_state();
}

void MainWindow::on_stroke_changed(const Stroke& stroke, bool done) {
  if (!result_) return;
  if (stroke_open_) {
    strokes_.back().stroke = stroke;
  } else {
    strokes_.push_back({++next_stroke_id_, stroke});
    undone_.clear();
  }
  stroke_open_ = !done;
  send_edits();
}

void MainWindow::undo() {
  if (stroke_open_ || strokes_.empty()) return;
  undone_.push_back(strokes_.back());
  strokes_.pop_back();
  view_->clear_stroke();
  send_edits();
}

void MainWindow::redo() {
  if (stroke_open_ || undone_.empty()) return;
  strokes_.push_back(undone_.back());
  undone_.pop_back();
  send_edits();
}

// Has the worker render the strokes as they are now. Ones it hasn't started
// on yet are skipped for these.
void MainWindow::send_edits() {
  ++edit_version_;
  worker_->begin_edit(edit_version_);
  QMetaObject::invokeMethod(
      worker_,
      [worker = worker_, job = job_, version = edit_version_, strokes = strokes_] {
        worker->edit(job, version, strokes);
      },
      Qt::QueuedConnection);
  update_edit_state();
}

void MainWindow::update_edit_state() {
  undo_action_->setEnabled(!stroke_open_ && !strokes_.empty());
  redo_action_->setEnabled(!stroke_open_ && !undone_.empty());
  setWindowModified(stroke_ids() != saved_ids_);
}

bool MainWindow::confirm_discard() {
  if (!isWindowModified() || !dialogs_) return true;
  QMessageBox box(QMessageBox::Warning, QString(),
                  tr("Discard your edits to %1?").arg(QFileInfo(current_).fileName()),
                  QMessageBox::Discard | QMessageBox::Cancel, this);
  box.setInformativeText(tr("They haven't been saved."));
  box.setDefaultButton(QMessageBox::Cancel);
  return box.exec() == QMessageBox::Discard;
}

void MainWindow::show_idle() {
  view_->show_message(tr("Drop an image here, or choose File › Open.\n\nJPEG, PNG, WebP or TIFF"));
}

void MainWindow::open_file(const QString& path) {
  const QFileInfo info(path);
  if (info.isDir()) {
    const QString why = tr("Open one image at a time; the bgremove command does whole folders.");
    emit open_failed(why);
    report(QMessageBox::Information, tr("Folders aren't supported yet"), why);
    return;
  }
  if (!model_error_.isEmpty()) {
    report(QMessageBox::Warning, tr("The model couldn't be loaded"), model_error_);
    return;
  }
  if (!model_ready_) {
    pending_ = path;
    return;
  }
  if (!confirm_discard()) return;
  ++job_;
  worker_->begin(job_);
  current_ = path;
  result_.reset();
  reset_edits();
  save_action_->setEnabled(false);
  setWindowFilePath(path);
  setWindowTitle(QString("%1[*] — %2").arg(info.fileName(), QApplication::applicationDisplayName()));
  view_->show_message(tr("Opening %1…").arg(info.fileName()));
  statusBar()->clearMessage();
  const int job = job_;
  QMetaObject::invokeMethod(worker_, [worker = worker_, job, path] { worker->process(job, path); },
                            Qt::QueuedConnection);
}

void MainWindow::save_to(const QString& path) {
  const std::optional<OutputFormat> format = format_of(path);
  if (!result_ || !format) {
    emit save_done(path, false);
    if (!format) {
      report(QMessageBox::Warning, tr("%1 couldn't be saved").arg(QFileInfo(path).fileName()),
             tr("Save as .png, .webp or .tif."));
    }
    return;
  }
  statusBar()->showMessage(tr("Saving %1…").arg(QFileInfo(path).fileName()));
  saving_.push_back({result_->job, stroke_ids()});
  QMetaObject::invokeMethod(
      worker_, [worker = worker_, job = result_->job, path, format = *format] { worker->save(job, path, format); },
      Qt::QueuedConnection);
}

void MainWindow::choose_and_open() {
  QSettings settings;
  const QString path = QFileDialog::getOpenFileName(
      this, tr("Open Image"), settings.value("dirs/open", QDir::homePath()).toString(),
      tr("Images (*.jpg *.jpeg *.png *.webp *.tif *.tiff);;All Files (*)"));
  if (path.isEmpty()) return;
  settings.setValue("dirs/open", QFileInfo(path).absolutePath());
  open_file(path);
}

void MainWindow::choose_and_save() {
  if (!result_) return;
  QSettings settings;
  const QFileInfo source(result_->path);
  const QString dir = settings.value("dirs/save", source.absolutePath()).toString();
  const QString png = tr("PNG (*.png)"), webp = tr("WebP, lossless (*.webp)"), tiff = tr("TIFF (*.tif *.tiff)");
  QString filter = png;
  QString path = QFileDialog::getSaveFileName(this, tr("Save Cutout"),
                                              QDir(dir).filePath(source.completeBaseName() + "_nobg.png"),
                                              QStringList{png, webp, tiff}.join(";;"), &filter);
  if (path.isEmpty()) return;
  if (!format_of(path)) path += filter == webp ? ".webp" : filter == tiff ? ".tif" : ".png";
  settings.setValue("dirs/save", QFileInfo(path).absolutePath());
  save_to(path);
}

void MainWindow::show_about() {
  QMessageBox::about(this, tr("About %1").arg(QApplication::applicationDisplayName()),
                     tr("<h3>%1 %2</h3>"
                        "<p>Removes the background from photos, on this computer. Nothing is uploaded.</p>"
                        "<p>Runs BiRefNet (MIT) with ONNX Runtime (MIT); built with Qt (LGPL v3). "
                        "The licenses are in THIRD_PARTY_NOTICES.md.</p>")
                         .arg(QApplication::applicationDisplayName(), QString(version())));
}

void MainWindow::report(QMessageBox::Icon icon, const QString& title, const QString& message) {
  if (!dialogs_) {
    std::fprintf(stderr, "BG Remove: %s: %s\n", qUtf8Printable(title), qUtf8Printable(message));
    return;
  }
  // macOS doesn't show a message box's window title: the title goes in bold
  // as the text, the details under it.
  QMessageBox box(icon, title, title, QMessageBox::Ok, this);
  box.setInformativeText(message);
  box.exec();
}

void MainWindow::on_zoom_changed(double scale, bool fitted) {
  for (QAction* action : zoom_actions_) action->setEnabled(view_->has_image());
  if (!view_->has_image()) {
    zoom_label_->clear();
    return;
  }
  const QString percent = QString::number(std::lround(scale * 100)) + "%";
  zoom_label_->setText(fitted ? tr("Fit (%1)").arg(percent) : percent);
}

void MainWindow::on_ready() {
  model_ready_ = true;
  emit model_ready();
  if (pending_.isEmpty()) {
    show_idle();
    return;
  }
  const QString path = pending_;
  pending_.clear();
  open_file(path);
}

void MainWindow::on_load_failed(const QString& message) {
  model_error_ = message;
  pending_.clear();
  view_->show_message(tr("The model couldn't be loaded."));
  emit model_failed(message);
  report(QMessageBox::Critical, tr("The model couldn't be loaded"), message);
}

void MainWindow::on_stage(int job, const QString& text) {
  if (job == job_) view_->show_message(QFileInfo(current_).fileName() + "\n\n" + text);
}

void MainWindow::on_finished(const std::shared_ptr<const Result>& result, const Preview& cutout,
                             const Preview& original) {
  if (result->job != job_) return;
  result_ = result;
  view_->show_image(cutout, original);
  view_->setFocus();  // for Space
  save_action_->setEnabled(true);
  // The provider is only named when it's a GPU: on the Mac it's always the CPU.
  const QString done =
      result->device == Device::Cpu ? tr("%1 × %2, done in %3 s") : tr("%1 × %2, done in %3 s on the GPU");
  statusBar()->showMessage(
      done.arg(result->matte.source.width).arg(result->matte.source.height).arg(result->seconds, 0, 'f', 1));
  emit result_shown();
}

void MainWindow::on_failed(int job, const QString& message) {
  if (job != job_) return;
  show_idle();
  setWindowTitle(QApplication::applicationDisplayName());
  setWindowFilePath(QString());
  emit open_failed(message);
  report(QMessageBox::Warning, tr("%1 couldn't be opened").arg(QFileInfo(current_).fileName()), message);
}

void MainWindow::on_edited(int job, int version, const PreviewPatch& patch) {
  if (job != job_) return;
  view_->update_rows(patch);
  if (version == edit_version_ && !stroke_open_) {
    view_->clear_stroke();
    emit edits_shown();
  }
}

void MainWindow::on_saved(const QString& path) {
  // A save of the image before this one says nothing about this one's edits.
  if (!saving_.empty()) {
    if (saving_.front().job == job_) saved_ids_ = saving_.front().ids;
    saving_.pop_front();
    update_edit_state();
  }
  statusBar()->showMessage(tr("Saved %1").arg(QDir::toNativeSeparators(path)));
  emit save_done(path, true);
}

void MainWindow::on_save_failed(const QString& path, const QString& message) {
  if (!saving_.empty()) saving_.pop_front();
  statusBar()->clearMessage();
  emit save_done(path, false);
  report(QMessageBox::Warning, tr("%1 couldn't be saved").arg(QFileInfo(path).fileName()), message);
}

void MainWindow::dragEnterEvent(QDragEnterEvent* event) {
  if (!dragged_file(event->mimeData()).isEmpty()) event->acceptProposedAction();
}

void MainWindow::dropEvent(QDropEvent* event) {
  const QString path = dragged_file(event->mimeData());
  if (path.isEmpty()) return;
  event->acceptProposedAction();
  open_file(path);
}

void MainWindow::closeEvent(QCloseEvent* event) {
  if (!confirm_discard()) {
    event->ignore();
    return;
  }
  QSettings().setValue("window/geometry", saveGeometry());
  QMainWindow::closeEvent(event);
}

}  // namespace bgremove::gui
