#include "gui/main_window.hpp"

#include <QAction>
#include <QApplication>
#include <QCloseEvent>
#include <QDir>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QFileDialog>
#include <QFileInfo>
#include <QKeySequence>
#include <QMenuBar>
#include <QMimeData>
#include <QSettings>
#include <QStatusBar>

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

}  // namespace

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent) {
  // The worker's finished() crosses threads, so its argument type has to be
  // known to Qt's queued connections.
  qRegisterMetaType<std::shared_ptr<const Result>>();
  setWindowTitle(QApplication::applicationDisplayName());
  setAcceptDrops(true);
  view_ = new ImageView(this);
  setCentralWidget(view_);
  build_menus();

  worker_ = new Worker;
  worker_->moveToThread(&thread_);
  connect(&thread_, &QThread::finished, worker_, &QObject::deleteLater);
  connect(worker_, &Worker::status, view_, &ImageView::show_message);
  connect(worker_, &Worker::ready, this, &MainWindow::on_ready);
  connect(worker_, &Worker::load_failed, this, &MainWindow::on_load_failed);
  connect(worker_, &Worker::stage, this, &MainWindow::on_stage);
  connect(worker_, &Worker::finished, this, &MainWindow::on_finished);
  connect(worker_, &Worker::failed, this, &MainWindow::on_failed);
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
  QMenu* help = menuBar()->addMenu(tr("&Help"));
  QAction* about = help->addAction(tr("&About %1").arg(QApplication::applicationDisplayName()), this,
                                   &MainWindow::show_about);
  about->setMenuRole(QAction::AboutRole);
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
  ++job_;
  worker_->begin(job_);
  current_ = path;
  result_.reset();
  save_action_->setEnabled(false);
  setWindowFilePath(path);
  setWindowTitle(QString("%1 — %2").arg(info.fileName(), QApplication::applicationDisplayName()));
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
  QMetaObject::invokeMethod(
      worker_, [worker = worker_, result = result_, path, format = *format] { worker->save(result, path, format); },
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

void MainWindow::on_finished(const std::shared_ptr<const Result>& result) {
  if (result->job != job_) return;
  result_ = result;
  view_->show_image(result->preview);
  save_action_->setEnabled(true);
  statusBar()->showMessage(tr("%1 × %2, done in %3 s")
                               .arg(result->cutout.width)
                               .arg(result->cutout.height)
                               .arg(result->seconds, 0, 'f', 1));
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

void MainWindow::on_saved(const QString& path) {
  statusBar()->showMessage(tr("Saved %1").arg(QDir::toNativeSeparators(path)));
  emit save_done(path, true);
}

void MainWindow::on_save_failed(const QString& path, const QString& message) {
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
  QSettings().setValue("window/geometry", saveGeometry());
  QMainWindow::closeEvent(event);
}

}  // namespace bgremove::gui
