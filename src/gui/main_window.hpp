#pragma once

#include <QMainWindow>
#include <QMessageBox>
#include <QString>
#include <QThread>

#include <memory>

#include "gui/worker.hpp"

class QAction;

namespace bgremove::gui {

class ImageView;

// The app's one window. Opening an image (by dropping it on the window or
// the Dock icon, File > Open, or the command line) starts a job on the
// worker; a newer image cancels the one before it. The finished cutout is
// shown and can be saved as PNG, WebP or TIFF.
class MainWindow : public QMainWindow {
  Q_OBJECT

 public:
  explicit MainWindow(QWidget* parent = nullptr);
  ~MainWindow() override;

  // Opens `path`; before the model has loaded, as soon as it has.
  void open_file(const QString& path);

  // Saves the cutout being shown to `path`, as the format its extension
  // names. Save As asks for the path first; the tests call this directly.
  void save_to(const QString& path);

  // The cutout being shown, or null.
  std::shared_ptr<const Result> result() const { return result_; }

  // With dialogs off, problems are written to stderr instead of shown in
  // modal dialogs, which nobody could close: for --check and the tests.
  void set_dialogs(bool on) { dialogs_ = on; }

 // What the window is doing, for the tests and anything else watching it.
 signals:
  void model_ready();
  void model_failed(const QString& message);
  void result_shown();
  void open_failed(const QString& message);
  void save_done(const QString& path, bool ok);

 protected:
  void dragEnterEvent(QDragEnterEvent* event) override;
  void dropEvent(QDropEvent* event) override;
  void closeEvent(QCloseEvent* event) override;

 private:
  void build_menus();
  void show_idle();
  void choose_and_open();
  void choose_and_save();
  void show_about();
  void report(QMessageBox::Icon icon, const QString& title, const QString& message);

  void on_ready();
  void on_load_failed(const QString& message);
  void on_stage(int job, const QString& text);
  void on_finished(const std::shared_ptr<const Result>& result);
  void on_failed(int job, const QString& message);
  void on_saved(const QString& path);
  void on_save_failed(const QString& path, const QString& message);

  ImageView* view_ = nullptr;
  QAction* save_action_ = nullptr;
  QThread thread_;
  Worker* worker_ = nullptr;  // lives on thread_, deleted when it finishes
  bool dialogs_ = true;
  bool model_ready_ = false;
  QString model_error_;       // why the model couldn't be loaded, if it couldn't
  QString pending_;           // opened before the model was ready
  int job_ = 0;               // the latest job; results from older ones are ignored
  QString current_;           // the image of the latest job
  std::shared_ptr<const Result> result_;
};

}  // namespace bgremove::gui
