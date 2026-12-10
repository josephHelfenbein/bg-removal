#pragma once

#include <QMainWindow>
#include <QMessageBox>
#include <QString>
#include <QThread>

#include <deque>
#include <memory>
#include <vector>

#include "gui/worker.hpp"

class QAction;
class QLabel;
class QSlider;

namespace bgremove::gui {

class ImageView;

// The app's one window. Opening an image (by dropping it on the window or
// the Dock icon, File > Open, or the command line) starts a job on the
// worker; a newer image cancels the one before it. The finished cutout is
// shown, can be touched up with the Erase and Restore brushes, and saved as
// PNG, WebP or TIFF.
//
// The window keeps the list of strokes, and the undone ones for Redo; each
// change sends the whole list to the worker, which renders the rows it
// changes and sends them back for the view. Opening another image, or
// closing, asks first if there are edits that haven't been saved.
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

  // The strokes on it, in order.
  std::vector<Stroke> strokes() const;
  void undo();
  void redo();

  // With dialogs off, problems are written to stderr instead of shown in
  // modal dialogs, which nobody could close: for --check and the tests.
  void set_dialogs(bool on) { dialogs_ = on; }

 // What the window is doing, for the tests and anything else watching it.
 signals:
  void model_ready();
  void model_failed(const QString& message);
  void result_shown();
  void edits_shown();  // the latest edits are rendered and in the view
  void open_failed(const QString& message);
  void save_done(const QString& path, bool ok);

 protected:
  void dragEnterEvent(QDragEnterEvent* event) override;
  void dropEvent(QDropEvent* event) override;
  void closeEvent(QCloseEvent* event) override;

 private:
  void build_menus();
  void build_tools(QMenu* edit);
  void show_idle();
  void choose_and_open();
  void choose_and_save();
  void show_about();
  void report(QMessageBox::Icon icon, const QString& title, const QString& message);
  bool confirm_discard();  // true if there are no unsaved edits, or they can go
  std::vector<int> stroke_ids() const;
  void reset_edits();
  void send_edits();
  void update_edit_state();
  void on_stroke_changed(const Stroke& stroke, bool done);
  void on_brush_size_changed(double points);
  void on_zoom_changed(double scale, bool fitted);

  void on_ready();
  void on_load_failed(const QString& message);
  void on_stage(int job, const QString& text);
  void on_finished(const std::shared_ptr<const Result>& result, const Preview& cutout, const Preview& original);
  void on_failed(int job, const QString& message);
  void on_edited(int job, int version, const PreviewPatch& patch);
  void on_saved(const QString& path);
  void on_save_failed(const QString& path, const QString& message);

  ImageView* view_ = nullptr;
  QAction* save_action_ = nullptr;
  QAction* undo_action_ = nullptr;
  QAction* redo_action_ = nullptr;
  QList<QAction*> tool_actions_;  // in ImageView::Tool's order
  QSlider* brush_slider_ = nullptr;
  QLabel* brush_label_ = nullptr;
  QList<QAction*> zoom_actions_;  // the View menu's, enabled while a cutout is shown
  QLabel* zoom_label_ = nullptr;
  QThread thread_;
  Worker* worker_ = nullptr;  // lives on thread_, deleted when it finishes
  bool dialogs_ = true;
  bool model_ready_ = false;
  QString model_error_;       // why the model couldn't be loaded, if it couldn't
  QString pending_;           // opened before the model was ready
  int job_ = 0;               // the latest job; results from older ones are ignored
  QString current_;           // the image of the latest job
  std::shared_ptr<const Result> result_;

  std::vector<EditStroke> strokes_;
  std::vector<EditStroke> undone_;  // for Redo, the last undone at the back
  bool stroke_open_ = false;        // strokes_.back() is still being drawn
  int next_stroke_id_ = 0;
  int edit_version_ = 0;            // the latest edits sent to the worker
  std::vector<int> saved_ids_;      // the strokes in the last saved file
  struct Saving {
    int job;
    std::vector<int> ids;  // its strokes
  };
  std::deque<Saving> saving_;  // the saves in progress, oldest first (the worker does them in order)
};

}  // namespace bgremove::gui
