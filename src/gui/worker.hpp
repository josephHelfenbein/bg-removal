#pragma once

#include <QObject>
#include <QString>

#include <atomic>
#include <memory>
#include <vector>

#include "bgremove/edits.hpp"
#include "bgremove/image.hpp"
#include "bgremove/pipeline.hpp"
#include "bgremove/remover.hpp"
#include "gui/preview.hpp"

namespace bgremove::gui {

// One finished image. Its previews go to the window separately (finished()),
// so the view, which patches the cutout's as it's edited, has the only copy.
struct Result {
  int job = 0;
  QString path;  // the input
  Matte matte;   // what the model saw
  double seconds = 0;
  Device device = Device::Cpu;  // the provider that ran the model
};

// A brush stroke in the window's list. The id stays the same while the stroke
// is being drawn, so the worker can tell a stroke growing from a new one.
struct EditStroke {
  int id = 0;
  Stroke stroke;
};

// Does the slow work on a thread of its own: loads the model, then for each
// image decodes it, runs the model, refines and builds the preview; renders
// brush edits; and saves cutouts. Calls arrive as queued slot calls from the
// window and run one at a time; results go back as signals.
//
// A new job cancels the one before it: the window calls begin() on its own
// thread, which raises the cancel flag at once, then queues process(). Edits
// work the same way with begin_edit() and edit(), except that a newer edit
// doesn't stop one being rendered, only skips ones still queued: each is
// quick, and showing them as they come is what makes painting feel live.
class Worker : public QObject {
  Q_OBJECT

 public:
  Worker();
  ~Worker() override;

  // Any thread. Makes `job` the latest, so an earlier one still running stops
  // and one still queued is skipped.
  void begin(int job);
  // Any thread. Makes `version` the latest edit, so earlier ones still queued
  // are skipped.
  void begin_edit(int version);

 public slots:
  void load();  // finds and checks the model, then loads it: ready() or load_failed()
  void process(int job, const QString& path);  // finished() or failed(), unless superseded
  // Renders the job's cutout with `strokes`, all of them, in order: edited(),
  // unless superseded.
  void edit(int job, int version, const std::vector<EditStroke>& strokes);
  // Saves the job's cutout with its edits: saved() or save_failed().
  void save(int job, const QString& path, OutputFormat format);

 signals:
  void status(const QString& text);
  void ready();
  void load_failed(const QString& message);
  void stage(int job, const QString& text);
  // With the cutout's preview, and the source's, which shows faintly behind
  // the cutout while restoring.
  void finished(const std::shared_ptr<const Result>& result, const Preview& cutout, const Preview& original);
  void failed(int job, const QString& message);
  void edited(int job, int version, const PreviewPatch& patch);
  void saved(const QString& path);
  void save_failed(const QString& path, const QString& message);

 private:
  struct Editing;
  Edits edits_for(const std::vector<EditStroke>& strokes);

  std::unique_ptr<Remover> remover_;
  std::unique_ptr<Editing> editing_;  // the latest finished job's cutout
  std::atomic<int> latest_{0};
  std::atomic<int> latest_edit_{0};
  std::atomic<bool> cancel_{false};
};

}  // namespace bgremove::gui
