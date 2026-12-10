#pragma once

#include <QImage>
#include <QObject>
#include <QString>

#include <atomic>
#include <memory>

#include "bgremove/image.hpp"
#include "bgremove/pipeline.hpp"
#include "bgremove/remover.hpp"

namespace bgremove::gui {

// One finished image.
struct Result {
  int job = 0;
  QString path;    // the input
  Matte matte;     // what the model saw, for cutting out again at 8 bits
  Image cutout;    // full size, the source's depth: what Save writes
  QImage preview;  // what the window shows (preview_of)
  double seconds = 0;
};

// Does the slow work on a thread of its own: loads the model, then for each
// image decodes it, runs the model, refines and builds the preview; and saves
// cutouts. Calls arrive as queued slot calls from the window and run one at a
// time; results go back as signals.
//
// A new job cancels the one before it: the window calls begin() on its own
// thread, which raises the cancel flag at once, then queues process().
class Worker : public QObject {
  Q_OBJECT

 public:
  Worker() = default;
  ~Worker() override;

  // Any thread. Makes `job` the latest, so an earlier one still running stops
  // and one still queued is skipped.
  void begin(int job);

 public slots:
  void load();  // finds and checks the model, then loads it: ready() or load_failed()
  void process(int job, const QString& path);  // finished() or failed(), unless superseded
  void save(const std::shared_ptr<const Result>& result, const QString& path, OutputFormat format);

 signals:
  void status(const QString& text);
  void ready();
  void load_failed(const QString& message);
  void stage(int job, const QString& text);
  void finished(const std::shared_ptr<const Result>& result);
  void failed(int job, const QString& message);
  void saved(const QString& path);
  void save_failed(const QString& path, const QString& message);

 private:
  std::unique_ptr<Remover> remover_;
  std::atomic<int> latest_{0};
  std::atomic<bool> cancel_{false};
};

}  // namespace bgremove::gui
