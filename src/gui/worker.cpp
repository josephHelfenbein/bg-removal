#include "gui/worker.hpp"

#include <QElapsedTimer>

#include "bgremove/error.hpp"
#include "bgremove/params.hpp"
#include "gui/model_file.hpp"
#include "gui/preview.hpp"

namespace bgremove::gui {
namespace {

QString message_of(const std::exception& e) { return QString::fromStdString(e.what()); }

}  // namespace

Worker::~Worker() = default;

void Worker::begin(int job) {
  latest_.store(job);
  cancel_.store(true);
}

void Worker::load() {
  try {
    const ModelFile model = find_model();
    if (model.check_hash) {
      emit status(tr("Checking the model…"));
      check_model(model.path);
    }
    emit status(tr("Loading the model…"));
    RemoverConfig config;
    config.model = model.path.toStdString();
    remover_ = std::make_unique<Remover>(config);
    emit ready();
  } catch (const std::exception& e) {
    emit load_failed(message_of(e));
  }
}

void Worker::process(int job, const QString& path) {
  // Lower the flag before checking which job is latest: a begin() between the
  // two leaves it up, so this job still stops.
  cancel_.store(false);
  if (job != latest_.load() || !remover_) return;
  QElapsedTimer clock;
  clock.start();
  try {
    auto result = std::make_shared<Result>();
    result->job = job;
    result->path = path;
    result->matte = remover_->analyze(
        path.toStdString(),
        [&](Stage s) { emit stage(job, s == Stage::Decoding ? tr("Opening…") : tr("Finding the subject…")); },
        &cancel_);
    emit stage(job, tr("Refining the edges…"));
    result->cutout = cutout(result->matte, default_params(), {}, &cancel_);
    result->preview = preview_of(result->cutout);
    result->seconds = clock.elapsed() / 1000.0;
    emit finished(result);
  } catch (const Cancelled&) {
    // A newer job took over; it reports for itself.
  } catch (const std::bad_alloc&) {
    emit failed(job, tr("There isn't enough memory to open this image."));
  } catch (const std::exception& e) {
    emit failed(job, message_of(e));
  }
}

void Worker::save(const std::shared_ptr<const Result>& result, const QString& path, OutputFormat format) {
  try {
    const Params& params = default_params();
    if (format == OutputFormat::Webp && result->cutout.bits == 16) {
      // WebP is 8-bit only: cut out again at 8 bits, as the CLI does.
      CutoutOptions eight;
      eight.bits = 8;
      save_cutout(cutout(result->matte, params, eight), path.toStdString(), format, params.png_level);
    } else {
      save_cutout(result->cutout, path.toStdString(), format, params.png_level);
    }
    emit saved(path);
  } catch (const std::exception& e) {
    emit save_failed(path, message_of(e));
  }
}

}  // namespace bgremove::gui
