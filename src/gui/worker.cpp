#include "gui/worker.hpp"

#include <QElapsedTimer>

#include <algorithm>

#include "bgremove/error.hpp"
#include "bgremove/params.hpp"
#include "gui/model_file.hpp"
#include "infer/session.hpp"

namespace bgremove::gui {
namespace {

QString message_of(const std::exception& e) { return QString::fromStdString(e.what()); }

// The providers to load the model on, in order, until one works. With CUDA
// compiled in that's CUDA and then the CPU. TensorRT is left out: the first
// time, it spends minutes and up to 10 GB building an engine, which the app
// would sit through on "Loading the model…". BGREMOVE_APP_DEVICE (auto, cpu,
// cuda, tensorrt) names one instead, for the tests and for trying another.
std::vector<Device> devices_to_try() {
  const QString name = qEnvironmentVariable("BGREMOVE_APP_DEVICE");
  if (!name.isEmpty()) {
    for (Device d : {Device::Auto, Device::Cpu, Device::Cuda, Device::TensorRT, Device::DirectML}) {
      if (name == device_name(d)) return {d};
    }
    throw Error(ErrorKind::BadArgs, "BGREMOVE_APP_DEVICE is " + name.toStdString() +
                                        "; it can be auto, cpu, cuda, tensorrt or dml");
  }
#if defined(BGREMOVE_HAVE_CUDA)
  return {Device::Cuda, Device::Cpu};
#else
  return {Device::Cpu};
#endif
}

}  // namespace

// The cutout of the latest finished job, being edited.
struct Worker::Editing {
  std::shared_ptr<const Result> result;  // keeps the matte the cutout refers to
  std::unique_ptr<EditableCutout> cutout;
  // Every stroke but the last of the latest list, painted, and their ids: the
  // last one is the one still being drawn, so it's painted on a copy.
  Edits base;
  std::vector<int> base_ids;
};

Worker::Worker() = default;
Worker::~Worker() = default;

void Worker::begin(int job) {
  latest_.store(job);
  cancel_.store(true);
}

void Worker::begin_edit(int version) { latest_edit_.store(version); }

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
    const std::vector<Device> devices = devices_to_try();
    for (size_t i = 0; i < devices.size(); ++i) {
      config.device = devices[i];
      try {
        remover_ = std::make_unique<Remover>(config);
        break;
      } catch (const Error& e) {
        // The last one's error is the one the window reports.
        if (i + 1 == devices.size()) throw;
        qWarning("BG Remove: %s, so it runs on %s", e.what(), device_name(devices[i + 1]));
      }
    }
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
  editing_.reset();  // the window has let go of the last image
  QElapsedTimer clock;
  clock.start();
  try {
    auto result = std::make_shared<Result>();
    result->job = job;
    result->path = path;
    result->device = remover_->device();
    result->matte = remover_->analyze(
        path.toStdString(),
        [&](Stage s) { emit stage(job, s == Stage::Decoding ? tr("Opening…") : tr("Finding the subject…")); },
        &cancel_);
    emit stage(job, tr("Refining the edges…"));
    auto editing = std::make_unique<Editing>();
    editing->cutout = std::make_unique<EditableCutout>(result->matte, default_params(), CutoutOptions(), &cancel_);
    editing->base = Edits(result->matte.source.width, result->matte.source.height);
    const Preview cutout = preview_of(editing->cutout->image()), original = preview_of(result->matte.source);
    result->seconds = clock.elapsed() / 1000.0;
    editing->result = result;
    editing_ = std::move(editing);
    emit finished(result, cutout, original);
  } catch (const Cancelled&) {
    // A newer job took over; it reports for itself.
  } catch (const std::bad_alloc&) {
    emit failed(job, tr("There isn't enough memory to open this image."));
  } catch (const std::exception& e) {
    emit failed(job, message_of(e));
  }
}

Edits Worker::edits_for(const std::vector<EditStroke>& strokes) {
  const Image& image = editing_->cutout->image();
  if (strokes.empty()) return Edits(image.width, image.height);
  // Paint onto the cached strokes if the new list starts with them (a stroke
  // growing, or a new one after it); start again if it doesn't (an undo).
  std::vector<int> ids;
  for (size_t i = 0; i + 1 < strokes.size(); ++i) ids.push_back(strokes[i].id);
  std::vector<int>& base_ids = editing_->base_ids;
  if (base_ids.size() > ids.size() || !std::equal(base_ids.begin(), base_ids.end(), ids.begin())) {
    editing_->base = Edits(image.width, image.height);
    base_ids.clear();
  }
  for (size_t i = base_ids.size(); i < ids.size(); ++i) {
    editing_->base.paint(strokes[i].stroke);
    base_ids.push_back(ids[i]);
  }
  Edits edits = editing_->base;
  edits.paint(strokes.back().stroke);
  return edits;
}

void Worker::edit(int job, int version, const std::vector<EditStroke>& strokes) {
  if (job != latest_.load() || version != latest_edit_.load() || !editing_ || editing_->result->job != job) return;
  try {
    const Rows rows = editing_->cutout->update(edits_for(strokes), &cancel_);
    emit edited(job, version, preview_patch(editing_->cutout->image(), rows.first, rows.last));
  } catch (const Cancelled&) {
    // A new image is opening; this one's going.
  } catch (const std::exception& e) {
    // Only a bug gets here (the window makes the strokes); keep the last edits.
    qWarning("BG Remove: an edit failed: %s", e.what());
  }
}

void Worker::save(int job, const QString& path, OutputFormat format) {
  try {
    if (!editing_ || editing_->result->job != job) throw Error(ErrorKind::BadArgs, "there's no cutout to save");
    const Params& params = default_params();
    const Image& image = editing_->cutout->image();
    if (format == OutputFormat::Webp && image.bits == 16) {
      // WebP is 8-bit only: cut out again at 8 bits, as the CLI does.
      CutoutOptions eight;
      eight.bits = 8;
      eight.edits = &editing_->cutout->edits();
      save_cutout(cutout(editing_->result->matte, params, eight), path.toStdString(), format, params.png_level);
    } else {
      save_cutout(image, path.toStdString(), format, params.png_level);
    }
    emit saved(path);
  } catch (const std::exception& e) {
    emit save_failed(path, message_of(e));
  }
}

}  // namespace bgremove::gui
