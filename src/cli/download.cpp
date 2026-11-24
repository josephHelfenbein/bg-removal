#include "cli/download.hpp"

#include <curl/curl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "bgremove/error.hpp"
#include "embedded.hpp"
#include "infer/session.hpp"
#include "io/sha256.hpp"

namespace bgremove::cli {
namespace fs = std::filesystem;

namespace {

[[noreturn]] void model_error(const std::string& message) { throw Error(ErrorKind::Model, message); }

// Appends the body to `partial`, which is only opened once the first bytes
// arrive, so a failed connection leaves nothing behind.
struct Transfer {
  std::string partial;
  curl_off_t offset = 0;  // bytes already in `partial` when the request went out
  FILE* fp = nullptr;
  std::string error;

  // Progress, on one line rewritten in place on a terminal, otherwise every 10%.
  bool tty = isatty(STDERR_FILENO);
  std::string name;
  int last_tenth = -1;
  std::chrono::steady_clock::time_point last_print;
};

size_t on_body(char* data, size_t size, size_t count, void* user) {
  auto* t = static_cast<Transfer*>(user);
  if (!t->fp) {
    t->fp = std::fopen(t->partial.c_str(), t->offset > 0 ? "ab" : "wb");
    if (!t->fp) {
      t->error = "can't write " + t->partial;
      return 0;
    }
  }
  return std::fwrite(data, size, count, t->fp) * size;
}

int on_progress(void* user, curl_off_t total, curl_off_t now, curl_off_t, curl_off_t) {
  auto* t = static_cast<Transfer*>(user);
  if (total <= 0) return 0;
  const double done = double(t->offset + now), all = double(t->offset + total);
  const auto clock = std::chrono::steady_clock::now();
  const int tenth = int(done * 10 / all);
  if (t->tty ? clock - t->last_print > std::chrono::milliseconds(250) || now == total : tenth != t->last_tenth) {
    std::fprintf(stderr, "%sbgremove: %s: %.0f of %.0f MB (%.0f%%)%s", t->tty ? "\r" : "", t->name.c_str(),
                 done / 1e6, all / 1e6, 100 * done / all, t->tty ? "" : "\n");
    t->last_print = clock;
    t->last_tenth = tenth;
  }
  return 0;
}

// Fetches url into partial, resuming from whatever is already there. If the
// server can't resume, libcurl refuses the whole-file answer, and the fetch
// starts again from nothing.
void fetch(const std::string& url, const std::string& partial, const std::string& name) {
  Transfer t;
  t.partial = partial;
  t.name = name;
  std::error_code ec;
  if (fs::is_regular_file(partial, ec)) t.offset = curl_off_t(fs::file_size(partial, ec));
  if (t.offset > 0) std::fprintf(stderr, "bgremove: resuming %s from %.0f MB\n", name.c_str(), double(t.offset) / 1e6);

  CURL* curl = curl_easy_init();
  if (!curl) model_error("can't start libcurl");
  char curl_error[CURL_ERROR_SIZE] = "";
  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
  curl_easy_setopt(curl, CURLOPT_USERAGENT, "bgremove/" BGREMOVE_VERSION);
  curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, curl_error);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
  // Give up on a connection that has stalled for a minute.
  curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
  curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, on_body);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &t);
  curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
  curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, on_progress);
  curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &t);
  if (t.offset > 0) curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE, t.offset);

  const CURLcode rc = curl_easy_perform(curl);
  long status = 0;
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
  curl_easy_cleanup(curl);
  const bool closed = !t.fp || std::fclose(t.fp) == 0;
  if (t.tty && t.last_tenth >= 0) std::fputc('\n', stderr);

  if (rc == CURLE_OK && closed) return;
  if (!t.error.empty()) throw Error(ErrorKind::Output, t.error);
  // 416 means what's there is as long as the file or longer.
  if (t.offset > 0 && (rc == CURLE_RANGE_ERROR || status == 416)) {
    std::fprintf(stderr, "bgremove: the server can't resume %s; starting again\n", name.c_str());
    fs::remove(partial, ec);
    fetch(url, partial, name);
    return;
  }
  std::string why = curl_error[0] ? curl_error : curl_easy_strerror(rc);
  while (!why.empty() && (why.back() == '.' || why.back() == '\n')) why.pop_back();
  model_error("downloading " + url + " failed: " + why +
              (fs::exists(partial, ec) ? ". Run download-model again to resume." : ""));
}

}  // namespace

int download_model(const std::string& name, Precision precision) {
  const embedded::Model* model = named_model(name);
  if (!model) throw Error(ErrorKind::BadArgs, "download-model needs general or lite, got '" + name + "'");
  const bool fp16 = precision == Precision::Fp16;
  const std::string file = fp16 ? model->fp16_file : model->file;
  const std::string want = fp16 ? model->fp16_sha256 : model->sha256;
  if (file.empty()) model_error("this build has no " + std::string(fp16 ? "FP16 copy of the " : "") + name + " model");

  // The URL is fixed at build time. BGREMOVE_MODEL_URL replaces it, for a
  // mirror or for the tests.
  const char* env_url = std::getenv("BGREMOVE_MODEL_URL");
  const std::string base = env_url && *env_url ? env_url : embedded::kModelUrl;
  if (base.empty()) model_error("this build has no download URL (BGREMOVE_MODEL_URL wasn't set when it was built)");
  const std::string url = base + (base.back() == '/' ? "" : "/") + file;

  const fs::path dir = model_cache_dir();
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec) throw Error(ErrorKind::Output, "can't create " + dir.string() + ": " + ec.message());
  const fs::path path = dir / file;
  const std::string partial = path.string() + ".partial";

  if (fs::is_regular_file(path)) {
    if (sha256_file(path.string()) == want) {
      std::fprintf(stderr, "bgremove: %s is already there and its SHA-256 matches\n", path.c_str());
      return 0;
    }
    std::fprintf(stderr, "bgremove: %s has the wrong SHA-256; fetching it again\n", path.c_str());
    fs::remove(path, ec);
  }

  curl_global_init(CURL_GLOBAL_DEFAULT);
  std::fprintf(stderr, "bgremove: fetching %s\n", url.c_str());
  try {
    fetch(url, partial, file);
  } catch (...) {
    curl_global_cleanup();
    throw;
  }
  curl_global_cleanup();

  const std::string got = sha256_file(partial);
  if (got != want) {
    fs::remove(partial, ec);
    model_error("the downloaded " + file + " has SHA-256 " + got + ", expected " + want +
                " (tools/MODEL.lock). It was deleted.");
  }
  fs::rename(partial, path, ec);
  if (ec) throw Error(ErrorKind::Output, "can't move " + partial + " to " + path.string() + ": " + ec.message());
  std::fprintf(stderr, "bgremove: saved %s, SHA-256 matches\n", path.c_str());
  return 0;
}

}  // namespace bgremove::cli
