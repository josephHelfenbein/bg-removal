// download-model against a small HTTP server on 127.0.0.1 that serves the lite
// model and can misbehave: cut the first answer short, flip a byte, or ignore
// Range requests. Skipped when the lite model hasn't been exported.
#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

#include "golden.hpp"

namespace fs = std::filesystem;

namespace {

class FileServer {
 public:
  struct Faults {
    size_t cut_after = 0;  // close the first answer after this many body bytes
    bool corrupt = false;  // flip one byte in the middle
    bool ignore_range = false;
  };

  FileServer(const std::string& path, Faults faults) : data_(golden::read_bytes(path)), faults_(faults) {
    fd_ = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof addr;
    if (bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 || listen(fd_, 4) != 0 ||
        getsockname(fd_, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
      ADD_FAILURE() << "can't listen on 127.0.0.1";
      return;
    }
    port_ = ntohs(addr.sin_port);
    thread_ = std::thread([this] { serve(); });
  }

  ~FileServer() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
    close(fd_);
  }

  std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }

  // The Range header of each request so far, empty where there was none.
  std::vector<std::string> ranges() {
    std::lock_guard<std::mutex> lock(mutex_);
    return ranges_;
  }

 private:
  void serve() {
    for (int request = 0; !stop_; ) {
      pollfd p{fd_, POLLIN, 0};
      if (poll(&p, 1, 100) <= 0) continue;
      const int c = accept(fd_, nullptr, nullptr);
      if (c < 0) continue;
      std::string head;
      char buf[4096];
      while (head.find("\r\n\r\n") == std::string::npos) {
        const ssize_t n = read(c, buf, sizeof buf);
        if (n <= 0) break;
        head.append(buf, size_t(n));
      }
      std::string range;
      size_t offset = 0;
      if (const size_t at = head.find("\r\nRange: bytes="); at != std::string::npos) {
        range = head.substr(at + 2, head.find("\r\n", at + 2) - at - 2);
        offset = std::stoull(head.substr(at + 15));
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        ranges_.push_back(range);
      }
      const bool partial = !range.empty() && !faults_.ignore_range && offset < data_.size();
      if (!partial) offset = 0;
      std::string reply = partial ? "HTTP/1.1 206 Partial Content\r\n" : "HTTP/1.1 200 OK\r\n";
      reply += "Content-Length: " + std::to_string(data_.size() - offset) + "\r\n";
      if (partial) {
        reply += "Content-Range: bytes " + std::to_string(offset) + "-" + std::to_string(data_.size() - 1) + "/" +
                 std::to_string(data_.size()) + "\r\n";
      }
      reply += "Connection: close\r\n\r\n";
      send_all(c, reply.data(), reply.size());
      std::vector<uint8_t> body(data_.begin() + long(offset), data_.end());
      if (faults_.corrupt) body[body.size() / 2] ^= 0xff;
      size_t n = body.size();
      if (request == 0 && faults_.cut_after) n = std::min(n, faults_.cut_after);
      send_all(c, body.data(), n);
      close(c);
      ++request;
    }
  }

  static void send_all(int c, const void* data, size_t n) {
    const char* p = static_cast<const char*>(data);
    while (n > 0) {
      const ssize_t sent = send(c, p, n, MSG_NOSIGNAL);
      if (sent <= 0) return;
      p += sent;
      n -= size_t(sent);
    }
  }

  std::vector<uint8_t> data_;
  Faults faults_;
  int fd_ = -1;
  int port_ = 0;
  std::atomic<bool> stop_{false};
  std::thread thread_;
  std::mutex mutex_;
  std::vector<std::string> ranges_;
};

class Download : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!fs::exists(BGREMOVE_TEST_MODEL_LITE)) GTEST_SKIP() << "no lite model at " << BGREMOVE_TEST_MODEL_LITE;
    dir_ = fs::temp_directory_path() / ("bgremove_download_" + std::to_string(::getpid()));
    fs::remove_all(dir_);
    // download() points both HOME and XDG_CACHE_HOME at dir_, so the cache is
    // under dir_ whichever one this platform uses.
#if defined(__APPLE__)
    models_ = dir_ / "Library" / "Caches" / "bgremove" / "models";
#else
    models_ = dir_ / "bgremove" / "models";
#endif
    model_ = models_ / fs::path(BGREMOVE_TEST_MODEL_LITE).filename();
  }
  void TearDown() override { fs::remove_all(dir_); }

  int download(const std::string& url) const {
    const std::string cmd = "HOME='" + dir_.string() + "' XDG_CACHE_HOME='" + dir_.string() +
                            "' BGREMOVE_MODEL_URL='" + url + "' '" + BGREMOVE_EXE +
                            "' download-model lite >/dev/null 2>&1";
    const int status = std::system(cmd.c_str());
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  }
  bool has_the_model() const {
    return fs::exists(model_) && golden::read_bytes(model_.string()) == golden::read_bytes(BGREMOVE_TEST_MODEL_LITE);
  }
  fs::path partial() const { return model_.string() + ".partial"; }

  fs::path dir_, models_, model_;
};

}  // namespace

TEST_F(Download, FetchesIntoAnEmptyCache) {
  FileServer server(BGREMOVE_TEST_MODEL_LITE, {});
  EXPECT_EQ(download(server.url()), 0);
  EXPECT_TRUE(has_the_model());
  EXPECT_FALSE(fs::exists(partial()));
  // Already there with the right hash: nothing to fetch.
  EXPECT_EQ(download(server.url()), 0);
  EXPECT_EQ(server.ranges().size(), 1u);
}

TEST_F(Download, KeepsNoFileWithTheWrongHash) {
  FileServer::Faults faults;
  faults.corrupt = true;
  FileServer server(BGREMOVE_TEST_MODEL_LITE, faults);
  EXPECT_EQ(download(server.url()), 4);
  EXPECT_FALSE(fs::exists(model_));
  EXPECT_FALSE(fs::exists(partial()));
}

TEST_F(Download, ResumesAfterAnInterruption) {
  const size_t cut = 50 << 20;
  FileServer::Faults faults;
  faults.cut_after = cut;
  FileServer server(BGREMOVE_TEST_MODEL_LITE, faults);
  EXPECT_EQ(download(server.url()), 4);
  ASSERT_TRUE(fs::exists(partial()));
  EXPECT_EQ(fs::file_size(partial()), cut);
  EXPECT_EQ(download(server.url()), 0);
  EXPECT_TRUE(has_the_model());
  const auto ranges = server.ranges();
  ASSERT_EQ(ranges.size(), 2u);
  EXPECT_EQ(ranges[0], "");
  EXPECT_EQ(ranges[1], "Range: bytes=" + std::to_string(cut) + "-");
}

TEST_F(Download, StartsAgainWhenTheServerCantResume) {
  fs::create_directories(models_);
  std::ofstream(partial()) << "the start of some other download";
  FileServer::Faults faults;
  faults.ignore_range = true;
  FileServer server(BGREMOVE_TEST_MODEL_LITE, faults);
  EXPECT_EQ(download(server.url()), 0);
  EXPECT_TRUE(has_the_model());
  EXPECT_FALSE(fs::exists(partial()));
}

TEST_F(Download, ReplacesACachedFileWithTheWrongHash) {
  fs::create_directories(models_);
  std::ofstream(model_) << "not a model";
  FileServer server(BGREMOVE_TEST_MODEL_LITE, {});
  EXPECT_EQ(download(server.url()), 0);
  EXPECT_TRUE(has_the_model());
}

TEST_F(Download, FailsCleanlyWithNoServer) {
  int port = 0;
  {
    FileServer server(BGREMOVE_TEST_MODEL_LITE, {});  // a port that was free a moment ago
    port = std::stoi(server.url().substr(server.url().rfind(':') + 1));
  }
  EXPECT_EQ(download("http://127.0.0.1:" + std::to_string(port)), 4);
  EXPECT_FALSE(fs::exists(model_));
  EXPECT_FALSE(fs::exists(partial()));
}
