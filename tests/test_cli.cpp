// Exit codes from the spec, checked by running the real binary. None of these
// get as far as inference, so they don't need the model.
#include <gtest/gtest.h>
#include <sys/wait.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>

#include "embedded.hpp"
#include "golden.hpp"

namespace fs = std::filesystem;

namespace {

int run(const std::string& args, const std::string& env = "") {
  const std::string cmd = env + " '" + BGREMOVE_EXE + "' " + args + " >/dev/null 2>&1";
  const int status = std::system(cmd.c_str());
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

std::string shell_quote(const std::string& s) { return "'" + s + "'"; }

class Cli : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = fs::temp_directory_path() / ("bgremove_cli_" + std::to_string(::getpid()));
    fs::create_directories(dir_);
    input_ = golden::path("decode/png_rgb8.png");
  }
  void TearDown() override { fs::remove_all(dir_); }
  std::string out(const std::string& name) const { return shell_quote((dir_ / name).string()); }

  fs::path dir_;
  std::string input_;
};

}  // namespace

TEST_F(Cli, HelpAndVersionSucceed) {
  EXPECT_EQ(run("--help"), 0);
  EXPECT_EQ(run("--version"), 0);
}

TEST_F(Cli, BadArgumentsExitWith2) {
  EXPECT_EQ(run(""), 2);
  EXPECT_EQ(run("--frobnicate " + shell_quote(input_)), 2);
  EXPECT_EQ(run(shell_quote(input_) + " -o"), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --threads 0"), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --max-megapixels -1"), 2);
  EXPECT_EQ(run(shell_quote(input_) + " -o " + out("x.jpg")), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --format gif"), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --format webp -o " + out("x.png")), 2);
  EXPECT_EQ(run(shell_quote(input_) + " -o " + out("x.webp") + " --depth 16"), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --depth 12"), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --png-level 10"), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --refine some"), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --refine"), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --no-refine=yes"), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --params " + out("missing.json")), 2);
  std::ofstream(dir_ / "bad.json") << R"({"eps": -1})";
  EXPECT_EQ(run(shell_quote(input_) + " --params " + out("bad.json") + " -o " + out("p.png")), 2);
  std::ofstream(dir_ / "ml.json") << R"({"foreground": "multilevel"})";
  EXPECT_EQ(run(shell_quote(input_) + " --params " + out("ml.json") + " -o " + out("q.png")), 2);
  EXPECT_EQ(run(shell_quote((dir_ / "missing.png").string())), 2);
  // A folder as INPUT needs an output folder, and not the input folder or one inside it.
  EXPECT_EQ(run(shell_quote(dir_.string())), 2);
  EXPECT_EQ(run(shell_quote(dir_.string()) + " -o " + shell_quote(dir_.string())), 2);
  EXPECT_EQ(run(shell_quote(dir_.string()) + " -o " + out("sub")), 2);
  std::ofstream(dir_ / "file.txt") << "x";
  EXPECT_EQ(run(shell_quote(dir_.string()) + " -o " + out("file.txt")), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --recursive -o " + out("r.png")), 2);
  EXPECT_EQ(run("download-model huge"), 2);
  EXPECT_EQ(run("download-model lite general"), 2);
  EXPECT_EQ(run("download-model lite --precision fp8"), 2);
}

TEST_F(Cli, BadInputExitsWith3) {
  EXPECT_EQ(run(shell_quote(golden::path("decode/bad_other.gif")) + " -o " + out("a.png")), 3);
  EXPECT_EQ(run(shell_quote(golden::path("decode/bad_jpeg_truncated.jpg")) + " -o " + out("b.png")), 3);
  EXPECT_EQ(run(shell_quote(golden::path("decode/bad_jpeg_cmyk.jpg")) + " -o " + out("c.png")), 3);
  EXPECT_EQ(run(shell_quote(input_) + " --max-megapixels 0.0001 -o " + out("d.png")), 3);
  EXPECT_FALSE(fs::exists(dir_ / "a.png"));
}

TEST_F(Cli, ModelProblemsExitWith4) {
  EXPECT_EQ(run(shell_quote(input_) + " --model " + out("none.onnx") + " -o " + out("a.png")), 4);
  // CUDA in FP16 wants the _fp16 copy next to a --model path.
  std::ofstream(dir_ / "m.onnx") << "not a model";
  EXPECT_EQ(run(shell_quote(input_) + " --model " + out("m.onnx") + " --device cuda --precision fp16 -o " + out("f.png")),
            4);
  // "general" with an empty cache, then with a file whose hash is wrong.
  const fs::path home = dir_ / "home";
  const fs::path models = home / "Library" / "Caches" / "bgremove" / "models";
  fs::create_directories(models);
  const std::string env = "HOME=" + shell_quote(home.string()) + " XDG_CACHE_HOME=" + shell_quote((home / ".cache").string());
  EXPECT_EQ(run(shell_quote(input_) + " -o " + out("b.png"), env), 4);
  for (const fs::path& d : {models, home / ".cache" / "bgremove" / "models"}) {
    fs::create_directories(d);
    for (const auto& m : bgremove::embedded::kModels) std::ofstream(d / m.file) << "not a model";
  }
  EXPECT_EQ(run(shell_quote(input_) + " -o " + out("c.png"), env), 4);
  EXPECT_EQ(run(shell_quote(input_) + " --model lite -o " + out("c.png"), env), 4);
  EXPECT_FALSE(fs::exists(dir_ / "c.png"));
  EXPECT_FALSE(fs::exists(dir_ / "c.png.partial"));
}

TEST_F(Cli, UnwritableOutputExitsWith5) {
  EXPECT_EQ(run(shell_quote(input_) + " -o " + out("no/such/dir/x.png")), 5);
}

TEST_F(Cli, ExistingOutputIsSkipped) {
  const fs::path existing = dir_ / "keep.png";
  std::ofstream(existing) << "untouched";
  EXPECT_EQ(run(shell_quote(input_) + " -o " + shell_quote(existing.string())), 0);
  std::ifstream in(existing);
  std::string content;
  in >> content;
  EXPECT_EQ(content, "untouched");
}
