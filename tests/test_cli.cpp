// The command-line tool's exit codes, checked by running it. None of these
// get as far as running the model, so they don't need it.
#include <gtest/gtest.h>
#include <sys/wait.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>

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
  std::ofstream(dir_ / "old.json") << R"({"tau0": 0.01})";
  EXPECT_EQ(run(shell_quote(input_) + " --params " + out("old.json") + " -o " + out("q.png")), 2);
  EXPECT_EQ(run(shell_quote((dir_ / "missing.png").string())), 2);
  // A folder isn't an input.
  EXPECT_EQ(run(shell_quote(dir_.string()) + " -o " + out("f.png")), 2);
  // Options that are gone.
  EXPECT_EQ(run(shell_quote(input_) + " --device dml -o " + out("d.png")), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --device tensorrt -o " + out("e.png")), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --timings -o " + out("t.png")), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --recursive -o " + out("r.png")), 2);
  EXPECT_EQ(run(shell_quote(input_) + " --precision fp16 -o " + out("f.png")), 2);
  EXPECT_EQ(run("download-model"), 2);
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
  std::ofstream(dir_ / "m.onnx") << "not a model";
  EXPECT_EQ(run(shell_quote(input_) + " --model " + out("m.onnx") + " -o " + out("f.png")), 4);
  EXPECT_FALSE(fs::exists(dir_ / "f.png"));
  EXPECT_FALSE(fs::exists(dir_ / "f.png.partial"));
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
