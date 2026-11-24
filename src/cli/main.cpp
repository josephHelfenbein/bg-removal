#include <cstdio>
#include <exception>
#include <fstream>
#include <new>
#include <sstream>

#include "bgremove/error.hpp"
#include "bgremove/params.hpp"
#include "bgremove/pipeline.hpp"
#include "bgremove/version.hpp"
#include "cli/args.hpp"
#include "cli/batch.hpp"
#include "cli/download.hpp"

using namespace bgremove;

namespace {

Params load_params(const cli::Args& args) {
  Params params = default_params();
  if (!args.params_file.empty()) {
    std::ifstream in(args.params_file);
    if (!in) throw Error(ErrorKind::BadArgs, "can't read " + args.params_file);
    std::stringstream text;
    text << in.rdbuf();
    params = parse_params(text.str(), params);
  }
  if (args.png_level >= 0) params.png_level = args.png_level;
  return params;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const cli::Args args = cli::parse_args(argc, argv);
    if (args.action == cli::Action::Help) {
      std::fputs(cli::kUsage, stdout);
      return 0;
    }
    if (args.action == cli::Action::Version) {
      std::printf("bgremove %s\n", version());
      return 0;
    }
    if (args.action == cli::Action::DownloadModel) return cli::download_model(args.download, args.options.precision);
    if (args.batch) return cli::run_batch(args, load_params(args));
    Timings timings;
    if (!process_file(args.options, load_params(args), &timings)) {
      std::fprintf(stderr, "bgremove: %s exists, skipping (use --overwrite to replace it)\n",
                   args.options.output.c_str());
      return 0;
    }
    if (args.timings) std::fprintf(stderr, "%s\n", timings.to_json().c_str());
    return 0;
  } catch (const Error& e) {
    std::fprintf(stderr, "bgremove: %s\n", e.what());
    if (e.kind() == ErrorKind::BadArgs) std::fputs("Run bgremove --help for usage.\n", stderr);
    return e.exit_code();
  } catch (const std::bad_alloc&) {
    std::fputs("bgremove: out of memory\n", stderr);
    return static_cast<int>(ErrorKind::BadInput);  // almost always an image too big for the machine
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bgremove: unexpected error: %s\n", e.what());
    return 1;
  }
}
