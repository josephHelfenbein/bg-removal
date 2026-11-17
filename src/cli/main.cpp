#include <cstdio>
#include <exception>
#include <new>

#include "bgremove/error.hpp"
#include "bgremove/params.hpp"
#include "bgremove/pipeline.hpp"
#include "bgremove/version.hpp"
#include "cli/args.hpp"

using namespace bgremove;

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
    Timings timings;
    if (!process_file(args.options, default_params(), &timings)) {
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
