#include "cli/batch.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <map>

#include "bgremove/error.hpp"

namespace bgremove::cli {
namespace fs = std::filesystem;

namespace {

bool is_image_name(const fs::path& p) {
  std::string ext = p.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".webp" || ext == ".tif" || ext == ".tiff";
}

// JSON string contents for a path.
std::string json_escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    if (static_cast<unsigned char>(c) < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof buf, "\\u%04x", c);
      out += buf;
    } else {
      out += c;
    }
  }
  return out;
}

}  // namespace

std::vector<BatchItem> list_batch(const Options& options, bool recursive) {
  const fs::path root(options.input);
  std::vector<fs::path> inputs;  // relative to root
  std::error_code ec;
  auto add = [&](const fs::directory_entry& entry) {
    if (entry.is_regular_file(ec) && is_image_name(entry.path())) inputs.push_back(entry.path().lexically_relative(root));
  };
  if (recursive) {
    for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
      add(*it);
    }
  } else {
    for (auto it = fs::directory_iterator(root, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) add(*it);
  }
  if (ec) throw Error(ErrorKind::BadArgs, "can't list " + options.input + ": " + ec.message());
  std::sort(inputs.begin(), inputs.end());

  std::vector<BatchItem> items;
  std::map<std::string, std::string> taken;
  for (const fs::path& rel : inputs) {
    const fs::path out = fs::path(options.output) / rel.parent_path() /
                         (rel.stem().string() + "_nobg" + extension(options.format));
    const std::string in = (root / rel).string();
    if (auto [it, fresh] = taken.emplace(out.string(), in); !fresh) {
      throw Error(ErrorKind::BadArgs, it->second + " and " + in + " would both write " + out.string());
    }
    items.push_back({in, out.string()});
  }
  return items;
}

int run_batch(const Args& args, const Params& params) {
  const std::vector<BatchItem> items = list_batch(args.options, args.recursive);
  std::vector<fs::path> dirs = {args.options.output};
  for (const BatchItem& item : items) dirs.push_back(fs::path(item.output).parent_path());
  for (const fs::path& dir : dirs) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) throw Error(ErrorKind::Output, "can't create " + dir.string() + ": " + ec.message());
  }

  size_t written = 0, skipped = 0;
  std::vector<size_t> failed;
  const size_t n = items.size();
  process_batch(items, args.options, params, [&](const BatchResult& r) {
    const BatchItem& item = items[r.index];
    switch (r.status) {
      case BatchResult::Done:
        ++written;
        std::fprintf(stderr, "bgremove: [%zu/%zu] %s -> %s (%.1f s)\n", r.index + 1, n, item.input.c_str(),
                     item.output.c_str(), r.timings.total_ms / 1e3);
        if (args.timings) {
          std::fprintf(stderr, "{\"input\": \"%s\", %s\n", json_escape(item.input).c_str(),
                       r.timings.to_json().c_str() + 1);
        }
        break;
      case BatchResult::Skipped:
        ++skipped;
        std::fprintf(stderr, "bgremove: [%zu/%zu] %s exists, skipping (use --overwrite to replace it)\n", r.index + 1,
                     n, item.output.c_str());
        break;
      case BatchResult::Failed:
        failed.push_back(r.index);
        std::fprintf(stderr, "bgremove: [%zu/%zu] %s failed: %s\n", r.index + 1, n, item.input.c_str(),
                     r.error.c_str());
        break;
    }
  });

  std::fprintf(stderr, "bgremove: %zu written, %zu skipped, %zu failed, of %zu in %s\n", written, skipped,
               failed.size(), n, args.options.input.c_str());
  for (size_t i : failed) std::fprintf(stderr, "bgremove: failed: %s\n", items[i].input.c_str());
  return failed.empty() ? 0 : 1;
}

}  // namespace bgremove::cli
