// The built bundle in a small OFX host (host/, from LTX Alpha Gen's system tests), with a throwaway home
// folder: Check Size, the Crop and Mask view and the refusals. The mask is the picture's alpha, since that
// host leaves optional inputs unconnected.
//
//   test_node <LTXInpaintVideo.ofx> [--process]
//
// --process also presses Process and runs the model for real (about 2 minutes; needs the models in the real
// home folder and no other LTX job running). It is not part of ctest. The take's folder is printed.
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>

#include "host/ofx_host.h"

using namespace systest;

static int failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                      \
    }                                                                  \
  } while (0)

// Status on one line: the node breaks it to fit its box.
static std::string statusOf(Instance& node) {
  std::string s = node.getString("status");
  for (char& c : s)
    if (c == '\n') c = ' ';
  return s;
}

static bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// A wall of blocks with a light moving across it, and a dark ball that crosses on frames 0 to `busy`.
static FrameSource scene(int busy, bool alphaMask, float gain = 1.0f) {
  return [=](int f, int w, int h, std::vector<float>& px) {
    const float cx = 0.4f * w + 4.0f * f, cy = 0.55f * h, r = 30.0f;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        float* p = &px[(size_t(y) * w + x) * 4];
        const int row = y / 32, col = (x + (row % 2) * 32) / 64;
        const bool joint = y % 32 < 3 || (x + (row % 2) * 32) % 64 < 3;
        const float light = 0.55f + 0.25f * std::sin(0.006f * x + 0.05f * f), v = joint ? 0.25f : 0.5f + 0.06f * ((row * 7 + col * 5) % 4);
        p[0] = v * light * 1.2f * gain, p[1] = v * light * 0.85f * gain, p[2] = v * light * 0.7f * gain;
        const bool ball = f <= busy && std::hypot(x - cx, y - cy) < r;
        if (ball) p[0] = p[1] = p[2] = 0.05f;
        p[3] = alphaMask ? (ball ? 1.0f : 0.0f) : 1.0f;
      }
  };
}

// A mask: the same ball on frames 0 to `busy`, drawn in the color and the alpha as given.
static FrameSource ballMask(int busy, bool inColor, bool inAlpha, float elsewhereAlpha = 0.0f) {
  return [=](int f, int w, int h, std::vector<float>& px) {
    const float cx = 0.4f * w + 4.0f * f, cy = 0.55f * h, r = 30.0f;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        float* p = &px[(size_t(y) * w + x) * 4];
        const bool ball = f <= busy && std::hypot(x - cx, y - cy) < r;
        p[0] = p[1] = p[2] = ball && inColor ? 1.0f : 0.0f;
        p[3] = ball && inAlpha ? 1.0f : elsewhereAlpha;
      }
  };
}

// The plugin asks for a render through a script. Here that script leaves a note, and this is the host that renders.
static std::string gNote;
static int gRenders = 0;
static std::set<int> gFail;  // frames the host doesn't deliver

static void makeRenderScript(const std::string& home) {
  gNote = home + "/render";
  std::ofstream(home + "/render.sh") << "[ \"$3\" = --abort ] && { touch '" << gNote << ".abort'; exit 0; }\n"
                                     << "rm -f '" << gNote << ".done'\necho \"$3 $4 $5\" > '" << gNote << ".part'\nmv '" << gNote
                                     << ".part' '" << gNote << "'\nwhile [ ! -f '" << gNote << ".done' ]; do sleep 0.02; done\n"
                                     << "cat '" << gNote << ".done'\n";
  setenv("LTXIV_TEST_RENDER", (home + "/render.sh").c_str(), 1);
}

static void renderIfAsked(Instance& node) {
  std::ifstream in(gNote);
  std::string token;
  int first = 0, last = -1;
  if (!(in >> token >> first >> last)) return;
  in.close();
  unlink(gNote.c_str());
  ++gRenders;
  node.render(first);  // the viewer, before the token is there: not part of the reading
  node.setString("readToken", token);
  for (int f = last; f >= first; --f)  // any order
    if (!gFail.count(f)) CHECK(node.render(f).status == kOfxStatOK);
  std::ofstream(gNote + ".tmp") << (gFail.empty() ? "LTXIV RENDERED\n" : "LTXIV PROBLEM the render failed\n");
  rename((gNote + ".tmp").c_str(), (gNote + ".done").c_str());
}

// Presses a button and waits for what it reads in the background, as a host's event loop would.
static void press(Instance& node, const char* button) {
  const auto t0 = std::chrono::steady_clock::now();
  node.press(button);
  CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(500));  // the host is never kept waiting
  for (int i = 0; i < 1200; ++i) {
    node.pumpUi();
    renderIfAsked(node);
    const std::string s = statusOf(node);
    if (!has(s, "Reading ")) return;
    usleep(25000);
  }
  CHECK(!"the reading never ended");
}

int main(int argc, char** argv) {
  if (argc < 2) return std::fprintf(stderr, "usage: test_node BUNDLE_BINARY [--process]\n"), 2;
  const bool processing = argc > 2 && !std::strcmp(argv[2], "--process");
  const std::string real = std::getenv("HOME") ? std::getenv("HOME") : "";
  char tmpl[] = "/tmp/ltxiv_test_XXXXXX";
  const std::string home = mkdtemp(tmpl);
  if (processing) {  // the models, and the licence as this user accepted it
    mkdir((home + "/.config").c_str(), 0755);
    mkdir((home + "/.config/ltx-alphagen").c_str(), 0755);
    symlink((real + "/LTX-2.5").c_str(), (home + "/LTX-2.5").c_str());
    std::ifstream in(real + "/.config/ltx-alphagen/config.conf");
    std::ofstream out(home + "/.config/ltx-alphagen/config.conf");
    for (std::string line; std::getline(in, line);)
      if (line.rfind("cache_dir=", 0) != 0) out << line << '\n';  // the test's takes stay in the throwaway home
  }
  setenv("HOME", home.c_str(), 1);
  setenv("LTXIV_TEST", "1", 1);  // no message windows
  makeRenderScript(home);

  Host host(argv[1]);
  if (!host.loaded()) return std::fprintf(stderr, "%s\n", host.loadError().c_str()), 1;
  CHECK(host.describe() == kOfxStatOK);

  {  // it fits: the ball crosses on frames 0-8 of 17
    auto node = host.createInstance(1280, 720, 17, scene(8, true));
    CHECK(!node->getString("nodeId").empty());
    press(*node, "checkSize");
    CHECK(node->messages.empty());
    CHECK(node->getString("status").find('\n') != std::string::npos && node->getString("status").find('\n') <= 48);
    CHECK(has(statusOf(*node), "Fits. Frames 0-16 (17)") && has(statusOf(*node), "mask on 9 of 17 frames"));
    int first = -1, last = -1, x = 0, y = 0, w = 0, h = 0;
    CHECK(std::sscanf(node->getString("cropState").c_str(), "%d,%d,%d,%d,%d,%d", &first, &last, &x, &y, &w, &h) == 6);
    CHECK(first == 0 && last == 16 && w % 32 == 0 && h % 32 == 0);
    CHECK(x <= 512 - 30 - 134 && x + w >= 512 + 32 + 30 + 134);  // the whole path, with the margins
    const int top = 720 - y - h;
    CHECK(top <= 396 - 30 && top + h >= 396 + 30);

    Rendered r = node->render(4);  // View: Picture. Untouched, alpha too
    CHECK(r.status == kOfxStatOK);
    std::vector<float> want(size_t(1280) * 720 * 4);
    scene(8, true)(4, 1280, 720, want);
    CHECK(r.rgba == want);

    node->setInt("viewMode", 1);
    r = node->render(4);
    const auto green = [&r](int px, int row) {
      const float* p = r.px(px, row);
      return std::fabs(p[0] - 0.4f) < 1e-4f && std::fabs(p[1] - 1.0f) < 1e-4f && p[2] == 0.0f;
    };
    CHECK(green(512 + 16, 396));
    // Frames 2 to 6 count for frame 4, each grown by 6 and 6 pixels: the ball's edge at 520-30 and 536+30.
    CHECK(green(520 - 30 + 1 - 12, 396) && !green(520 - 30 - 2 - 12, 396));
    CHECK(green(536 + 30 - 1 + 12, 396) && !green(536 + 30 + 1 + 12, 396));
    const float* out = r.px(2, 2);  // outside the crop: the same picture, dark
    CHECK(std::fabs(out[0] - want[(size_t(2) * 1280 + 2) * 4] * 0.3f) < 1e-5f);
    const float* in = r.px(x + 4, top + 4);  // inside it: untouched
    CHECK(std::fabs(in[0] - want[(size_t(top + 4) * 1280 + x + 4) * 4]) < 1e-6f);
    r = node->render(12);  // clean frames stay clean
    CHECK(!green(512 + 32, 396));

    node->setInt("firstFrame", 4);
    node->setInt("lastFrame", 12);
    press(*node, "checkSize");
    CHECK(has(statusOf(*node), "Fits. Frames 4-12 (9)"));
    node->setInt("lastFrame", 4);
    press(*node, "checkSize");
    CHECK(has(statusOf(*node), "LTX Inpaint Still"));
    if (!processing) {
      press(*node, "process");
      CHECK(has(statusOf(*node), "licence"));
    }
  }
  {  // an ordinary picture has solid alpha: that is no mask
    auto node = host.createInstance(640, 360, 9, scene(8, false));
    press(*node, "checkSize");
    CHECK(has(statusOf(*node), "No mask"));
  }
  {  // a connected mask, however the host delivers it: every kind gives the same crop
    const auto plate = scene(8, false);
    const std::pair<const char*, FrameSource> kinds[] = {
        {"color and alpha", ballMask(8, true, true)}, {"alpha only", ballMask(8, false, true)},
        {"white on black, solid alpha", ballMask(8, true, true, 1.0f)}, {"color, blank alpha", ballMask(8, true, false)}};
    std::string crop;
    for (const auto& kind : kinds) {
      auto node = host.createInstance(1280, 720, 17, plate);
      node->connect("Mask", kind.second);
      press(*node, "checkSize");
      std::string state = node->getString("cropState");
      if (!has(statusOf(*node), "Fits.")) std::fprintf(stderr, "%s: %s\n", kind.first, statusOf(*node).c_str());
      CHECK(has(statusOf(*node), "Fits. Frames 0-16 (17)"));
      state = state.substr(0, state.rfind(','));  // without the color flag
      if (crop.empty()) crop = state;
      CHECK(state == crop);
      node->setInt("viewMode", 1);
      const auto green = [](const Rendered& r, int px, int row) { return std::fabs(r.px(px, row)[0] - 0.4f) < 1e-4f && r.px(px, row)[1] == 1.0f; };
      CHECK(green(node->render(4), 512 + 16, 396));
      CHECK(!green(node->render(13), 512 + 32, 396));  // a clean frame stays clean
    }
  }
  {  // a picture with the mask in its alpha and clean frames at the end: the clean ones are not filled from its color
    auto node = host.createInstance(1280, 720, 17, scene(8, false));
    node->connect("Mask", scene(8, true));
    press(*node, "checkSize");
    int first = 0, last = 0, x = 0, y = 0, w = 0, h = 0, fromColor = -1;
    CHECK(std::sscanf(node->getString("cropState").c_str(), "%d,%d,%d,%d,%d,%d,%d", &first, &last, &x, &y, &w, &h, &fromColor) == 7);
    CHECK(fromColor == 0 && w < 600);
    // Its clean frames alone: a picture is no mask.
    node->setInt("firstFrame", 10);
    press(*node, "checkSize");
    CHECK(has(statusOf(*node), "its color is a picture"));
  }
  {  // a mask that moves on every frame arrives frame by frame: the crop holds its whole path, and no count is shown
    auto node = host.createInstance(1280, 720, 17, scene(-1, false));
    node->connect("Mask", ballMask(100, true, true));
    gRenders = 0;
    press(*node, "checkSize");
    CHECK(gRenders == 1);
    CHECK(has(statusOf(*node), "Fits. Frames 0-16 (17)") && !has(statusOf(*node), "mask on"));
    int first = 0, last = 0, x = 0, y = 0, w = 0, h = 0;
    CHECK(std::sscanf(node->getString("cropState").c_str(), "%d,%d,%d,%d,%d,%d", &first, &last, &x, &y, &w, &h) == 6);
    CHECK(x <= 512 - 30 - 134 && x + w >= 512 + 64 + 30 + 134);
  }
  {  // one shape on two frames and blank on the rest, as cvt1.05 got a keyframed B-Spline: refused
    auto node = host.createInstance(1280, 720, 17, scene(-1, false));
    node->connect("Mask", [](int f, int w, int h, std::vector<float>& px) { ballMask(f == 0 || f == 9 ? 100 : -1, true, true)(0, w, h, px); });
    press(*node, "checkSize");
    CHECK(has(statusOf(*node), "delivered the mask on only 2 of 17 frames"));
  }
  {  // a render that fails says so, and the next one works
    auto node = host.createInstance(640, 360, 9, scene(8, true));
    gFail = {3, 4};
    press(*node, "checkSize");
    CHECK(has(statusOf(*node), "could not render the range: the render failed"));
    gFail.clear();
    press(*node, "checkSize");
    CHECK(has(statusOf(*node), "Fits."));
  }
  {  // nothing drawn at all
    auto node = host.createInstance(640, 360, 9, scene(8, false));
    node->connect("Mask", ballMask(-1, true, true));
    press(*node, "checkSize");
    CHECK(has(statusOf(*node), "empty over the whole range"));
  }
  {  // too long for the crop, and it says how long this crop can go
    auto node = host.createInstance(1280, 720, 500, scene(500, true));
    press(*node, "checkSize");
    CHECK(has(statusOf(*node), "Too big.") && has(statusOf(*node), "This crop can do up to"));
  }
  {  // Stop Reading, and deleting a node that is still reading
    auto node = host.createInstance(1280, 720, 400, scene(8, true));
    node->press("checkSize");
    usleep(1500000);
    node->press("checkSize");
    CHECK(has(statusOf(*node), "Already reading"));
    node->press("stopReading");
    for (int i = 0; i < 40 && !has(statusOf(*node), "Stopped"); ++i) usleep(50000), node->pumpUi();
    CHECK(statusOf(*node) == "Stopped.");
    for (int i = 0; i < 40 && access((gNote + ".abort").c_str(), F_OK) != 0; ++i) usleep(50000);
    CHECK(access((gNote + ".abort").c_str(), F_OK) == 0);  // the host's render is ended too
    unlink(gNote.c_str());  // the render that was never made
    press(*node, "checkSize");  // and it can start again
    CHECK(has(statusOf(*node), "Fits."));
    node->press("checkSize");
    usleep(1500000);
  }
  if (processing) {
    auto node = host.createInstance(640, 512, 25, scene(16, true));
    node->setString("prompt", "A brick wall in soft light that slowly changes.");
    const auto t0 = std::chrono::steady_clock::now();
    press(*node, "process");
    std::string shown;
    while (std::chrono::steady_clock::now() - t0 < std::chrono::minutes(12)) {
      usleep(500000);
      node->pumpUi();
      const std::string s = statusOf(*node);
      if (s != shown) std::printf("status: %s\n", (shown = s).c_str()), std::fflush(stdout);
      if (has(s, "Made ") || has(s, "Failed") || has(s, "Cancelled") || has(s, "did not start")) break;
    }
    CHECK(has(shown, "Made shot_LTXInpaint_v001: 25 frames"));
    node->press("releaseMemory");
    sleep(3);
    std::printf("home: %s\n", home.c_str());
  }
  for (const auto& e : host.errors) std::fprintf(stderr, "host: %s\n", e.c_str()), ++failures;
  if (!processing) std::system(("rm -rf '" + home + "'").c_str());  // the folder mkdtemp made above
  if (failures == 0) std::puts("node: OK");
  return failures ? 1 : 0;
}
