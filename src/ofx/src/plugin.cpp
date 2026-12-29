// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at
// https://mozilla.org/MPL/2.0/.
//
// LTX Inpaint Video: an OFX effect for Fusion that fills a moving hole over a range of frames with the LTX
// in/outpainting IC-LoRA. Based on LTX Still Motion, LTX Inpaint Still and the CVT port of LTX Alpha Gen
// (see CVT_PORT.md).
//
// Process has Fusion render the range through this node and keeps the mask of each frame as it is drawn, works out
// the crop around them, and renders once more for the picture inside that crop. A thread of its own waits for that
// (see startReading and renderRange). Then it starts a job in its own process (worker/inpaint_job.py), which shows the
// progress window and adds the result to the comp as Loaders. The node itself always passes its picture through, so a comp never needs it
// to render.
//
// Facts about the Fusion host this relies on, tested with Alpha Gen: the Source clip's range is the whole
// media, so it is limited to the timeline's bounds; images are trimmed to their Domain of Definition, so
// everything is placed on the canvas; background setValue works; label params show their name, so read-only
// text is a disabled single-line field.
#include <dlfcn.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "cache_folder.h"
#include "half.h"
#include "job_size.h"
#include "log.h"
#include "marker.h"
#include "ofxsImageEffect.h"
#include "text_wrap.h"
#include "platform.h"
#include "process.h"
#include "roi.h"
#include "transport.h"
#include "user_config.h"

#ifndef LTXIV_VERSION
#define LTXIV_VERSION "0.0"
#endif
#ifndef LTXIV_VERSION_MAJOR
#define LTXIV_VERSION_MAJOR 1
#define LTXIV_VERSION_MINOR 0
#endif

namespace {

using namespace ltxag;

constexpr const char* kPluginId = "com.creativevideotips.ltx.inpaintvideo";
constexpr const char* kPluginLabel = "LTX Inpaint Video";
constexpr const char* kPluginGroup = "Creative Video Tips";
constexpr const char* kMaskClip = "Mask";
constexpr const char* kWebsiteUrl = "https://creativevideotips.com";
// cvt1.14: its own Setup, as LTX Inpaint Still's (same pages, helper and pinned models)
constexpr const char* kModelPageUrl = "https://huggingface.co/Lightricks/LTX-2.5";
constexpr const char* kLoraPageUrl = "https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting";
constexpr const char* kTokenPageUrl = "https://huggingface.co/settings/tokens";
constexpr double kMemoryNeedGB = 54.0;  // the model's 42 and 12 to spare, as worker/ltxiv_worker/memory.py
constexpr long kRenderQuietSeconds = 300;  // no frame for this long ends a reading; a heavy comp can take minutes for one
constexpr double kReadingFloorGB = 16.0;  // reading frames fills Fusion's cache: below this it stops
constexpr int kMaxSeed = 1000000;
constexpr int kMaxLongSide = 6000;  // the LTX decoder refuses 6K and above
constexpr size_t kPromptColumns = 48;  // Prompt and Status: about what the Inspector's box shows at its usual width

const char* const kViewNames[] = {"Picture", "Crop and Mask"};
const char* const kColorIds[] = {"as_is", "acescg", "srgb_linear"};  // as worker/ltxiv_worker/hdr.py
const char* const kColorNames[] = {"Rec.709", "ACEScg", "Linear sRGB"};
const char* const kWorkSizeNames[] = {"Full", "Half"};  // cvt1.15

constexpr const char* kPProcess = "process";
constexpr const char* kPCheck = "checkSize";
constexpr const char* kPStopReading = "stopReading";
constexpr const char* kPStatus = "status";
constexpr const char* kPFirst = "firstFrame";
constexpr const char* kPFirstHere = "firstFromCurrent";
constexpr const char* kPLast = "lastFrame";
constexpr const char* kPLastHere = "lastFromCurrent";
constexpr const char* kPGrow = "maskGrow";
constexpr const char* kPGrowFrames = "maskGrowFrames";
constexpr const char* kPMargin = "cropMargin";
constexpr const char* kPColor = "inputColor";
constexpr const char* kPWorkSize = "workSize";  // cvt1.15
constexpr const char* kPPrompt = "prompt";
constexpr const char* kPSeed = "seed";
constexpr const char* kPView = "viewMode";
constexpr const char* kPFolder = "outputFolder";
constexpr const char* kPChooseFolder = "chooseOutputFolder";
constexpr const char* kPOpenFolder = "openOutputFolder";
constexpr const char* kPName = "prefix";
constexpr const char* kPRelease = "releaseMemory";
constexpr const char* kPSetupStatus = "setupStatus";
constexpr const char* kPShowSetup = "showSetup";  // cvt1.14: the download controls, from LTX Inpaint Still
constexpr const char* kPModelPage = "openModelPage";
constexpr const char* kPLoraPage = "openLoraPage";
constexpr const char* kPTokenPage = "openTokenPage";
constexpr const char* kPToken = "hfToken";
constexpr const char* kPDownload = "download";
constexpr const char* kPExistingDir = "existingModels";
constexpr const char* kPLinkExisting = "linkExisting";
constexpr const char* kPChooseExisting = "chooseExistingModels";
constexpr const char* kPViewLicence = "viewLicence";
constexpr const char* kPAccept = "acceptLicence";
constexpr const char* kPInputs = "inputsInfo";
constexpr const char* kPModelDir = "modelDir";
constexpr const char* kPChooseModel = "chooseModelFolder";
constexpr const char* kPCacheDir = "cacheDir";
constexpr const char* kPChooseCache = "chooseCacheFolder";
constexpr const char* kPCollectLogs = "collectLogs";
constexpr const char* kPVersion = "versionInfo";
constexpr const char* kPCredits = "credits";
constexpr const char* kPWebsite = "openWebsite";
constexpr const char* kPNodeId = "nodeId";
constexpr const char* kPCrop = "cropState";
constexpr const char* kPRead = "readToken";

std::string resourcesDir() {
  Dl_info info{};
  if (!dladdr(reinterpret_cast<void*>(&resourcesDir), &info) || !info.dli_fname) return "";
  std::string p = info.dli_fname;  // .../Contents/MacOS/LTXInpaintVideo.ofx
  p = p.substr(0, p.rfind('/'));
  p = p.substr(0, p.rfind('/'));
  return p + "/Resources";
}

std::string homeDir() {
  const char* h = std::getenv("HOME");
  return h ? h : "/tmp";
}

std::string cacheRoot() { return homeDir() + "/.cache/ltx-inpaint-video"; }

std::string cacheFolderSetting();  // below, once the settings can be read

std::string randomId() {
  std::random_device rd;
  char b[9];
  std::snprintf(b, sizeof b, "%08x", rd());
  return b;
}

std::string jsonStr(const std::string& s) {
  std::string o = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (static_cast<unsigned char>(c) < 0x20) {  // a typed prompt can hold these, and raw they aren't valid JSON
      char escaped[8];
      std::snprintf(escaped, sizeof escaped, "\\u%04x", static_cast<unsigned>(c));
      o += escaped;
      continue;
    }
    o += c;
  }
  return o + "\"";
}

// Value of "key" in a status file written by Python's json.dump.
std::string jsonField(const std::string& j, const std::string& key) {
  const std::string k = "\"" + key + "\": ";
  const auto p = j.find(k);
  if (p == std::string::npos) return "";
  const size_t b = p + k.size();
  if (b < j.size() && j[b] == '"') return j.substr(b + 1, j.find('"', b + 1) - b - 1);
  const auto e = j.find_first_of(",}", b);
  return j.substr(b, e - b);
}

std::string readFile(const std::string& path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// A setting from this effect's config, else LTX Inpaint Still's, else Alpha Gen's: the three share the models and
// the runtime, so a Mac set up by either of them is ready here (cvt1.14: Inpaint Still's config too).
std::string sharedSetting(const std::string& key) {
  const UserConfig own = loadUserConfig();
  if (own.count(key)) return own.at(key);
  for (const char* other : {"/.config/ltx-inpaint-still/config.conf", "/.config/ltx-alphagen/config.conf"}) {
    std::ifstream in(homeDir() + other);
    std::string line;
    while (std::getline(in, line))
      if (line.rfind(key + "=", 0) == 0) return line.substr(key.size() + 1);
  }
  return "";
}

// cvt1.14: Setup's helper runs with Apple's python3, which comes with the Command Line Tools (from Inpaint Still).
bool appleToolsInstalled() {
  if (std::getenv("LTXAG_TEST_NO_APPLE_TOOLS")) return false;
  std::vector<std::string> roots = {"/Library/Developer/CommandLineTools",
                                    "/Applications/Xcode.app/Contents/Developer"};
  for (const char* selected : {"/var/select/developer_dir", "/var/db/xcode_select_link"}) {
    char link[1024];
    const ssize_t n = readlink(selected, link, sizeof(link));
    if (n > 0) roots.emplace_back(link, size_t(n));
  }
  for (const auto& root : roots)
    if (access((root + "/usr/bin/python3").c_str(), X_OK) == 0) return true;
  return false;
}

std::string trimSlashes(std::string p) {
  while (p.size() > 1 && p.back() == '/') p.pop_back();
  return p;
}

std::string timeStr(const char* fmt) {
  std::time_t t = std::time(nullptr);
  std::tm tm{};
  localtime_r(&t, &tm);
  char b[32];
  std::strftime(b, sizeof b, fmt, &tm);
  return b;
}

uint64_t fnv(const std::string& s) {
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ULL;
  return h;
}

std::string licencePath() { return resourcesDir() + "/licence.txt"; }

std::string licenceHash() {
  char b[17];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(fnv(readFile(licencePath()))));
  return b;
}

// Per user. Someone with LTX Alpha Gen already has the models and the runtime: it uses those.
std::string modelFolderSetting() {
  const std::string shared = sharedSetting("model_dir");
  // A folder that was set up and has since been deleted is left over in the settings, not a choice. A
  // folder on a drive that's away may come back, and one typed in but not made yet is made by Setup.
  struct stat st {};
  const bool leftOver = !shared.empty() && !sharedSetting("models_ready").empty() && stat(shared.c_str(), &st) != 0 &&
                        !volumeIsMissing(shared);
  return shared.empty() || leftOver ? homeDir() + "/LTX-2.5" : shared;
}

struct SetupState {
  bool licenceAccepted = false;
  bool modelsReady = false;
  bool ready() const { return licenceAccepted && modelsReady; }
};

// The licence is the same one Alpha Gen and Inpaint Still show, so accepting it there counts here. This effect's
// Setup (cvt1.14), like Inpaint Still's, installs every model this uses.
SetupState setupState() {
  SetupState s;
  s.licenceAccepted = !sharedSetting("licence_accepted").empty() && sharedSetting("licence_hash") == licenceHash();
  const std::string dir = modelFolderSetting();
  const std::string python = sharedSetting("ltx_python");
  struct stat st {};
  s.modelsReady = !python.empty() && stat(python.c_str(), &st) == 0;
  for (const char* file : {"/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
                           "/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
                           "/vae/ltx-2.5-video-vae-bf16.safetensors",
                           "/vae/ltx-2.5-audio-vae-bf16.safetensors",
                           "/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
                           "/loras/ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors"})
    s.modelsReady = s.modelsReady && stat((dir + file).c_str(), &st) == 0;
  return s;
}

// Per user, like the model folder.
std::string cacheFolderSetting() {
  const UserConfig own = loadUserConfig();
  const auto found = own.find("video_cache_dir");
  if (found != own.end() && !found->second.empty()) return found->second;
  return defaultCacheFolder(sharedSetting("cache_dir"), cacheRoot());
}

bool containsNoCase(std::string s, const char* what) {
  for (auto& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s.find(what) != std::string::npos;
}

bool hostIsResolve() {
  const auto* d = OFX::getImageEffectHostDescription();
  return d && (containsNoCase(d->hostName, "resolve") || containsNoCase(d->hostLabel, "resolve"));
}

int componentsOf(const OFX::Image& img) {
  switch (img.getPixelComponents()) {
    case OFX::ePixelComponentRGBA: return 4;
    case OFX::ePixelComponentRGB: return 3;
    case OFX::ePixelComponentAlpha: return 1;
    default: return 0;
  }
}

struct Canvas {
  int x = 0, y = 0, w = 0, h = 0;  // OFX pixel coordinates, bottom-left origin
  bool valid() const { return w > 0 && h > 0; }
};

// What the host delivered for the mask over a range, for the log and for a mask with a blank alpha.
struct MaskStats {
  int frames = 0, comps = 0;
  OfxRectI bounds{0, 0, 0, 0};
  float low[4] = {1e9f, 1e9f, 1e9f, 1e9f}, high[4] = {-1e9f, -1e9f, -1e9f, -1e9f};
  bool plain = true;  // black and white, or red only: a mask and not a picture

  void add(const OFX::Image& img, int x0, int x1, int y0, int y1) {
    ++frames, comps = componentsOf(img), bounds = img.getBounds();
    for (int y = y0; y < y1; ++y) {
      const auto* p = static_cast<const float*>(img.getPixelAddress(x0, y));
      for (int x = x0; x < x1; ++x, p += comps) {
        for (int c = 0; c < comps; ++c) low[c] = std::min(low[c], p[c]), high[c] = std::max(high[c], p[c]);
        if (comps >= 3 && plain) {
          const bool grey = std::fabs(p[0] - p[1]) < 1e-3f && std::fabs(p[1] - p[2]) < 1e-3f;
          plain = grey || (std::fabs(p[1]) < 1e-3f && std::fabs(p[2]) < 1e-3f);
        }
      }
    }
  }
  // Something is drawn in the color while the alpha is blank in every frame.
  bool blankAlpha() const {
    return comps == 4 && high[3] <= ltxiv::kMaskThreshold && std::max({high[0], high[1], high[2]}) > ltxiv::kMaskThreshold;
  }
  void add(const MaskStats& o) {
    if (!o.frames) return;
    frames += o.frames, comps = o.comps, bounds = o.bounds, plain = plain && o.plain;
    for (int c = 0; c < 4; ++c) low[c] = std::min(low[c], o.low[c]), high[c] = std::max(high[c], o.high[c]);
  }
  std::string text() const {
    char b[240];
    int n = std::snprintf(b, sizeof b, "%d frames, %d channels, %d,%d to %d,%d", frames, comps, bounds.x1, bounds.y1, bounds.x2, bounds.y2);
    for (int c = 0; c < comps && low[c] <= high[c]; ++c)
      n += std::snprintf(b + n, sizeof b - size_t(n), ", %c %.3g to %.3g", comps == 1 ? 'A' : "RGBA"[c], low[c], high[c]);
    return b;
  }
};

// The mask of one frame on the canvas, as 0 and 1, rows top-down. `alphaOnly` is for a mask in the picture's
// own alpha. A mask picture says it in its alpha, or in its red channel when the alpha is solid (white on
// black). Solid alpha over less than the canvas is a mask trimmed to what it covers. `fromColor` is for a mask
// whose alpha is blank over the whole range. Never decided per frame: a mask picture with a clean frame, where
// only its alpha is blank, would fill that whole frame.
void maskOnCanvas(const OFX::Image& img, const Canvas& c, bool alphaOnly, bool fromColor, std::vector<uint8_t>& out,
                  MaskStats* stats = nullptr) {
  out.assign(size_t(c.w) * c.h, 0);
  const OfxRectI b = img.getBounds();
  const int comps = componentsOf(img);
  const int x0 = std::max(b.x1, c.x), x1 = std::min(b.x2, c.x + c.w);
  const int y0 = std::max(b.y1, c.y), y1 = std::min(b.y2, c.y + c.h);
  if (x0 >= x1 || y0 >= y1 || comps == 0 || (alphaOnly && comps != 4)) return;
  if (stats) stats->add(img, x0, x1, y0, y1);
  if (fromColor && comps == 4) {
    for (int y = y0; y < y1; ++y) {
      const auto* p = static_cast<const float*>(img.getPixelAddress(x0, y));
      uint8_t* q = out.data() + size_t(c.y + c.h - 1 - y) * c.w + (x0 - c.x);
      for (int x = x0; x < x1; ++x, p += 4, ++q) *q = std::max({p[0], p[1], p[2]}) > ltxiv::kMaskThreshold ? 1 : 0;
    }
    return;
  }
  int channel = comps == 4 ? 3 : 0;
  if (comps == 4) {
    float lowAlpha = 1e9f, highRed = -1e9f;
    for (int y = y0; y < y1; ++y) {
      const auto* p = static_cast<const float*>(img.getPixelAddress(x0, y));
      for (int x = x0; x < x1; ++x, p += 4) lowAlpha = std::min(lowAlpha, p[3]), highRed = std::max(highRed, p[0]);
    }
    const bool whole = x0 == c.x && x1 == c.x + c.w && y0 == c.y && y1 == c.y + c.h;
    if (lowAlpha > 0.99f) {
      if (alphaOnly) {
        if (whole) return;  // an ordinary picture: its alpha is no mask
      } else if (whole || highRed > ltxiv::kMaskThreshold) {
        channel = 0;
      }
    }
  }
  for (int y = y0; y < y1; ++y) {
    const auto* p = static_cast<const float*>(img.getPixelAddress(x0, y)) + channel;
    uint8_t* q = out.data() + size_t(c.y + c.h - 1 - y) * c.w + (x0 - c.x);
    for (int x = x0; x < x1; ++x, p += comps, ++q) *q = *p > ltxiv::kMaskThreshold ? 1 : 0;
  }
}

// One frame's mask, kept only where it is white: a long HD range would take gigabytes otherwise.
struct FrameMask {
  RoiBounds box;  // in canvas rows and columns, top-down
  std::vector<uint8_t> px;
};

// What Check Size worked out, saved with the comp for the Crop and Mask view. Crop in OFX pixel coordinates.
struct CropState {
  int first = 0, last = -1, x = 0, y = 0, w = 0, h = 0;
  int fromColor = 0;  // the mask is in its color, with a blank alpha (cvt1.02)
  bool valid() const { return w > 0 && h > 0 && last >= first; }
};

std::string formatCrop(const CropState& c) {
  char b[120];
  std::snprintf(b, sizeof b, "%d,%d,%d,%d,%d,%d,%d", c.first, c.last, c.x, c.y, c.w, c.h, c.fromColor);
  return b;
}

CropState parseCrop(const std::string& s) {
  CropState c;
  if (std::sscanf(s.c_str(), "%d,%d,%d,%d,%d,%d,%d", &c.first, &c.last, &c.x, &c.y, &c.w, &c.h, &c.fromColor) < 6) return CropState{};
  return c;
}

// One reading of the range, on its own thread. Shared, because the thread can outlive the node: the host may
// never answer, and deleting the node must not wait for that.
struct Reading {
  std::atomic<bool> cancel{false};  // Stop Reading
  std::atomic<bool> gone{false};    // the node is being deleted: touch nothing of it
  std::atomic<bool> done{false};
  std::atomic<long> answered{0};    // when the host last answered, in seconds
};

long nowSeconds() {
  return long(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

// What Process needs from the node's controls, taken in the button press.
struct Options {
  int grow = 0, growFrames = 0, margin = 0, seed = 0, color = 0;
  bool ownAlpha = true;
  bool half = false;  // cvt1.15: Work Size Half
  std::string prompt, folder, name, node, python;
};

struct Plan {
  int first = 0, count = 0;
  Canvas canvas;
  RoiBox box{};  // in the canvas, top-down
  std::vector<FrameMask> masks;
  double load = 0.0;
  bool half = false;  // cvt1.15: made at half the crop's size
  int masked = 0;  // frames with any mask
  bool fromColor = false;
  CropState crop() const {
    return {first, first + count - 1, canvas.x + box.x, canvas.y + canvas.h - box.y - box.h, box.w, box.h,
            fromColor ? 1 : 0};
  }
};

std::atomic<unsigned> gJobSeq{0};

// The frames of one reading, collected while Fusion renders the range through the node. Fetching them from a
// thread of our own, as cvt1.00 to cvt1.06 did, gave blank and wrong shapes for a keyframed B-Spline (2026-12-11).
struct Capture {
  int first = 0, count = 0;
  bool ownAlpha = true, pictures = false;  // pictures: the second pass, the crop of every frame
  Canvas canvas;                           // pictures only
  RoiBox box{};
  std::atomic<bool> stop{false};
  std::atomic<long> answered{0};
  std::mutex m;  // everything below
  struct Frame {
    bool there = false;
    Canvas canvas;
    FrameMask mask, color;       // the mask as delivered, and as its color would give it
    std::vector<uint16_t> half;  // the picture's crop, RGB, top-down
  };
  std::vector<Frame> frames;
  int have = 0, skipped = 0;
  int maskW = 0, maskH = 0;
  MaskStats stats;
  std::string problem;
};

// By token, not by node: the host may render on a copy of the node.
std::mutex gCaptureMutex;
std::map<std::string, std::shared_ptr<Capture>> gCaptures;
std::atomic<int> gCapturing{0};

FrameMask packMask(const std::vector<uint8_t>& full, const Canvas& cv) {
  FrameMask fm;
  for (int y = 0; y < cv.h; ++y)
    for (int x = 0; x < cv.w; ++x)
      if (full[size_t(y) * cv.w + x]) fm.box.include(x, y);
  if (!fm.box.any()) return fm;
  const int bw = fm.box.x1 - fm.box.x0 + 1;
  for (int y = fm.box.y0; y <= fm.box.y1; ++y) {
    const uint8_t* row = full.data() + size_t(y) * cv.w + fm.box.x0;
    fm.px.insert(fm.px.end(), row, row + bw);
  }
  return fm;
}
std::atomic<int> gDrawing{0};  // renders of any of these nodes going on right now

class InpaintVideoEffect : public OFX::ImageEffect {
 public:
  explicit InpaintVideoEffect(OfxImageEffectHandle handle) : ImageEffect(handle) {
    src_ = fetchClip(kOfxImageEffectSimpleSourceClipName);
    mask_ = fetchClip(kMaskClip);
    dst_ = fetchClip(kOfxImageEffectOutputClipName);
    status_ = fetchStringParam(kPStatus);
    first_ = fetchIntParam(kPFirst);
    last_ = fetchIntParam(kPLast);
    grow_ = fetchIntParam(kPGrow);
    growFrames_ = fetchIntParam(kPGrowFrames);
    margin_ = fetchIntParam(kPMargin);
    color_ = fetchChoiceParam(kPColor);
    workSize_ = fetchChoiceParam(kPWorkSize);
    prompt_ = fetchStringParam(kPPrompt);
    seed_ = fetchIntParam(kPSeed);
    view_ = fetchChoiceParam(kPView);
    folder_ = fetchStringParam(kPFolder);
    name_ = fetchStringParam(kPName);
    modelDir_ = fetchStringParam(kPModelDir);
    cacheDir_ = fetchStringParam(kPCacheDir);
    accept_ = fetchBooleanParam(kPAccept);
    setupStatus_ = fetchStringParam(kPSetupStatus);
    showSetup_ = fetchBooleanParam(kPShowSetup);  // cvt1.14
    token_ = fetchStringParam(kPToken);
    existingDir_ = fetchStringParam(kPExistingDir);
    linkExisting_ = fetchBooleanParam(kPLinkExisting);
    nodeIdParam_ = fetchStringParam(kPNodeId);
    crop_ = fetchStringParam(kPCrop);
    read_ = fetchStringParam(kPRead);
    try {
      nodeIdParam_->getValue(nodeId_);
      if (nodeId_.empty()) {
        nodeId_ = randomId();  // saved with the comp; copies of a node share it
        nodeIdParam_->setValue(nodeId_);
      }
      LogScope scope(nodeId_);
      LOGI("createInstance %p", static_cast<void*>(this));
      modelDir_->setValue(modelFolderSetting());
      cacheDir_->setValue(cacheFolderSetting());
      accept_->setValue(setupState().licenceAccepted);
      refreshSetupUi();
    } catch (const std::exception& e) {
      LOGE("createInstance FAILED: %s", e.what());
    }
  }

  ~InpaintVideoEffect() override {
    stopFlag_ = true;
    if (watcher_.joinable()) watcher_.join();
    if (reading_) {
      reading_->cancel = reading_->gone = true;
      for (int i = 0; i < 30 && !reading_->done; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (reading_->done) reader_.join();
      else reader_.detach();  // stuck in the host: waiting here would freeze it
    }
    stopChoosingFolder();
    stopSetupWatcher();  // cvt1.14
  }

  void getClipPreferences(OFX::ClipPreferencesSetter& prefs) override {
    prefs.setClipComponents(*dst_, OFX::ePixelComponentRGBA);
  }

  void changedParam(const OFX::InstanceChangedArgs& args, const std::string& name) override {
    if (args.reason != OFX::eChangeUserEdit || inChangedParam_) return;
    struct Guard {
      bool& b;
      explicit Guard(bool& b) : b(b) { b = true; }
      ~Guard() { b = false; }
    } guard(inChangedParam_);
    // The saved id is the one a script finds the node by, and Fusion can make a second instance that
    // changes it while this one lives on. So it is read fresh, never trusted from createInstance.
    try {
      std::string saved;
      nodeIdParam_->getValue(saved);
      if (!saved.empty()) nodeId_ = saved;
    } catch (const std::exception&) {
    }
    LogScope scope(nodeId_);
    LOGI("changedParam %s time=%g", name.c_str(), args.time);
    const bool job = name == kPProcess || name == kPCheck;
    try {
      if (name == kPProcess) {
        process();
      } else if (name == kPCheck) {
        checkSize();
      } else if (name == kPStopReading) {
        if (reading_ && !reading_->done) reading_->cancel = true;
        else setText(status_, "Nothing is being read.");
      } else if (name == kPFirstHere) {
        first_->setValue(int(std::lround(args.time)));
      } else if (name == kPLastHere) {
        last_->setValue(int(std::lround(args.time)));
      } else if (name == kPPrompt) {
        // OpenFX has no word-wrap setting, so the text itself gets line breaks to fit the box.
        std::string text;
        prompt_->getValue(text);
        const std::string wrapped = wrapText(text, kPromptColumns);
        if (wrapped != text) prompt_->setValue(wrapped);
      } else if (name == kPChooseFolder) {
        chooseFolder(folder_, "Choose the folder for takes", "");
      } else if (name == kPChooseModel) {
        chooseFolder(modelDir_, "Choose the folder for the LTX-2.5 models", "model_dir");
      } else if (name == kPChooseCache) {
        chooseFolder(cacheDir_, "Choose the cache folder", "video_cache_dir");
      } else if (name == kPOpenFolder) {
        openOutputFolder();
      } else if (name == kPRelease) {
        releaseMemory();
      } else if (name == kPWebsite) {
        std::string err;
        launchDetached({"/usr/bin/open", kWebsiteUrl}, cleanEnvironment(), err);
      } else if (name == kPViewLicence) {
        std::string err;
        if (!showTextFile("LTX-2.x Licence", licencePath(), cleanEnvironment(), err)) showError("Could not show the licence: " + err);
      } else if (name == kPAccept) {
        bool accepted = false;
        accept_->getValue(accepted);
        UserConfig cfg = loadUserConfig();
        cfg["licence_accepted"] = accepted ? timeStr("%Y-%m-%d") : "";
        cfg["licence_hash"] = accepted ? licenceHash() : "";
        saveUserConfig(cfg);
        LOGI("licence %s", accepted ? "accepted" : "withdrawn");
        refreshSetupUi();
      } else if (name == kPCollectLogs) {
        collectLogs();
      } else if (name == kPShowSetup) {  // cvt1.14: the download controls, as in LTX Inpaint Still
        refreshSetupUi();
      } else if (name == kPModelPage) {
        openPage(kModelPageUrl);
      } else if (name == kPLoraPage) {
        openPage(kLoraPageUrl);
      } else if (name == kPTokenPage) {
        openPage(kTokenPageUrl);
      } else if (name == kPDownload) {
        download();
      } else if (name == kPChooseExisting) {
        chooseFolder(existingDir_, "Choose a folder that has the model files", "");
      } else if (name == kPModelDir || name == kPCacheDir) {
        std::string dir;
        (name == kPModelDir ? modelDir_ : cacheDir_)->getValue(dir);
        UserConfig cfg = loadUserConfig();
        cfg[name == kPModelDir ? "model_dir" : "video_cache_dir"] = dir;
        saveUserConfig(cfg);
        refreshSetupUi();
      }
    } catch (const std::exception& e) {
      LOGE("changedParam %s FAILED: %s", name.c_str(), e.what());
      if (job) showError(std::string("Could not read the range (") + e.what() + "): see the log.");
      throw;
    }
  }

  void render(const OFX::RenderArguments& args) override {
    struct Drawing {
      Drawing() { ++gDrawing; }
      ~Drawing() { --gDrawing; }
    } drawing;
    LogScope scope(nodeId_);
    std::unique_ptr<OFX::Image> out(dst_->fetchImage(args.time));
    if (!out) OFX::throwSuiteStatusException(kOfxStatFailed);
    if (onEditOrColorPage()) {  // the effect cannot be hidden there
      drawCaption(*out, args, "USE FUSION PAGE");
      return;
    }
    drawPicture(*out, args, showingCrop(args.time));
    if (gCapturing > 0) capture(args);
  }

  // The host must be told when a render reads other frames than its own: Mask Grow's frames either side.
  void getFramesNeeded(const OFX::FramesNeededArguments& args, OFX::FramesNeededSetter& frames) override {
    OfxRangeD range;
    range.min = range.max = args.time;
    OfxRangeD wide = range;
    if (showingCrop(args.time)) {
      int reach = 0;
      growFrames_->getValue(reach);
      wide.min -= reach, wide.max += reach;
    }
    const bool own = !mask_->isConnected();
    frames.setFramesNeeded(*src_, own ? wide : range);
    frames.setFramesNeeded(*mask_, wide);
  }

 private:
  bool showingCrop(double time) {
    int view = 0;
    view_->getValueAtTime(time, view);
    return view == 1;
  }

  // The picture as it is. With Crop and Mask: green where the model fills, as it will see it, and dark
  // outside the crop of the last Check Size or Process.
  void drawPicture(OFX::Image& out, const OFX::RenderArguments& args, bool overlay) {
    std::unique_ptr<OFX::Image> src(src_->isConnected() ? src_->fetchImage(args.time) : nullptr);
    const OfxRectI b = out.getBounds();
    const OfxRectI& win = args.renderWindow;
    const int comps = componentsOf(out);
    const int srcComps = src ? componentsOf(*src) : 0;
    const OfxRectI sb = src ? src->getBounds() : OfxRectI{0, 0, 0, 0};
    const Canvas cv{b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1};
    std::vector<uint8_t> hole;
    CropState crop;
    const int now = int(std::lround(args.time));
    if (overlay) {
      std::string state;
      crop_->getValue(state);
      crop = parseCrop(state);
      int grow = 0, reach = 0;
      grow_->getValue(grow);
      growFrames_->getValue(reach);
      hole.assign(size_t(cv.w) * cv.h, 0);
      const bool own = !mask_->isConnected();
      std::vector<uint8_t> one;
      for (int f = now - reach; f <= now + reach; ++f) {
        if (crop.valid() && (now < crop.first || now > crop.last || f < crop.first || f > crop.last)) continue;
        std::unique_ptr<OFX::Image> img;
        try {
          img.reset((own ? src_ : mask_)->fetchImage(double(f)));
        } catch (const std::exception&) {  // before the first frame or after the last
        }
        if (!img) continue;
        maskOnCanvas(*img, cv, own, !own && crop.fromColor != 0, one);
        for (size_t i = 0; i < hole.size(); ++i) hole[i] |= one[i];
      }
      // With a proxy on, the viewer asks for a smaller picture; the crop and the growth are in full-size pixels.
      const double sx = args.renderScale.x > 0 ? args.renderScale.x : 1.0, sy = args.renderScale.y > 0 ? args.renderScale.y : 1.0;
      ltxiv::growMask(hole, cv.w, cv.h, int(std::lround((grow + ltxiv::kHoleMargin) * sx)));
      crop.x = int(std::lround(crop.x * sx)), crop.w = int(std::lround(crop.w * sx));
      crop.y = int(std::lround(crop.y * sy)), crop.h = int(std::lround(crop.h * sy));
    }
    for (int y = std::max(win.y1, b.y1); y < std::min(win.y2, b.y2); ++y) {
      auto* px = static_cast<float*>(out.getPixelAddress(std::max(win.x1, b.x1), y));
      for (int x = std::max(win.x1, b.x1); x < std::min(win.x2, b.x2); ++x, px += comps) {
        const bool inside = srcComps >= 3 && x >= sb.x1 && x < sb.x2 && y >= sb.y1 && y < sb.y2;
        const auto* p = inside ? static_cast<const float*>(src->getPixelAddress(x, y)) : nullptr;
        for (int c = 0; c < std::min(comps, 3); ++c) px[c] = p ? p[c] : 0.0f;
        if (comps == 4) px[3] = p ? (srcComps == 4 ? p[3] : 1.0f) : 0.0f;
        if (!overlay) continue;
        const bool fill = hole[size_t(b.y2 - 1 - y) * cv.w + (x - b.x1)] != 0;
        const bool kept = !crop.valid() || (now >= crop.first && now <= crop.last && x >= crop.x && x < crop.x + crop.w &&
                                            y >= crop.y && y < crop.y + crop.h);
        static const float green[3] = {0.4f, 1.0f, 0.0f};
        for (int c = 0; c < std::min(comps, 3); ++c) px[c] = (fill ? green[c] : px[c]) * (kept ? 1.0f : 0.3f);
        if (comps == 4) px[3] = 1.0f;
      }
    }
  }

  // Ends the resident worker now rather than after its idle time, so another tool such as LTX Alpha
  // Gen has the memory. The worker can be shared with other nodes and comps, so it goes only when idle.
  void releaseMemory() {
    const std::string socket = cacheRoot() + "/run/worker.sock";
    const std::string info = readFile(socket + ".json");
    const std::string pidText = jsonField(info, "pid");
    const pid_t pid = pid_t(std::atoi(pidText.c_str()));
    if (pid <= 0 || kill(pid, 0) != 0 || !containsNoCase(processName(unsigned(pid)), "python")) {
      setText(status_, "The model is not loaded: nothing to release.");
      return;
    }
    const std::string state = jsonField(info, "state");
    if (state != "ready") {
      setText(status_, "The model is in use by a job: wait for it to finish, or press Cancel in its window.");
      return;
    }
    const double held = std::atof(jsonField(info, "vram_gb").c_str());
    kill(pid, SIGTERM);
    for (int i = 0; i < 30 && kill(pid, 0) == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (kill(pid, 0) == 0) kill(pid, SIGKILL);
    unlink((socket + ".json").c_str());
    unlink(socket.c_str());
    char text[120];
    std::snprintf(text, sizeof text, "Released the model's memory (about %.0f GB). The next Process loads it again.", held);
    LOGI("%s", text);
    setText(status_, text);
  }

  // Makes the folder takes will go in and shows it, so the location can be checked before a job. In its own
  // process: it asks the host where a path map points, which the host can't answer inside this button press.
  void openOutputFolder() {
    std::string folder, err;
    folder_->getValue(folder);
    const std::string python = sharedSetting("ltx_python");
    struct stat st {};
    if (python.empty() || stat(python.c_str(), &st) != 0) return showError("The LTX runtime was not found: see the Setup section.");
    if (!launchDetached({python, "-I", "-B", resourcesDir() + "/worker/inpaint_open_folder.py",
                         hostIsResolve() ? "resolve" : "fusion", nodeId_, folder},
                        cleanEnvironment(), err))
      showError("Could not open the output folder: " + err);
  }

  bool onEditOrColorPage() {
    if (!hostIsResolve()) return false;
    try {
      const OfxRangeD r = dst_->getFrameRange();
      return r.max >= r.min;
    } catch (const std::exception&) {
      return false;
    }
  }

  void drawCaption(OFX::Image& out, const OFX::RenderArguments& args, const std::string& caption) {
    const OfxRectI b = out.getBounds();
    const int w = b.x2 - b.x1, h = b.y2 - b.y1;
    std::vector<float> text;
    text.assign(size_t(w) * h, 0.0f);
    drawMarker(text, w, h, caption);
    const OfxRectI& win = args.renderWindow;
    const int comps = componentsOf(out);
    for (int y = std::max(win.y1, b.y1); y < std::min(win.y2, b.y2); ++y) {
      auto* px = static_cast<float*>(out.getPixelAddress(std::max(win.x1, b.x1), y));
      const int row = h - 1 - (y - b.y1);
      for (int x = std::max(win.x1, b.x1); x < std::min(win.x2, b.x2); ++x, px += comps) {
        const float v = text[size_t(row) * w + (x - b.x1)];
        for (int c = 0; c < std::min(comps, 3); ++c) px[c] = v;
        if (comps == 4) px[3] = 1.0f;
      }
    }
  }

  void setText(OFX::StringParam* p, const std::string& text) {
    // Status is a tall box, and Fusion doesn't wrap the text in one.
    const std::string v = p == status_ ? wrapText(text, kPromptColumns) : text;
    try {
      std::string cur;
      p->getValue(cur);
      if (cur != v) p->setValue(v);
    } catch (const std::exception& e) {
      LOGW("setValue FAILED: %s", e.what());
    }
  }

  void showError(const std::string& msg) {
    LOGW("shown to the user: %s", msg.c_str());
    setText(status_, msg);
    if (std::getenv("LTXIV_TEST")) return;  // the tests read Status
    // A window of its own: the Status field alone was missed, and the host's sendMessage showed
    // nothing. The text goes as an argument, so a path in it can't be read as a script.
    std::string err;
    if (!launchDetached({"/usr/bin/osascript", "-e", "on run argv", "-e",
                         "display dialog (item 1 of argv) with title \"LTX Inpaint Video\" buttons {\"OK\"} "
                         "default button \"OK\" with icon caution",
                         "-e", "end run", msg},
                        cleanEnvironment(), err))
      LOGW("could not show the message: %s", err.c_str());
  }

  // Memory the worker can use: what is free, plus what a resident worker of ours already holds.
  double workerHeldGB(const std::string& socket) {
    const std::string pid = jsonField(readFile(socket + ".json"), "pid");
    if (pid.empty() || kill(std::atoi(pid.c_str()), 0) != 0) return 0.0;
    return std::atof(jsonField(readFile(socket + ".json"), "vram_gb").c_str());
  }

  // The Mac's own folder picker. Fusion's browse control for a folder field only picks files. It runs on its
  // own thread so the host keeps drawing while the window is open, and Cancel changes nothing.
  void chooseFolder(OFX::StringParam* field, const char* prompt, const char* configKey) {
    if (browsing_.exchange(true)) return;
    if (browseThread_.joinable()) browseThread_.join();
    std::string start;
    field->getValue(start);
    struct stat st {};
    if (start.empty() || start[0] != '/' || stat(start.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) start = homeDir();
    const std::string node = nodeId_, title = prompt, key = configKey;
    browseThread_ = std::thread([this, field, node, title, start, key] {
      LogScope scope(node);
      auto proc = std::make_shared<WorkerProcess>();
      {
        std::lock_guard<std::mutex> lock(browseMutex_);
        browseProc_ = proc;
      }
      std::string err;
      std::vector<std::string> lines;
      if (proc->start({"/usr/bin/osascript", "-e", "on run argv", "-e", "activate", "-e",
                       "return POSIX path of (choose folder with prompt (item 1 of argv) default location "
                       "(POSIX file (item 2 of argv) as alias))",
                       "-e", "end run", title, start},
                      cleanEnvironment(), err)) {
        while (proc->readLines(200, lines)) {
        }
        proc->wait();
      } else {
        LOGW("choose folder: %s", err.c_str());
      }
      {
        std::lock_guard<std::mutex> lock(browseMutex_);
        browseProc_.reset();
      }
      std::string chosen = lines.empty() ? "" : lines.front();
      while (chosen.size() > 1 && chosen.back() == '/') chosen.pop_back();
      if (!chosen.empty() && chosen[0] == '/') {
        try {
          field->setValue(chosen);
          if (!key.empty()) {  // a change made here isn't a user edit, so it is saved here
            UserConfig cfg = loadUserConfig();
            cfg[key] = chosen;
            saveUserConfig(cfg);
          }
          refreshSetupUi();
        } catch (const std::exception& e) {
          LOGE("choose folder: %s", e.what());
        }
      }
      browsing_ = false;
    });
  }

  void stopChoosingFolder() {
    {
      std::lock_guard<std::mutex> lock(browseMutex_);
      if (browseProc_) browseProc_->kill();
    }
    if (browseThread_.joinable()) browseThread_.join();
  }

  // cvt1.14 (from LTX Inpaint Still): once Setup is complete, the controls only needed for the download are
  // hidden, and Show Setup Options brings them back.
  void refreshSetupUi() {
    const SetupState st = setupState();
    bool show = false;
    showSetup_->getValue(show);
    const bool hide = st.ready() && !show;
    for (const char* p : {kPViewLicence, kPAccept, kPModelPage, kPLoraPage, kPTokenPage, kPToken, kPDownload, kPExistingDir,
                          kPLinkExisting, kPChooseExisting})
      getParam(p)->setIsSecret(hide);
    showSetup_->setIsSecret(!st.ready());
    setText(setupStatus_, std::string("Licence: ") + (st.licenceAccepted ? "OK" : "NO") + " | Models: " + (st.modelsReady ? "OK" : "NO"));
  }

  void openPage(const char* url) {
    std::string err;
    if (!launchDetached({"/usr/bin/open", url}, cleanEnvironment(), err)) showError("Could not open " + std::string(url) + ": " + err);
  }

  // cvt1.14: LTX Inpaint Still's Setup helper (helper/setup_helper.py, the same pinned models and runtime) in its own
  // window. The token goes in its environment only, and the field is cleared.
  void download() {
    std::string token, dir, existing;
    token_->getValue(token);
    modelDir_->getValue(dir);
    existingDir_->getValue(existing);
    dir = trimSlashes(dir);
    existing = trimSlashes(existing);
    if (!setupState().licenceAccepted) return showError("Tick I Accept for the LTX-2 Community License before downloading.");
    if (!appleToolsInstalled())
      return showError("Apple's Command Line Tools are missing. In Terminal, run xcode-select --install, then press Download again.");
    std::vector<std::string> argv = {"/usr/bin/python3", "-I", "-B", resourcesDir() + "/helper/setup_helper.py", "--model-dir", dir,
                                     "--cache-root", cacheRoot()};
    if (!existing.empty()) {
      argv.insert(argv.end(), {"--existing", existing});
      bool link = false;
      linkExisting_->getValue(link);
      if (link) argv.push_back("--link");
    }
    std::vector<std::string> extras = {"LTXAG_LOG_LEVEL=info"};
    const bool hasToken = !token.empty();
    if (hasToken) extras.push_back("HF_TOKEN=" + token);  // in its environment, never on a command line
    std::string err;
    const bool ok = launchDetached(argv, cleanEnvironment(extras), err);
    token.assign(token.size(), '\0');
    extras.back().assign(extras.back().size(), '\0');
    token_->setValue("");  // used once, then gone
    if (!ok) return showError("Download failed to start: " + err);
    LOGI("download: helper started, %s token; token field cleared", hasToken ? "with a" : "without a");
    setText(status_, hasToken ? "Setup is running in its own window. The token was used and not stored." : "Setup is running in its own window.");
    startSetupWatcher();
  }

  void startSetupWatcher() {
    stopSetupWatcher();
    setupStop_ = false;
    const std::string node = nodeId_;
    setupWatcher_ = std::thread([this, node] {
      LogScope scope(node);
      const auto t0 = std::chrono::steady_clock::now();
      while (!setupStop_ && std::chrono::steady_clock::now() - t0 < std::chrono::hours(4)) {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        if (!setupState().ready()) continue;
        try {
          modelDir_->setValue(modelFolderSetting());
          refreshSetupUi();
          setText(status_, "Setup is complete.");
        } catch (const std::exception& e) {
          LOGE("setup watcher: %s", e.what());
        }
        return;
      }
    });
  }

  void stopSetupWatcher() {
    setupStop_ = true;
    if (setupWatcher_.joinable()) setupWatcher_.join();
  }

  // A support bundle: logs and job status, with no pictures and no token, in the home folder.
  void collectLogs() {
    const std::string bundle = homeDir() + "/ltx-inpaint-video-support-" + timeStr("%Y%m%d-%H%M%S") + ".tar.gz";
    std::string err;
    std::vector<std::string> argv = {"/usr/bin/tar", "-czf", bundle, "-C", cacheRoot(), "logs"};
    struct stat st {};
    if (stat((cacheRoot() + "/jobs").c_str(), &st) == 0) argv.push_back("jobs");
    if (launchDetached(argv, cleanEnvironment(), err))
      setText(status_, "Support bundle: " + bundle + ". Review it before sending: it has your logs and folder paths, but no pictures and no token.");
    else
      showError("Could not write the support bundle: " + err);
  }

  // Where takes in progress and encoded prompts go right now.
  std::string workFolder(std::string& note) {
    std::string chosen;
    cacheDir_->getValue(chosen);
    return chooseCacheFolder(chosen, cacheRoot(), note);
  }

  // The frames to work on: the clip inside the comp's bounds, then Render Start and Render End. In Fusion
  // Studio the bounds are the render range; Resolve gives the whole clip.
  bool findRange(int& first, int& last, std::string& err) {
    const OfxRangeD r = src_->getFrameRange();
    first = int(std::lround(r.min)), last = int(std::lround(r.max));
    double t1 = 0.0, t2 = 0.0;
    try {
      timeLineGetBounds(t1, t2);
    } catch (const std::exception& e) {
      LOGW("range: timeline bounds not available: %s", e.what());
    }
    if (t2 > t1) first = std::max(first, int(std::lround(t1))), last = std::min(last, int(std::lround(t2)));
    LOGI("range: source [%g,%g], timeline [%g,%g]", r.min, r.max, t1, t2);
    if (last < first) {
      err = "The clip and the comp's frame range do not overlap.";
      return false;
    }
    int wantFirst = 0, wantLast = 0;
    first_->getValue(wantFirst);
    last_->getValue(wantLast);
    const std::string all = std::to_string(first) + "-" + std::to_string(last);
    if (!ltxiv::limitRange(first, last, wantFirst, wantLast)) {
      err = "Render Start and Render End don't fit this clip's frames (" + all + ").";
      return false;
    }
    if (last == first) {
      err = "The range is one frame. For a still, use LTX Inpaint Still.";
      return false;
    }
    if (last - first >= 5000) {
      err = "The range is " + std::to_string(last - first + 1) + " frames (" + all + "). Set Render Start and Render End.";
      return false;
    }
    return true;
  }

  // Part of a render: keeps this frame if it belongs to a reading. Only whole frames at full size count, since the
  // viewer can ask for less at the same time.
  void capture(const OFX::RenderArguments& args) {
    std::string token;
    read_->getValue(token);
    std::shared_ptr<Capture> cap;
    {
      std::lock_guard<std::mutex> lock(gCaptureMutex);
      const auto it = gCaptures.find(token);
      if (it == gCaptures.end()) return;
      cap = it->second;
    }
    if (cap->stop) return;
    const int frame = int(std::lround(args.time)), f = frame - cap->first;
    if (f < 0 || f >= cap->count || std::fabs(args.time - frame) > 1e-3) return;
    cap->answered = nowSeconds();
    {
      std::lock_guard<std::mutex> lock(cap->m);
      if (cap->frames[size_t(f)].there) return;
    }
    const OfxRectD whole = dst_->getRegionOfDefinition(args.time);
    const OfxRectI& win = args.renderWindow;
    if (std::fabs(args.renderScale.x - 1.0) > 1e-6 || std::fabs(args.renderScale.y - 1.0) > 1e-6 || win.x1 > std::ceil(whole.x1) ||
        win.y1 > std::ceil(whole.y1) || win.x2 < std::floor(whole.x2) || win.y2 < std::floor(whole.y2)) {
      std::lock_guard<std::mutex> lock(cap->m);
      if (++cap->skipped == 1)
        LOGI("read: frame %d came at scale %g, %d,%d to %d,%d of %g,%g to %g,%g: not used", frame, args.renderScale.x, win.x1, win.y1,
             win.x2, win.y2, whole.x1, whole.y1, whole.x2, whole.y2);
      return;
    }
    Capture::Frame got;
    MaskStats stats;
    int mw = 0, mh = 0;
    std::string problem;
    try {
      if (cap->pictures) keepPicture(*cap, args.time, got, problem);
      else keepMask(*cap, args.time, got, stats, mw, mh, problem);
    } catch (const std::exception& e) {
      LOGW("read: frame %d: %s", frame, e.what());
      return;
    }
    std::lock_guard<std::mutex> lock(cap->m);
    Capture::Frame& slot = cap->frames[size_t(f)];
    if (!problem.empty() && cap->problem.empty()) cap->problem = problem, cap->stop = true;
    if (!got.there || slot.there) return;
    slot = std::move(got);
    ++cap->have;
    cap->stats.add(stats);
    cap->maskW = std::max(cap->maskW, mw), cap->maskH = std::max(cap->maskH, mh);
  }

  void keepMask(const Capture& cap, double time, Capture::Frame& got, MaskStats& stats, int& mw, int& mh, std::string& problem) {
    const OfxRectD rod = src_->getRegionOfDefinition(time);
    if (rod.x2 > rod.x1 && rod.y2 > rod.y1) {  // else an empty picture: no canvas, and no mask on it
      Canvas& cv = got.canvas;
      cv.x = int(std::floor(rod.x1)), cv.y = int(std::floor(rod.y1));
      cv.w = int(std::ceil(rod.x2)) - cv.x, cv.h = int(std::ceil(rod.y2)) - cv.y;
      std::unique_ptr<OFX::Image> img((cap.ownAlpha ? src_ : mask_)->fetchImage(time));
      if (!img) return;
      if (img->getPixelDepth() != OFX::eBitDepthFloat) {
        problem = "Only 32-bit float images are supported.";
        return;
      }
      if (!cap.ownAlpha) {
        // Measured on the image that comes, not with getRegionOfDefinition: the host fits every mask to the picture, whatever
        // its own size, but still reports that size there (cvt1.21: a false alarm for an HD picture in a UHD timeline).
        const OfxRectI m = img->getBounds();
        mw = m.x2 - m.x1, mh = m.y2 - m.y1;
      }
      std::vector<uint8_t> full;
      maskOnCanvas(*img, cv, cap.ownAlpha, false, full, &stats);
      got.mask = packMask(full, cv);
      if (!cap.ownAlpha && componentsOf(*img) == 4) {
        maskOnCanvas(*img, cv, false, true, full);
        got.color = packMask(full, cv);
      }
    }
    got.there = true;
  }

  void keepPicture(const Capture& cap, double time, Capture::Frame& got, std::string& problem) {
    std::unique_ptr<OFX::Image> img(src_->fetchImage(time));
    if (!img) return;
    const int comps = componentsOf(*img);
    if (img->getPixelDepth() != OFX::eBitDepthFloat || comps < 3) {
      problem = comps < 3 ? "The picture needs red, green and blue." : "Only 32-bit float images are supported.";
      return;
    }
    const RoiBox& box = cap.box;
    const Canvas& cv = cap.canvas;
    const OfxRectI b = img->getBounds();
    std::vector<float> rgb(size_t(box.w) * box.h * 3, 0.0f);
    const int left = cv.x + box.x, x0 = std::max(b.x1, left), x1 = std::min(b.x2, left + box.w);
    for (int row = 0; row < box.h && x0 < x1; ++row) {
      const int y = cv.y + cv.h - 1 - (box.y + row);
      if (y < b.y1 || y >= b.y2) continue;
      const auto* p = static_cast<const float*>(img->getPixelAddress(x0, y));
      float* q = rgb.data() + (size_t(row) * box.w + (x0 - left)) * 3;
      for (int x = x0; x < x1; ++x, p += comps, q += 3) q[0] = p[0], q[1] = p[1], q[2] = p[2];
    }
    got.half.resize(rgb.size());
    floatToHalf(rgb.data(), got.half.data(), rgb.size());
    got.there = true;
  }

  // Has Fusion render the range through this node, and waits until `cap` has every frame. A script in its own
  // process asks for the render (worker/inpaint_render.py), because only scripting can start one. Only on the reading
  // thread, which never reads or changes anything of the node itself here: changing a control between two of its own
  // reads crashed Resolve on 2026-12-11.
  bool renderRange(Reading& rd, const Options& opt, const std::shared_ptr<Capture>& cap, std::string& err) {
    const std::string token = randomId() + "-" + std::to_string(gJobSeq++);
    const char* test = std::getenv("LTXIV_TEST_RENDER");  // the tests' own host renders
    std::vector<std::string> command = {opt.python, "-I", "-B", resourcesDir() + "/worker/inpaint_render.py"};
    if (test) command = {"/bin/sh", test};
    const std::string host = hostIsResolve() ? "resolve" : "fusion";
    cap->frames.assign(size_t(cap->count), Capture::Frame{});
    cap->answered = nowSeconds();
    {
      std::lock_guard<std::mutex> lock(gCaptureMutex);
      gCaptures[token] = cap;
    }
    ++gCapturing;
    const auto t0 = std::chrono::steady_clock::now();
    auto argv = command;
    for (const std::string& a : {host, opt.node, token, std::to_string(cap->first), std::to_string(cap->first + cap->count - 1)})
      argv.push_back(a);
    WorkerProcess proc;
    std::string said;
    err.clear();
    bool running = proc.start(argv, cleanEnvironment(), err);
    const bool started = running;
    std::vector<std::string> lines;
    while (running && err.empty()) {
      lines.clear();
      running = proc.readLines(200, lines);
      for (const std::string& l : lines)
        if (l.rfind("LTXIV ", 0) == 0) said = l.substr(6);
      rd.answered = long(cap->answered);
      const long quiet = nowSeconds() - cap->answered;
      if (rd.cancel) err = "Stopped.";
      else if (quiet > kRenderQuietSeconds)
        err = "Fusion rendered nothing for " + std::to_string(quiet / 60) + " minutes, so the reading was stopped.";
      else if (!enoughMemory(err)) {
      } else {
        std::lock_guard<std::mutex> lock(cap->m);
        err = cap->problem;
      }
    }
    cap->stop = true;
    if (started) {
      if (running) {
        proc.kill();
        auto abort = command;  // killing the script doesn't end the render it asked for
        for (const std::string& a : {host, opt.node, std::string("--abort")}) abort.push_back(a);
        std::string ignored;
        launchDetached(abort, cleanEnvironment(), ignored);
      }
      proc.wait();
    }
    {
      std::lock_guard<std::mutex> lock(gCaptureMutex);
      gCaptures.erase(token);
    }
    --gCapturing;
    std::lock_guard<std::mutex> lock(cap->m);
    LOGI("read: %s of %d frames, %d came, %d not used, %.1f s; %s %s", cap->pictures ? "pictures" : "masks", cap->count, cap->have,
         cap->skipped, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), said.c_str(), err.c_str());
    if (!err.empty()) return false;
    if (cap->have == cap->count) return true;
    if (said.rfind("PROBLEM ", 0) == 0) err = "Fusion could not render the range: " + said.substr(8) + ".";
    else
      err = "Fusion rendered only " + std::to_string(cap->have) + " of " + std::to_string(cap->count) +
            " frames. Nothing was processed. Look in the Console for a tool that failed, and check that the range is inside the comp.";
    return false;
  }

  // Once a second: ends the reading if it is using up the Mac's memory.
  bool enoughMemory(std::string& err) {
    const long now = nowSeconds();
    if (now == lastChecked_) return true;
    lastChecked_ = now;
    const VramInfo mem = queryVram();
    if (!mem.ok || mem.freeGB >= kReadingFloorGB) return true;
    char b[200];
    std::snprintf(b, sizeof b, "Stopped reading to protect the Mac: %.0f GB of memory left. Purge Fusion's cache, or use a "
                  "shorter range.", mem.freeGB);
    err = b;
    return false;
  }

  // Reads the mask over the range and works out the crop and the size of the job.
  bool makePlan(Reading& rd, const Options& opt, Plan& plan, std::string& err) {
    const int n = plan.count, first = plan.first;
    const bool own = opt.ownAlpha;
    auto cap = std::make_shared<Capture>();
    cap->first = first, cap->count = n, cap->ownAlpha = own;
    if (!renderRange(rd, opt, cap, err)) return false;
    std::lock_guard<std::mutex> lock(cap->m);
    int x1 = 1 << 30, y1 = 1 << 30, x2 = -(1 << 30), y2 = -(1 << 30);
    for (const auto& f : cap->frames) {
      if (f.canvas.w <= 0 || f.canvas.h <= 0) continue;
      x1 = std::min(x1, f.canvas.x), y1 = std::min(y1, f.canvas.y);
      x2 = std::max(x2, f.canvas.x + f.canvas.w), y2 = std::max(y2, f.canvas.y + f.canvas.h);
    }
    if (x2 <= x1 || y2 <= y1) return err = "The picture is empty in every frame of the range.", false;
    Canvas& cv = plan.canvas;
    cv.x = x1, cv.y = y1, cv.w = x2 - x1, cv.h = y2 - y1;
    // A larger mask would land on the wrong area without a word. A smaller one can be right: a mask's
    // area can be trimmed to what it covers.
    if (!own && (cap->maskW > cv.w || cap->maskH > cv.h)) {
      err = "The mask is " + std::to_string(cap->maskW) + "x" + std::to_string(cap->maskH) + " but the picture is " +
            std::to_string(cv.w) + "x" + std::to_string(cv.h) + ". Make them the same size, or the wrong area is filled.";
      return false;
    }
    LOGI("plan: frames %d+%d, canvas %d,%d %dx%d, mask from %s", first, n, cv.x, cv.y, cv.w, cv.h,
         own ? "the picture's alpha" : "the Mask input");
    LOGI("mask: %s", cap->stats.text().c_str());
    const auto any = [&](bool color) {
      return std::any_of(cap->frames.begin(), cap->frames.end(),
                         [color](const Capture::Frame& f) { return (color ? f.color : f.mask).box.any(); });
    };
    if (!any(false) && !own && cap->stats.blankAlpha()) {
      if (!cap->stats.plain) {
        err = "The green Fill Mask input has a blank alpha, and its color is a picture and not black and white. Connect a mask: "
              "white marks what to fill.";
        return false;
      }
      LOGI("mask: its alpha is blank, so it is read from its color");
      plan.fromColor = true;
    }
    if (!any(plan.fromColor)) {
      err = own ? "No mask: connect one to the green input, or give the picture an alpha that is white where the fill goes."
                : "The green Fill Mask input is empty over the whole range: white marks what to fill.";
      return false;
    }
    plan.masks.assign(size_t(n), FrameMask{});
    for (int f = 0; f < n; ++f) {
      Capture::Frame& from = cap->frames[size_t(f)];
      FrameMask& fm = plan.masks[size_t(f)] = std::move(plan.fromColor ? from.color : from.mask);
      if (!fm.box.any()) continue;
      // From this frame's own canvas to the one around all of them.
      const int dx = from.canvas.x - cv.x, dy = (cv.y + cv.h) - (from.canvas.y + from.canvas.h);
      fm.box.x0 += dx, fm.box.x1 += dx, fm.box.y0 += dy, fm.box.y1 += dy;
    }
    RoiBounds all;
    if (!checkMasks(plan, all, err)) return false;
    plan.box = expandRoi(all, opt.margin + opt.grow + ltxiv::kHoleMargin, cv.w, cv.h);
    plan.half = opt.half;
    plan.load = ltxiv::jobLoad(plan.box.w, plan.box.h, n, opt.half);
    return true;
  }

  // The area the masks cover together. One shape that comes and goes is refused: that is how cvt1.05 got a keyframed
  // B-Spline wrong, on 3 of 123 frames, and a job on it fills only those.
  bool checkMasks(Plan& plan, RoiBounds& all, std::string& err) {
    const int n = plan.count;
    logShapes(plan);
    const FrameMask* shape = nullptr;
    bool same = true;
    int lastSeen = -1, gaps = 0;
    plan.masked = 0;
    for (int f = 0; f < n; ++f) {
      const FrameMask& fm = plan.masks[size_t(f)];
      if (!fm.box.any()) continue;
      ++plan.masked;
      all.include(fm.box.x0, fm.box.y0);
      all.include(fm.box.x1, fm.box.y1);
      if (!shape) shape = &fm;
      same = same && fm.box.x0 == shape->box.x0 && fm.box.y0 == shape->box.y0 && fm.px == shape->px;
      if (lastSeen >= 0) gaps += f - lastSeen - 1;
      lastSeen = f;
    }
    if (same && gaps > 0) {
      err = "Fusion delivered the mask on only " + std::to_string(plan.masked) + " of " + std::to_string(n) +
            " frames, all with the same shape, and blank in between. Nothing was processed. Purge Fusion's cache and try again.";
      return false;
    }
    return true;
  }

  // What came in, as runs of frames with the same area: the log is how a mask that arrives wrong is found.
  static void logShapes(const Plan& plan) {
    std::string text;
    int runs = 0;
    for (int f = 0, from = 0; f < plan.count; ++f) {
      const RoiBounds& a = plan.masks[size_t(f)].box;
      const bool last = f + 1 == plan.count;
      if (!last) {
        const RoiBounds& b = plan.masks[size_t(f + 1)].box;
        if (a.any() == b.any() && (!a.any() || (a.x0 == b.x0 && a.y0 == b.y0 && a.x1 == b.x1 && a.y1 == b.y1))) continue;
      }
      if (++runs <= 16) {
        char t[90];
        if (a.any()) std::snprintf(t, sizeof t, " %d-%d: %d,%d to %d,%d;", plan.first + from, plan.first + f, a.x0, a.y0, a.x1, a.y1);
        else std::snprintf(t, sizeof t, " %d-%d: blank;", plan.first + from, plan.first + f);
        text += t;
      }
      from = f + 1;
    }
    LOGI("mask shapes, %d runs:%s", runs, text.c_str());
  }

  static std::string sizeText(const Plan& p) {
    char b[200];
    std::snprintf(b, sizeof b, "Frames %d-%d (%d), crop %dx%d: %.0f of %.0f megapixel-frames", p.first,
                  p.first + p.count - 1, p.count, p.box.w, p.box.h, p.load, ltxiv::kMaxMpxFrames);
    return std::string(b) + (p.half ? " at half size" : "");
  }

  // Often as it should be (clean frames at one end), and the way to see a mask that is missing from most frames.
  static std::string maskedText(const Plan& p) {
    return p.masked == p.count ? "" : ", mask on " + std::to_string(p.masked) + " of " + std::to_string(p.count) + " frames";
  }

  // Empty if the job fits, else what to change.
  static std::string tooBig(const Plan& p) {
    if (std::max(p.box.w, p.box.h) >= kMaxLongSide)
      return "The crop is " + std::to_string(p.box.w) + "x" + std::to_string(p.box.h) + ", too large for the LTX model (6K and above).";
    if (p.load <= ltxiv::kMaxMpxFrames) return "";
    const int most = ltxiv::longestRange(p.box.w, p.box.h, p.half);
    std::string text = "Too big. " + sizeText(p) + ". ";
    if (most >= 9) text += "This crop can do up to " + std::to_string(most) + " frames: shorten Render Start to Render End, or ";
    else text += "Shorten the range and ";
    return text + "make the crop smaller with a lower Crop Margin or a tighter mask" + (p.half ? "." : ", or set Work Size to Half.");
  }

  // Starts reading on its own thread, which asks Fusion for a render (renderRange). Nothing is read in the button press
  // itself: reading there makes the host wait for whatever it is drawing, the drawing can wait for the press, and the
  // whole app freezes. That is how LTX Still Motion froze Resolve. It waits until this node has not been drawn for a second.
  void startReading(bool processing) {
    {
      std::lock_guard<std::mutex> lock(jobMutex_);
      if (jobRunning_) return setText(status_, "Already processing: use Cancel in the progress window first.");
    }
    if (reading_ && !reading_->done) {
      const long quiet = nowSeconds() - reading_->answered;
      if (quiet < kRenderQuietSeconds + 30) return setText(status_, "Already reading: wait, or press Stop Reading.");
      return showError("Fusion has not answered for " + std::to_string(quiet) + " seconds. Save your project under a new name and "
                       "restart the app. Nothing is being processed.");
    }
    if (onEditOrColorPage()) return showError("LTX Inpaint Video works on the Fusion page only.");
    if (!src_->isConnected()) return showError("Connect a clip to the yellow Image input.");
    Plan plan;
    int last = 0;
    std::string err;
    if (!findRange(plan.first, last, err)) return showError(err);
    plan.count = last - plan.first + 1;
    Options opt;
    opt.ownAlpha = !mask_->isConnected();
    opt.node = nodeId_;
    grow_->getValue(opt.grow);
    growFrames_->getValue(opt.growFrames);
    margin_->getValue(opt.margin);
    color_->getValue(opt.color);
    if (opt.color < 0 || opt.color > 2) opt.color = 0;
    int workSize = 0;
    workSize_->getValue(workSize);
    opt.half = workSize == 1;
    seed_->getValue(opt.seed);
    prompt_->getValue(opt.prompt);
    folder_->getValue(opt.folder);
    name_->getValue(opt.name);
    opt.python = sharedSetting("ltx_python");
    struct stat st {};
    if (!std::getenv("LTXIV_TEST_RENDER") && (opt.python.empty() || stat(opt.python.c_str(), &st) != 0))
      return showError("The LTX runtime was not found: see the Setup section.");
    if (reader_.joinable()) reader_.join();  // the last one, which is done
    if (watcher_.joinable()) watcher_.join();
    setText(status_, "Reading " + std::to_string(plan.count) + " frames. Fusion renders them now, so don't play or scrub until this changes.");
    auto rd = reading_ = std::make_shared<Reading>();
    rd->answered = nowSeconds();
    lastChecked_ = 0;
    reader_ = std::thread([this, rd, plan, opt, processing]() mutable {
      LogScope scope(opt.node);
      std::string problem;
      try {
        for (int still = 0, waited = 0; still < 10 && !rd->cancel; ++waited) {
          still = gDrawing > 0 ? 0 : still + 1;
          if (waited > 600) {
            problem = "The viewer was still drawing after a minute, so nothing was read. Try again when it is done.";
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (rd->cancel) problem = "Stopped.";
        rd->answered = nowSeconds();
        if (problem.empty()) processing ? readAndLaunch(*rd, opt, plan, problem) : readSize(*rd, opt, plan, problem);
      } catch (const std::exception& e) {
        LOGE("reading FAILED: %s", e.what());
        problem = std::string("Could not read the range (") + e.what() + "): see the log.";
      }
      if (!rd->gone && !problem.empty()) problem == "Stopped." ? setText(status_, problem) : showError(problem);
      rd->done = true;
    });
  }

  void checkSize() { startReading(false); }

  void readSize(Reading& rd, const Options& opt, Plan& plan, std::string& err) {
    if (!makePlan(rd, opt, plan, err)) return;
    crop_->setValue(formatCrop(plan.crop()));
    err = tooBig(plan);
    LOGI("check: %s %s", sizeText(plan).c_str(), err.c_str());
    if (err.empty())
      setText(status_, "Fits. " + sizeText(plan) + maskedText(plan) + ", about " + std::to_string(ltxiv::expectedMinutes(plan.load, opt.color > 0)) +
                           " minutes on an M5 Max.");
  }

  // Another LTX tool with its model loaded. Two models at once can use up the Mac's memory.
  std::string otherModelLoaded() {
    for (const char* tool : {"ltx-alphagen", "ltx-inpaint-still", "ltx-still-motion"}) {
      const std::string info = readFile(homeDir() + "/.cache/" + tool + "/run/worker.sock.json");
      const int pid = std::atoi(jsonField(info, "pid").c_str());
      if (pid > 0 && kill(pid, 0) == 0)
        return !std::strcmp(tool, "ltx-alphagen") ? "LTX Alpha Gen" : !std::strcmp(tool, "ltx-inpaint-still") ? "LTX Inpaint Still" : "LTX Still Motion";
    }
    return "";
  }

  void process() {
    const SetupState setup = setupState();
    if (!setup.licenceAccepted) return showError("Open the Setup section and tick I Accept for the LTX-2.x licence.");
    if (!setup.modelsReady)
      return showError("The LTX-2.5 models, the inpainting LoRA or the runtime are missing in " + modelFolderSetting() +
                       ". LTX Inpaint Still's Setup section installs everything this effect needs.");
    const std::string other = otherModelLoaded();
    if (!other.empty())
      return showError(other + " still has its model loaded. Two at once can use up the Mac's memory. Press Release Memory in "
                       "that node, or wait 5 minutes.");
    const VramInfo mem = queryVram();
    const double available = mem.freeGB + workerHeldGB(cacheRoot() + "/run/worker.sock");
    if (mem.ok && available < kMemoryNeedGB) {  // checked again by the job, before it loads anything
      char b[300];
      std::snprintf(b, sizeof b, "Not enough free memory: %.0f GB, and %.0f GB is needed to be safe. Purge Fusion's cache or "
                    "close other apps, then press Process again.", available, kMemoryNeedGB);
      return showError(b);
    }
    startReading(true);
  }

  void readAndLaunch(Reading& rd, const Options& opt, Plan& plan, std::string& err) {
    const std::string jobId = std::to_string(getpid()) + "-" + std::to_string(gJobSeq++) + "-" +
                              std::to_string(std::time(nullptr));
    const std::string base = stagingDir() + "/ltxiv_job_" + jobId;
    const std::string picturePath = base + "_picture.bin", maskPath = base + "_mask.bin", manifest = base + ".json";
    const auto clean = [&] {
      for (const std::string& p : {picturePath, maskPath, manifest}) unlink(p.c_str());
    };
    bool ok = makePlan(rd, opt, plan, err);
    if (ok) {
      err = tooBig(plan);
      ok = err.empty() && stage(rd, opt, plan, picturePath, maskPath, err);
    }
    if (rd.gone) return clean();
    if (plan.box.w > 0) crop_->setValue(formatCrop(plan.crop()));  // redraws the node, so only once nothing more is read
    if (!ok) return clean();
    std::string cacheNote;
    const std::string work = workFolder(cacheNote);
    std::string embeddings = homeDir() + "/.cache/ltx-alphagen/mattes/prompt-empty.safetensors";
    struct stat st {};
    if (stat(embeddings.c_str(), &st) != 0) embeddings = cacheRoot() + "/prompt-empty.safetensors";
    const CropState crop = plan.crop();
    const Canvas& cv = plan.canvas;
    {
      std::ofstream js(manifest);
      js << "{\"job_id\":" << jsonStr(jobId) << ",\"node_id\":" << jsonStr(opt.node) << ",\"picture\":" << jsonStr(picturePath)
         << ",\"mask\":" << jsonStr(maskPath) << ",\"start\":" << plan.first << ",\"count\":" << plan.count
         << ",\"box\":[" << crop.x << "," << crop.y << "," << crop.w << "," << crop.h << "],\"frame\":[" << cv.x + cv.w << ","
         << cv.y + cv.h << "],\"grow\":" << opt.grow << ",\"grow_frames\":" << opt.growFrames << ",\"seed\":" << opt.seed
         << ",\"input_color\":\"" << kColorIds[opt.color] << "\",\"work_size\":\"" << (opt.half ? "half" : "full") << "\""
         << ",\"prompt\":" << jsonStr(opt.prompt) << ",\"name\":" << jsonStr(opt.name) << ",\"folder\":" << jsonStr(opt.folder)
         << ",\"out_dir\":" << jsonStr(work + "/takes/" + opt.node) << ",\"work_root\":" << jsonStr(work)
         << ",\"cache_note\":" << jsonStr(cacheNote) << ",\"cache_root\":" << jsonStr(cacheRoot())
         << ",\"worker\":" << jsonStr(resourcesDir() + "/worker/inpaint_worker.py") << ",\"worker_python\":"
         << jsonStr(sharedSetting("ltx_python")) << ",\"worker_socket\":" << jsonStr(cacheRoot() + "/run/worker.sock")
         << ",\"model_dir\":" << jsonStr(modelFolderSetting()) << ",\"embeddings\":" << jsonStr(embeddings)
         << ",\"precision\":\"" << (sharedSetting("transformer_fp16") == "1" ? "fp16" : "bf16") << "\",\"host_pid\":" << getpid()
         << ",\"host\":\"" << (hostIsResolve() ? "resolve" : "fusion") << "\",\"title\":"
         << jsonStr("LTX Inpaint Video - frames " + std::to_string(plan.first) + "-" + std::to_string(plan.first + plan.count - 1))
         << "}";
    }
    chmod(manifest.c_str(), 0600);
    if (!launchDetached({sharedSetting("ltx_python"), "-I", "-B", resourcesDir() + "/worker/inpaint_job.py", manifest},
                        cleanEnvironment({"LTXAG_LOG_LEVEL=info"}), err)) {
      clean();
      err = "Could not start processing: " + err;
      return;
    }
    LOGI("job %s: %s", jobId.c_str(), sizeText(plan).c_str());
    setText(status_, "Processing. " + sizeText(plan) + maskedText(plan));
    {
      std::lock_guard<std::mutex> lock(jobMutex_);
      jobRunning_ = true;
    }
    const std::string statusPath = cacheRoot() + "/jobs/" + jobId + ".json", node = opt.node;
    watcher_ = std::thread([this, statusPath, node] {
      LogScope scope(node);
      watch(statusPath);
      std::lock_guard<std::mutex> lock(jobMutex_);
      jobRunning_ = false;
    });
  }

  // Writes the crop of every frame, and its mask, for the job.
  bool stage(Reading& rd, const Options& opt, const Plan& plan, const std::string& picturePath, const std::string& maskPath, std::string& err) {
    const RoiBox& box = plan.box;
    const Canvas& cv = plan.canvas;
    const size_t n = size_t(box.w) * box.h;
    FrameWriter pictures, masks;
    if (!pictures.open(picturePath, uint32_t(box.w), uint32_t(box.h), uint32_t(plan.count), err, 3) ||
        !masks.open(maskPath, uint32_t(box.w), uint32_t(box.h), uint32_t(plan.count), err, 1))
      return false;
    chmod(picturePath.c_str(), 0600);  // Resolve runs with umask 000
    chmod(maskPath.c_str(), 0600);
    const float one = 1.0f;
    uint16_t white = 0;
    floatToHalf(&one, &white, 1);
    std::vector<uint16_t> matte(n);
    auto cap = std::make_shared<Capture>();
    cap->first = plan.first, cap->count = plan.count, cap->pictures = true, cap->canvas = cv, cap->box = box;
    if (!renderRange(rd, opt, cap, err)) return false;
    std::lock_guard<std::mutex> lock(cap->m);
    for (int f = 0; f < plan.count; ++f) {
      std::vector<uint16_t>& half = cap->frames[size_t(f)].half;
      if (!pictures.writeFrame(half.data(), err)) return false;
      std::vector<uint16_t>().swap(half);
      std::fill(matte.begin(), matte.end(), uint16_t(0));
      const FrameMask& fm = plan.masks[size_t(f)];  // inside the crop, which was made around all of them
      if (fm.box.any()) {
        const int bw = fm.box.x1 - fm.box.x0 + 1;
        for (int y = fm.box.y0; y <= fm.box.y1; ++y)
          for (int x = 0; x < bw; ++x)
            if (fm.px[size_t(y - fm.box.y0) * bw + x]) matte[size_t(y - box.y) * box.w + (fm.box.x0 + x - box.x)] = white;
      }
      if (!masks.writeFrame(matte.data(), err)) return false;
    }
    return true;
  }

  // Follows the job's status file.
  void watch(const std::string& statusPath) {
    const auto started = std::chrono::steady_clock::now();
    std::string shown;
    while (!stopFlag_) {
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      const std::string status = readFile(statusPath);
      const std::string state = jsonField(status, "state"), message = jsonField(status, "message");
      if (state == "running") {
        if (!message.empty() && message != shown) setText(status_, shown = message);
        continue;
      }
      if (state.empty()) {  // no status yet; a job that never wrote one has died
        if (std::chrono::steady_clock::now() - started < std::chrono::minutes(2)) continue;
        setText(status_, "The job did not start: see the log.");
        return;
      }
      setText(status_, state == "done" ? message : state == "cancelled" ? "Cancelled." : "Failed: " + message);
      return;
    }
  }

  OFX::Clip* src_ = nullptr;
  OFX::Clip* mask_ = nullptr;
  OFX::Clip* dst_ = nullptr;
  OFX::StringParam* status_ = nullptr;
  OFX::IntParam* first_ = nullptr;
  OFX::IntParam* last_ = nullptr;
  OFX::IntParam* grow_ = nullptr;
  OFX::IntParam* growFrames_ = nullptr;
  OFX::IntParam* margin_ = nullptr;
  OFX::StringParam* prompt_ = nullptr;
  OFX::IntParam* seed_ = nullptr;
  OFX::ChoiceParam* view_ = nullptr;
  OFX::ChoiceParam* color_ = nullptr;
  OFX::ChoiceParam* workSize_ = nullptr;  // cvt1.15
  OFX::StringParam* folder_ = nullptr;
  OFX::StringParam* name_ = nullptr;
  OFX::StringParam* modelDir_ = nullptr;
  OFX::StringParam* cacheDir_ = nullptr;
  OFX::BooleanParam* accept_ = nullptr;
  OFX::StringParam* setupStatus_ = nullptr;
  OFX::StringParam* nodeIdParam_ = nullptr;
  OFX::StringParam* crop_ = nullptr;
  OFX::StringParam* read_ = nullptr;
  std::thread browseThread_;
  std::atomic<bool> browsing_{false};
  std::mutex browseMutex_;
  std::shared_ptr<WorkerProcess> browseProc_;
  std::string nodeId_;
  bool inChangedParam_ = false;
  std::shared_ptr<Reading> reading_;
  std::thread reader_;
  long lastChecked_ = 0;  // the reading thread's
  std::mutex jobMutex_;
  bool jobRunning_ = false;
  std::atomic<bool> stopFlag_{false};
  std::thread watcher_;
  OFX::BooleanParam* showSetup_ = nullptr;  // cvt1.14: Setup's download controls
  OFX::StringParam* token_ = nullptr;
  OFX::StringParam* existingDir_ = nullptr;
  OFX::BooleanParam* linkExisting_ = nullptr;
  std::thread setupWatcher_;
  std::atomic<bool> setupStop_{false};
};

class InpaintVideoFactory : public OFX::PluginFactoryHelper<InpaintVideoFactory> {
 public:
  InpaintVideoFactory()
      : PluginFactoryHelper<InpaintVideoFactory>(kPluginId, LTXIV_VERSION_MAJOR, LTXIV_VERSION_MINOR) {}

  void describe(OFX::ImageEffectDescriptor& desc) override {
    logConfigure();
    rotateLogs();
    LOGI("==== plugin load, version %s ====", LTXIV_VERSION);
    desc.setLabels(kPluginLabel, kPluginLabel, kPluginLabel);
    desc.setPluginGrouping(kPluginGroup);
    desc.addSupportedContext(OFX::eContextFilter);
    desc.addSupportedContext(OFX::eContextGeneral);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.setSingleInstance(false);
    desc.setHostFrameThreading(false);
    desc.setSupportsMultiResolution(false);
    desc.setSupportsTiles(false);
    desc.setTemporalClipAccess(true);
    desc.setRenderTwiceAlways(false);
    desc.setSupportsMultipleClipPARs(false);
    desc.setRenderThreadSafety(OFX::eRenderInstanceSafe);
  }

  void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum ctx) override {
    LOGI("describeInContext %d", int(ctx));
    OFX::ClipDescriptor* src = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    src->setLabels("Image", "Image", "Image");
    src->addSupportedComponent(OFX::ePixelComponentRGBA);
    src->addSupportedComponent(OFX::ePixelComponentRGB);
    src->setTemporalClipAccess(true);
    src->setSupportsTiles(false);
    OFX::ClipDescriptor* mask = desc.defineClip(kMaskClip);
    mask->setLabels("Fill Mask", "Fill Mask", "Fill Mask (white = fill)");  // cvt1.11: was Mask; the clip name stays
    mask->addSupportedComponent(OFX::ePixelComponentRGBA);
    mask->addSupportedComponent(OFX::ePixelComponentRGB);
    mask->addSupportedComponent(OFX::ePixelComponentAlpha);
    mask->setOptional(true);
    mask->setTemporalClipAccess(true);
    mask->setSupportsTiles(false);
    OFX::ClipDescriptor* dst = desc.defineClip(kOfxImageEffectOutputClipName);
    dst->addSupportedComponent(OFX::ePixelComponentRGBA);
    dst->setSupportsTiles(false);

    OFX::PageParamDescriptor* page = desc.definePageParam("Inpaint Video");
    const auto group = [&](const char* id, const char* text, bool open) {
      auto* g = desc.defineGroupParam(id);
      g->setLabels(text, text, text);
      g->setOpen(open);
      page->addChild(*g);
      return g;
    };
    const auto labelled = [](auto* p, const char* text, const char* hint, OFX::GroupParamDescriptor* g) {
      p->setLabels(text, text, text);
      p->setHint(hint);
      p->setParent(*g);
      return p;
    };
    const auto integer = [&](const char* id, const char* text, const char* hint, OFX::GroupParamDescriptor* g, int def,
                             int low, int high) {
      auto* p = labelled(desc.defineIntParam(id), text, hint, g);
      p->setDefault(def);
      p->setRange(low, high);
      p->setDisplayRange(low, high);
      p->setAnimates(false);
      return p;
    };
    const auto readOnly = [&](const char* id, const char* text, const char* def, OFX::GroupParamDescriptor* g) {
      auto* p = labelled(desc.defineStringParam(id), text, "", g);
      p->setStringType(OFX::eStringTypeSingleLine);
      p->setEnabled(false);
      p->setDefault(def);
      p->setIsPersistant(false);
      p->setEvaluateOnChange(false);
      p->setAnimates(false);
      return p;
    };
    const auto hidden = [](auto* p) {
      p->setIsSecret(true);
      p->setAnimates(false);
      return p;
    };

    const auto choice = [&](const char* id, const char* text, const char* hint, OFX::GroupParamDescriptor* g) {
      auto* p = labelled(desc.defineChoiceParam(id), text, hint, g);
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      return p;
    };
    const auto line = [&](const char* id, const char* text, const char* hint, OFX::GroupParamDescriptor* g,
                          const std::string& def) {
      auto* p = labelled(desc.defineStringParam(id), text, hint, g);
      p->setStringType(OFX::eStringTypeSingleLine);  // without this, Fusion draws a tall box
      p->setDefault(def);
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      return p;
    };

    auto* main = group("grpMain", "Inpaint Video", true);
    labelled(desc.definePushButtonParam(kPCheck), "Check Size",
             "Read the mask over the range and work out the crop, without processing. Status says whether it fits and "
             "about how long it takes. Set View to Crop and Mask to see it.", main);
    labelled(desc.definePushButtonParam(kPProcess), "Process",
             "Fill the mask over the range, in the background. Leave the viewer still while Status says it is reading; after "
             "that a separate window has Cancel. Each Process makes a new take.", main);
    labelled(desc.definePushButtonParam(kPStopReading), "Stop Reading",
             "Stop Check Size or Process while it reads frames.", main);
    readOnly(kPStatus, "Status", "Not processed", main)->setStringType(OFX::eStringTypeMultiLine);  // its messages are long
    const auto still = [](auto* p) { p->setEvaluateOnChange(false); return p; };  // doesn't redraw the viewer
    still(integer(kPFirst, "Render Start", "The first frame to fill. 0: the start of the comp's range. Clean frames, where nothing is masked, at one end of the "
                  "range help the fill meet the real picture.", main, 0, 0, 10000000))->setDisplayRange(0, 2000);
    labelled(desc.definePushButtonParam(kPFirstHere), "Set Render Start", "Start the render range at the frame on screen.", main);
    still(integer(kPLast, "Render End", "The last frame to fill. 0: the end of the comp's range.", main, 0, 0, 10000000))->setDisplayRange(0, 2000);
    labelled(desc.definePushButtonParam(kPLastHere), "Set Render End", "End the render range at the frame on screen.", main);
    integer(kPGrow, "Mask Grow", "Pixels added around the mask. The saved matte has this size; the model paints 6 pixels "
            "further, so the matte can be softened.", main, 6, 0, 100);
    integer(kPGrowFrames, "Mask Grow Frames", "Each frame also fills what is masked this many frames before and after it, for "
            "fast movement and loose edges.", main, 2, 0, 10);
    still(integer(kPMargin, "Crop Margin", "Pixels of real picture the model sees around the mask. More helps it match the "
                  "scene, and makes the job bigger.", main, 128, 32, 1000))->setDisplayRange(32, 400);
    auto* colorParam = choice(kPColor, "Input Color", "What the picture coming in is. The take comes back in the same space, so its Merge "
                              "needs no conversion. ACEScg and Linear sRGB keep values above 1. Convert log footage first, with a "
                              "Color Space Transform.", main);
    for (const char* name : kColorNames) colorParam->appendOption(name);
    colorParam->setDefault(0);
    // cvt1.15: tested 2026-12-12 on a 1080x1920 outpaint: half size, scaled up, kept more texture than LTX's two-stage refine
    // (which needed 68 GB) and made a whole new ceiling that one full-size pass couldn't.
    auto* workSize = choice(kPWorkSize, "Work Size", "Full: the fill is made at the crop's own size, with the most detail. Half: "
                            "at half its size and scaled up, so a crop can be about 4 times bigger or the range longer. Good "
                            "for a big outpaint; your own pixels stay as they are under the Merge.", main);
    for (const char* name : kWorkSizeNames) workSize->appendOption(name);
    workSize->setDefault(0);
    auto* promptParam = labelled(desc.defineStringParam(kPPrompt), "Prompt",
                                 "Optional, and worth using. Describe the real scene plainly, as it looks without what you are "
                                 "removing. Say what is there, not what isn't. A new prompt takes a little longer the first time.",
                                 main);
    promptParam->setStringType(OFX::eStringTypeMultiLine);
    promptParam->setDefault("");
    promptParam->setAnimates(false);
    promptParam->setEvaluateOnChange(false);
    still(integer(kPSeed, "Seed", "Another seed gives another fill. The same seed and settings give the same one.", main, 43, 0,
                  kMaxSeed));
    auto* view = choice(kPView, "View", "Only changes what the viewer shows, never what Process does. Picture: passes through unchanged. Crop and Mask: green is what gets filled, dark is "
                        "outside the crop of the last Check Size. Set it back to Picture before rendering.", main);
    for (const char* option : kViewNames) view->appendOption(option);
    view->setDefault(0);
    view->setEvaluateOnChange(true);

    auto* results = group("grpResults", "Results", true);
    // Resolve's Fusion page has no comp file; ProjectMedia: is the project's media location.
    line(kPFolder, "Output Folder", "Where takes are saved, as EXR sequences. Comp: is the comp's folder in Fusion Studio. "
         "ProjectMedia: is the project's media location in Resolve. A full path works too.", results,
         hostIsResolve() ? "ProjectMedia:/VFX/LTX Inpaint Video/" : "Comp:/LTX Inpaint Video/");
    labelled(desc.definePushButtonParam(kPChooseFolder), "Choose Output Folder",
             "Pick a folder in Finder. This sets a full path, in place of Comp: or ProjectMedia:.", results);
    labelled(desc.definePushButtonParam(kPOpenFolder), "Open Output Folder",
             "Makes the folder if needed and shows it in Finder.", results);
    line(kPName, "Prefix", "Optional. Goes before the clip's name on the timeline (the comp's name in Fusion Studio): "
         "legs gives legs_sh010_LTXInpaint_v001.", results, "");
    labelled(desc.definePushButtonParam(kPRelease), "Release Memory",
             "Unload the model now, for example before running LTX Alpha Gen. It otherwise unloads by itself about 5 "
             "minutes after a job.", results);

    // Open until the licence is accepted and the models are found, folded after that. cvt1.14: its own download, as
    // LTX Inpaint Still's: a Mac set up by Inpaint Still or Alpha Gen is ready at once.
    auto* setup = group("grpSetup", "Setup", !setupState().ready());
    const auto perUser = [](auto* p) {
      p->setIsPersistant(false);  // never saved with a comp
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      return p;
    };
    readOnly(kPSetupStatus, "Setup", "", setup);
    perUser(labelled(desc.defineBooleanParam(kPShowSetup), "Show Setup Options",
                     "Show the licence, token and download controls again: to download the models again, use model files "
                     "from another folder, or read the licence.", setup))->setDefault(false);
    labelled(desc.definePushButtonParam(kPViewLicence), "View Licence", "Show the LTX-2.x Community License terms.", setup);
    perUser(labelled(desc.defineBooleanParam(kPAccept), "I Accept",
                     "I accept the LTX-2.x Community License. Free below USD 10M annual revenue; above that a paid "
                     "Lightricks licence is required.", setup))->setDefault(false);
    labelled(desc.definePushButtonParam(kPModelPage), "LTX-2.5 Model Page",
             "Open the LTX-2.5 page on Hugging Face in your browser. Log in and accept the terms there before downloading.", setup);
    labelled(desc.definePushButtonParam(kPLoraPage), "In/Outpainting LoRA Page",
             "Open the LTX in/outpainting LoRA page on Hugging Face in your browser. Log in and accept the terms there "
             "before downloading.", setup);
    labelled(desc.definePushButtonParam(kPTokenPage), "Token Page",
             "Open your access tokens page on Hugging Face in your browser. Create a Read token there and paste it below.", setup);
    perUser(line(kPToken, "Hugging Face Token", "Your Hugging Face access token (hf_...). Used for this download only, never stored.",
                 setup, ""));
    labelled(desc.definePushButtonParam(kPDownload), "Download",
             "Install the LTX runtime and the models into the Model Folder: keeps files already there, reuses verified files "
             "from Existing Models, and downloads the rest with your token. A Mac set up by LTX Inpaint Still or LTX Alpha "
             "Gen already has them.", setup);
    perUser(line(kPExistingDir, "Existing Models", "Optional: a folder that may already contain the model files, such as a "
                 "ComfyUI models folder. Matching files are verified and reused instead of downloaded.", setup, ""));
    labelled(desc.definePushButtonParam(kPChooseExisting), "Choose Existing Models", "Pick the folder in Finder.", setup);
    perUser(labelled(desc.defineBooleanParam(kPLinkExisting), "Link Existing Models",
                     "Link to the files in Existing Models instead of copying them: saves up to 73 GB, but that folder must "
                     "stay where it is and stay available. Off: they are copied into the Model Folder.", setup))->setDefault(false);
    readOnly(kPInputs, "Inputs", "Yellow: clip, in Input Color. Green: Fill Mask (white = fill), or use the clip's alpha.", setup);
    perUser(line(kPModelDir, "Model Folder", "Where the LTX-2.5 models and the runtime are kept, shared with the other LTX tools: "
                 "about 80 GB, or about 125 GB on M1 and M2 Macs, where Setup adds a faster copy of the main model.",
                 setup, homeDir() + "/LTX-2.5"));
    labelled(desc.definePushButtonParam(kPChooseModel), "Choose Model Folder", "Pick the folder in Finder.", setup);
    perUser(line(kPCacheDir, "Cache Folder", "Where takes are made and encoded prompts are kept. If this folder isn't available, "
                 "the home folder's cache is used and Status says so.", setup, cacheRoot()));
    labelled(desc.definePushButtonParam(kPChooseCache), "Choose Cache Folder", "Pick the folder in Finder.", setup);
    labelled(desc.definePushButtonParam(kPCollectLogs), "Collect Logs",
             "Put the logs in one file in your home folder. No pictures and no prompts.", setup);
    readOnly(kPVersion, "Version", LTXIV_VERSION, setup);
    readOnly(kPCredits, "Credits", "Created by Chadwick, Creative Video Tips. Open source, MPL 2.0.", setup);
    labelled(desc.definePushButtonParam(kPWebsite), "Creative Video Tips", "Open creativevideotips.com.", setup);

    hidden(desc.defineStringParam(kPNodeId))->setDefault("");
    hidden(desc.defineStringParam(kPCrop))->setDefault("");
    hidden(desc.defineStringParam(kPRead))->setDefault("");  // set by the reading script; a change makes Fusion draw again
  }

  OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
    return new InpaintVideoEffect(handle);
  }
};

}  // namespace

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) {
  static InpaintVideoFactory factory;
  ids.push_back(&factory);
}
}  // namespace Plugin
}  // namespace OFX
