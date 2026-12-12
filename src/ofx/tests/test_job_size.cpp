// Plain tests for job_size.h; run via ctest.
#include "job_size.h"

#include <cstdio>
#include <cstdlib>

using namespace ltxiv;

static int failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                      \
    }                                                                  \
  } while (0)

int main() {
  CHECK(padded(1080) == 1088 && padded(832) == 832 && padded(1) == 32);
  CHECK(modelFrames(1) == 1 && modelFrames(2) == 9 && modelFrames(9) == 9 && modelFrames(10) == 17 && modelFrames(321) == 321);
  CHECK(jobLoad(832, 512, 321) > 136.7 && jobLoad(832, 512, 321) < 136.8);
  CHECK(longestRange(832, 512) == 393);
  CHECK(longestRange(1024, 576) == 281);
  CHECK(longestRange(1280, 736) == 177);
  CHECK(longestRange(1920, 1080) == 81);
  // cvt1.15: Work Size Half
  CHECK(workSide(1080, true) == 540 && workSide(1081, true) == 541 && workSide(1080, false) == 1080);
  CHECK(jobLoad(1080, 1920, 49, true) == jobLoad(540, 960, 49));
  CHECK(longestRange(1080, 1920, true) == longestRange(540, 960) && longestRange(1080, 1920, false) == longestRange(1080, 1920));
  for (int w = 64; w <= 4096; w += 352)
    for (int h = 64; h <= 2160; h += 131) {
      const int n = longestRange(w, h);
      CHECK(jobLoad(w, h, n) <= kMaxMpxFrames);
      CHECK(jobLoad(w, h, n + 1) > kMaxMpxFrames);
    }
  // Growing matches the plain definition: a pixel is white if any within r, as a square, was.
  std::srand(3);
  for (int r : {0, 1, 4, 9}) {
    const int w = 37, h = 23;
    std::vector<uint8_t> m(size_t(w) * h);
    for (auto& v : m) v = std::rand() % 60 == 0;
    std::vector<uint8_t> got = m;
    growMask(got, w, h, r);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        uint8_t want = 0;
        for (int b = std::max(0, y - r); b <= std::min(h - 1, y + r); ++b)
          for (int a = std::max(0, x - r); a <= std::min(w - 1, x + r); ++a) want |= m[size_t(b) * w + a];
        CHECK(got[size_t(y) * w + x] == want);
      }
  }
  if (failures == 0) std::puts("job_size: OK");
  return failures ? 1 : 0;
}
