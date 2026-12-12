// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at
// https://mozilla.org/MPL/2.0/.
//
// How big a job is, and the mask work done in the plugin. Pure functions, no OFX, for the tests.
// The sizes must match worker/ltxiv_worker/recipe.py and ltxag_worker/padding.py.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ltxiv {

constexpr double kMaxMpxFrames = 170.0;  // Metal refuses the VAE's tensors above this, whatever the memory
constexpr int kHoleMargin = 6;           // green beyond the grown mask
constexpr float kMaskThreshold = 0.1f;   // any pixel at least this white counts, so soft edges are covered

inline int padded(int side) { return (side + 31) / 32 * 32; }
inline int modelFrames(int n) { return n <= 1 ? n : (n - 1 + 7) / 8 * 8 + 1; }

// cvt1.15: Work Size Half makes the fill at half the crop's size, then scales it up (as recipe.work_size).
inline int workSide(int side, bool half) { return half ? (side + 1) / 2 : side; }

inline double jobLoad(int w, int h, int frames) { return double(padded(w)) * padded(h) * modelFrames(frames) / 1e6; }
inline double jobLoad(int w, int h, int frames, bool half) { return jobLoad(workSide(w, half), workSide(h, half), frames); }

// The longest range this crop can do in one generation.
inline int longestRange(int w, int h) {
  const int most = int(kMaxMpxFrames * 1e6 / (double(padded(w)) * padded(h)));
  return most < 1 ? 0 : (most - 1) / 8 * 8 + 1;
}
inline int longestRange(int w, int h, bool half) { return longestRange(workSide(w, half), workSide(h, half)); }

// As recipe.expected_seconds: about 8.5 minutes for 137 megapixel-frames on an M5 Max.
inline int expectedMinutes(double load, bool linear = false) {
  return std::max(1, int((60.0 + (linear ? 4.8 : 3.3) * load) / 60.0 + 0.5));
}

// Grows a w*h mask of 0 and 1 by r pixels, as a square: one pass across, then one down.
inline void growMask(std::vector<uint8_t>& m, int w, int h, int r) {
  if (r <= 0 || w <= 0 || h <= 0) return;
  const auto line = [r](uint8_t* p, int n, size_t step, std::vector<uint8_t>& out) {
    out.assign(size_t(n), 0);
    int last = -(r + 1);  // the last white pixel seen
    for (int i = 0; i < n; ++i) {
      if (p[size_t(i) * step]) last = i;
      if (i - last <= r) out[size_t(i)] = 1;
    }
    last = n + r;
    for (int i = n - 1; i >= 0; --i) {
      if (p[size_t(i) * step]) last = i;
      if (last - i <= r) out[size_t(i)] = 1;
    }
    for (int i = 0; i < n; ++i) p[size_t(i) * step] = out[size_t(i)];
  };
  std::vector<uint8_t> out;
  for (int y = 0; y < h; ++y) line(m.data() + size_t(y) * w, w, 1, out);
  for (int x = 0; x < w; ++x) line(m.data() + x, h, size_t(w), out);
}

// Render Start and Render End narrow [first, last]; 0 leaves that end as it is. False if nothing is left.
inline bool limitRange(int& first, int& last, int wantFirst, int wantLast) {
  if (wantFirst > 0 && wantFirst > first) first = wantFirst;
  if (wantLast > 0 && wantLast < last) last = wantLast;
  return last >= first;
}

}  // namespace ltxiv
