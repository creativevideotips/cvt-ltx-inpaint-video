# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at
# https://mozilla.org/MPL/2.0/.
"""A repair for the LTX video encoder on Apple GPUs, applied in this process only (the LTX runtime is not changed).

The encoder's SpaceToDepthDownsample block averages its channels in groups of `group_size`. One block has groups
of 1, where the average is the value itself, but torch's mean over a dimension of size 1 on "mps" can return
memory left over from earlier work (found 2026-12-29: up to 94% of the values wrong, not on every run). In LTX
Extend Edit it was seen as a faint second copy of the picture. The same file is in all three tools."""

from __future__ import annotations

import types


def _downsample(self, x, causal: bool = True):  # noqa: ANN001, ANN202
    """SpaceToDepthDownsample.forward for groups of 1: the same sums without the average."""
    import torch
    from einops import rearrange

    p1, p2, p3 = self.stride
    if p1 == 2:
        x = torch.cat([x[:, :, :1, :, :], x], dim=2)  # duplicate first frames for padding
    fold = "b c (d p1) (h p2) (w p3) -> b (c p1 p2 p3) d h w"
    skip = rearrange(x, fold, p1=p1, p2=p2, p3=p3)
    return rearrange(self.conv(x, causal=causal), fold, p1=p1, p2=p2, p3=p3) + skip


def repair(encoder) -> int:  # noqa: ANN001
    """Give the blocks with groups of 1 the forward above. Returns how many were changed."""
    changed = 0
    for module in encoder.modules():
        if type(module).__name__ == "SpaceToDepthDownsample" and module.group_size == 1:
            module.forward = types.MethodType(_downsample, module)
            changed += 1
    return changed
