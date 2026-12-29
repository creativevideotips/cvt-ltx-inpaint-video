# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at
# https://mozilla.org/MPL/2.0/.
"""The encoder repair gives what the LTX block itself gives on the CPU, where its average is right. Run it with
the LTX runtime's python; without torch and ltx_core it is skipped."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ltxag_worker import encoder  # noqa: E402

try:
    import torch
    from ltx_core.model.video_vae.sampling import SpaceToDepthDownsample
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs the LTX runtime")
class RepairTests(unittest.TestCase):
    def test_same_as_the_block_on_the_cpu(self):
        for stride, out in (((2, 1, 1), 16), ((1, 2, 2), 32)):  # groups of 1
            block = SpaceToDepthDownsample(3, 8, out, stride)
            self.assertEqual(block.group_size, 1)
            x = torch.randn(1, 8, 5 if stride[0] == 2 else 4, 8, 8)
            with torch.inference_mode():
                before = block(x)
                self.assertEqual(encoder.repair(torch.nn.Sequential(block)), 1)
                self.assertTrue(torch.equal(before, block(x)))

    def test_larger_groups_are_left_alone(self):
        block = SpaceToDepthDownsample(3, 8, 32, (2, 2, 2))
        self.assertEqual(encoder.repair(torch.nn.Sequential(block)), 0)


if __name__ == "__main__":
    unittest.main()
