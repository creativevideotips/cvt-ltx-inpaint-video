# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at
# https://mozilla.org/MPL/2.0/.
"""Has Fusion render the node over a range, so the node can keep each frame as it is drawn.

  python -I -B inpaint_render.py <host> <node id> <token> <first> <last>
  python -I -B inpaint_render.py <host> <node id> --abort

The plugin starts it and waits for its last line: LTXIV RENDERED, or LTXIV PROBLEM and why.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ltxiv_worker import fusion_link  # noqa: E402


def main() -> int:
    host, node_id, token = sys.argv[1:4]
    if token == "--abort":
        fusion_link.abort(host, node_id)
        return 0
    lines, problem = fusion_link.render(host, node_id, token, int(sys.argv[4]), int(sys.argv[5]))
    problem = problem or next((line[8:] for line in lines if line.startswith("PROBLEM ")), "")
    print(f"LTXIV PROBLEM {problem}" if problem else "LTXIV RENDERED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
