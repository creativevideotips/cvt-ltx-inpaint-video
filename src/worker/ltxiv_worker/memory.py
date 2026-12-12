# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at
# https://mozilla.org/MPL/2.0/.
"""Keeps a job from using up the Mac's memory. Standard library only.

On 2026-12-10 LTX Still Motion jobs, started and killed in a loop, took a 128 GB Mac from 100 GB free to 13, and
it restarted. So there is: one LTX model in memory at a time, whichever LTX tool loaded it; enough memory free
before anything is loaded, with a reserve for the rest of the Mac; a hard limit on what the model may take (in
inpaint_worker.py); and a watch while it runs, which ends the job long before the Mac is in trouble.
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import threading
import time

GB = 1024 ** 3
JOB_GB = 42.0  # 38 to 41 GB measured, from 25 to 321 frames
RESERVE_GB = 12.0  # left for Fusion and the rest of the Mac. JOB_GB + RESERVE_GB matches plugin.cpp
MODEL_LIMIT_GB = 60.0  # Metal refuses the model more than this
FLOOR_GB = 10.0  # below this while a job runs, the job is ended
CRITICAL = 4  # kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical
CACHES = "~/.cache/ltx-*/run/worker.sock.json"


def available_from(vm_stat: str) -> float:
    """What can be handed out without compressing or swapping: free pages, and files that can be read again."""
    size = int(re.search(r"page size of (\d+) bytes", vm_stat)[1])
    pages = {k.strip(): int(v) for k, v in re.findall(r"^(.+?):\s+(\d+)\.", vm_stat, re.M)}
    return (pages["Pages free"] + pages["File-backed pages"] + pages["Pages purgeable"]) * size / GB


def available_gb() -> float:
    return available_from(subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=10).stdout)


def pressure() -> int:
    out = subprocess.run(["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True,
                         timeout=10).stdout
    return int(out) if out.strip().isdigit() else 1


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def loaded_models(own_socket: str, pattern: str = CACHES) -> tuple[list[str], float]:
    """The other LTX tools that hold a model now, and the memory our own resident one holds (which a new job
    uses again, so it counts as free)."""
    others, own = [], 0.0
    for path in glob.glob(os.path.expanduser(pattern)):
        try:
            with open(path) as f:
                info = json.load(f)
            if not _alive(int(info["pid"])):
                continue
        except (OSError, ValueError, KeyError):
            continue
        if os.path.realpath(path) == os.path.realpath(own_socket + ".json"):
            own = float(info.get("vram_gb") or 0.0)
        else:
            others.append(os.path.basename(os.path.dirname(os.path.dirname(path))).replace("-", " ").replace("ltx", "LTX"))
    return others, own


def check_room(own_socket: str, available=available_gb, models=loaded_models, wait: float = 20.0) -> None:  # noqa: ANN001
    """Raises with what to do unless a job can be loaded safely. Memory from a job that was just stopped takes a
    moment to come back, so this gives it some time."""
    deadline = time.time() + wait
    while True:
        others, own = models(own_socket)
        free = available() + own
        if not others and free >= JOB_GB + RESERVE_GB:
            return
        if time.time() >= deadline:
            break
        time.sleep(1.0)
    if others:
        raise RuntimeError(f"another LTX tool still has its model loaded ({', '.join(others)}). Two at once can use up "
                           "the Mac's memory. Press Release Memory there, or wait 5 minutes")
    raise RuntimeError(f"not enough free memory: {free:.0f} GB, and {JOB_GB + RESERVE_GB:.0f} GB is needed to be safe. "
                       "Purge Fusion's cache or close other apps, then press Process again")


class Watch:
    """Looks at the Mac's memory twice a second while a job runs. `reason` is set once it has to end; `stop` is
    called at that moment, from this thread, whatever the job is doing."""

    def __init__(self, stop, available=available_gb, level=pressure, every: float = 0.5) -> None:  # noqa: ANN001
        self.reason = ""
        self.lowest = float("inf")
        self._stop, self._available, self._level, self._every = stop, available, level, every
        self._over = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        low = 0
        while not self._over.wait(self._every):
            try:
                free, level = self._available(), self._level()
            except Exception:  # noqa: BLE001 - a failed reading is no reason to end a job, many in a row are
                low += 0.1
                free, level = float("inf"), 1
                if low < 2:
                    continue
            else:
                self.lowest = min(self.lowest, free)
                low = low + 1 if free < FLOOR_GB or level >= CRITICAL else 0
            if low >= 2:
                left = f"only {free:.0f} GB of memory was left" if free < float("inf") else "its memory could not be read"
                self.reason = (f"stopped to protect the Mac: {left}. Purge Fusion's cache, "
                               "close other apps, or make the range or the crop smaller")
                self._stop()
                return

    def close(self) -> None:
        self._over.set()
        self._thread.join(timeout=15)
