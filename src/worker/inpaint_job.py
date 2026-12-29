# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at
# https://mozilla.org/MPL/2.0/.
"""One press of Process: runs outside the host, launched detached by the plugin.

  python -I -B inpaint_job.py <manifest.json> [--no-ui] [--stand-in]

It asks the resident worker for the model's picture (starting it if needed), saves that and the matte as EXR
sequences, adds the Loaders, Uncrops and Merge to the comp, shows the progress window, and keeps
<cache_root>/jobs/<job_id>.json current, which the plugin follows: state (running, done, failed, cancelled),
message, and when done the take's folder. The worker connection follows Alpha Gen's worker/job.py.

--stand-in fills the hole with flat grey, with no model, so the plumbing can be tested.
"""

from __future__ import annotations

import fcntl
import json
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ltxag_worker import oslayer  # noqa: E402
from ltxag_worker.log import Logger  # noqa: E402
from ltxiv_worker import exr, fusion_link, hdr, memory, prompt, recipe  # noqa: E402

log = Logger("job")
EOF_LINE = None


def mmss(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class Status:
    def __init__(self, root: str, job_id: str) -> None:
        self.path = os.path.join(root, "jobs", f"{job_id}.json")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def write(self, state: str, message: str = "", **fields) -> None:  # noqa: ANN003
        tmp = f"{self.path}.tmp{os.getpid()}"
        values = {"state": state, "message": message.replace('"', "'"), **{k: str(v) for k, v in fields.items()}}
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(values, f, ensure_ascii=False)  # the plugin's reader knows no \u escapes
        os.replace(tmp, self.path)


class Progress:
    """The window's line and bar. Loading the model and building the frames report nothing, so the bar follows
    the time a job of this size is expected to take."""

    def __init__(self, title: str, ui: bool, expected: float) -> None:
        self.win = oslayer.ProgressWindow(title, 560, ui)
        self.expected = expected
        self.t0 = time.time()
        self.run_t0 = 0.0  # when the model began
        self.note = "Starting"
        self.lock = threading.Lock()
        self.finished = False

    def text(self) -> tuple[float, str]:
        now = time.time()
        line = f"{self.note} · {mmss(now - self.t0)} elapsed"
        if not self.run_t0:
            return 0.0, line
        gone = now - self.run_t0
        left = self.expected - gone
        return min(gone / max(self.expected, 1.0), 0.97), line + (f" · about {mmss(left)} left" if left > 5 else "")

    def tick(self) -> None:
        frac, line = self.text()
        with self.lock:
            if self.finished or not self.win.shown or self.win.gone():
                return
            try:
                self.win.show(frac, line)
            except BrokenPipeError:
                pass

    def cancelled(self) -> bool:
        return not self.finished and self.win.gone()

    def check(self) -> None:
        if self.cancelled():
            raise KeyboardInterrupt

    def close(self) -> None:
        with self.lock:
            self.finished = True
        self.win.close(wait=5)


class Guard:
    """Ends whichever model process is running, from any thread, if memory runs low (see memory.py)."""

    def __init__(self) -> None:
        self.kill = None  # what to call; set while a model process runs
        self.watch = memory.Watch(self._stop)

    def _stop(self) -> None:
        log.error(f"memory watch: {self.watch.reason}")
        if self.kill:
            self.kill()

    def check(self) -> None:
        if self.watch.reason:
            raise RuntimeError(self.watch.reason)


class ResidentWorker:
    """Starts the resident worker when needed, then streams one job from it."""

    def __init__(self, m: dict, job: dict, progress: Progress, guard: Guard) -> None:
        guard.kill = self.kill
        self.guard = guard
        self.sock_path = m["worker_socket"]
        self.info_path = self.sock_path + ".json"
        self.m, self.progress = m, progress
        self.lines: queue.Queue = queue.Queue()
        self.server_pid = 0
        self.proc = None
        for _ in range(3):
            self._ensure_server()
            conn = self._connect()
            f = conn.makefile("rb")
            try:
                conn.sendall((json.dumps(job) + "\n").encode())
                first = f.readline().decode().rstrip("\n")
            except (BrokenPipeError, ConnectionResetError):
                first = ""
            if first in ("restart", ""):
                log.info("the resident worker has other settings or exited; starting another")
                conn.close()
                if self.proc is not None:
                    self.proc.wait(timeout=60)
                    self.proc = None
                else:
                    deadline = time.time() + 60
                    while pid_alive(self.server_pid) and time.time() < deadline:
                        time.sleep(0.2)
                continue
            self.lines.put(first)

            def pump() -> None:
                for raw in f:
                    self.lines.put(raw.decode().rstrip("\n"))
                self.lines.put(EOF_LINE)

            self.conn = conn
            threading.Thread(target=pump, daemon=True).start()
            return
        raise RuntimeError("could not get a resident worker with matching settings")

    def _info(self) -> dict:
        try:
            with open(self.info_path) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}

    def _ensure_server(self) -> None:
        os.makedirs(os.path.dirname(self.sock_path), exist_ok=True)
        with open(self.sock_path + ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            info = self._info()
            if info.get("pid") and pid_alive(info["pid"]) and info.get("state") in ("loading", "ready", "busy"):
                self.server_pid = info["pid"]
                log.info(f"reusing resident worker pid {self.server_pid}")
                return
            m = self.m
            cmd = [m["worker_python"], "-I", "-B", m["worker"], "--serve", self.sock_path, "--precision", m["precision"],
                   "--host-pid", str(m.get("host_pid", 0)), "--model-dir", m["model_dir"], "--embeddings", m["embeddings"]]
            out = open(os.path.join(os.path.dirname(self.sock_path), "worker.out"), "w")
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                         start_new_session=True)  # outlives this job, to stay loaded
            out.close()
            self.server_pid = self.proc.pid
            log.info(f"started resident worker pid {self.server_pid}")
            deadline = time.time() + 120
            while time.time() < deadline and self._info().get("pid") != self.server_pid:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"the worker exited at start (exit {self.proc.returncode}); see run/worker.out")
                time.sleep(0.2)

    def _alive(self) -> bool:
        if self.proc is not None and self.proc.pid == self.server_pid:
            return self.proc.poll() is None  # a killed child stays a zombie until reaped
        return pid_alive(self.server_pid)

    def _connect(self) -> socket.socket:
        deadline = time.time() + 900
        while time.time() < deadline:
            if self.guard.watch.reason:
                self.kill()
                self.guard.check()
            if self.progress.cancelled():
                self.kill()  # half loaded, it would go on to fill the memory
                raise KeyboardInterrupt
            info = self._info()
            if info.get("state") == "failed":
                raise RuntimeError(f"the worker failed to load: {info.get('message')}")
            if self.server_pid and not self._alive():
                raise RuntimeError("the worker died while loading; see run/worker.out")
            if info.get("state") == "loading":
                self.progress.note = "Loading the model"
            elif info.get("state") == "busy":
                self.progress.note = "Waiting for another job"
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(self.sock_path)
                return s
            except (FileNotFoundError, ConnectionRefusedError):
                s.close()
                time.sleep(0.3)
        raise RuntimeError("timed out waiting for the worker")

    def kill(self) -> None:
        """Cancel must really free the GPU, so the worker goes, and the next Process reloads it."""
        if not self.server_pid:
            return
        try:
            os.killpg(self.server_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        deadline = time.time() + 10
        while self._alive() and time.time() < deadline:
            time.sleep(0.1)


class StandIn:
    """No model: runs the real recipe with a flat grey fill, for testing the plumbing."""

    def __init__(self, job: dict) -> None:
        self.lines: queue.Queue = queue.Queue()

        def run() -> None:
            import numpy as np

            from ltxag_worker import transport

            try:
                fill = recipe.make_fill(transport.read_frames(job["picture"]), np.load(job["matte"]), job["seed"],
                                        lambda ref, _seed: np.where((ref == recipe.GREEN).all(-1, keepdims=True),
                                                                    np.float32(0.5), ref),
                                        job["input_color"], job.get("work_size", recipe.FULL))
                np.save(job["clip"], fill.astype(np.float16))
                self.lines.put(f"clip {job['clip']} 0.1")
                self.lines.put("done")
            except Exception as exc:  # noqa: BLE001 - becomes the job's failure
                self.lines.put(f"error internal {exc}")
            self.lines.put(EOF_LINE)

        threading.Thread(target=run, daemon=True).start()

    def kill(self) -> None:
        pass


def stop_idle_worker(socket_path: str) -> None:
    """Makes room. A worker that is busy with another job is left alone."""
    try:
        with open(socket_path + ".json") as f:
            info = json.load(f)
    except (OSError, json.JSONDecodeError):
        return
    if info.get("state") == "ready" and info.get("pid") and pid_alive(info["pid"]):
        log.info(f"unloading the idle model before encoding the prompt (pid {info['pid']})")
        os.kill(info["pid"], signal.SIGTERM)
        deadline = time.time() + 30
        while pid_alive(info["pid"]) and time.time() < deadline:
            time.sleep(0.2)


def encode_prompt(m: dict, text: str, path: str, progress: Progress, guard: Guard) -> None:
    """Runs the text encoder in its own process. Raises if it fails; KeyboardInterrupt on Cancel."""
    stop_idle_worker(m["worker_socket"])  # never two models at once
    progress.note = "Reading the prompt (each new prompt once)"
    t0 = time.time()
    logs = os.path.join(os.path.dirname(m["worker_socket"]), "prompt.out")
    os.makedirs(os.path.dirname(logs), exist_ok=True)
    with open(logs, "w") as out:
        proc = subprocess.Popen([m["worker_python"], "-I", "-B", m["worker"], "--model-dir", m["model_dir"],
                                 "--encode-prompt", text, "--out", path], stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT)
        guard.kill = proc.kill
        while proc.poll() is None:
            if progress.cancelled():
                proc.kill()
                proc.wait()
                raise KeyboardInterrupt
            time.sleep(0.2)
    guard.kill = None
    guard.check()
    if proc.returncode != 0 or not os.path.exists(path):
        raise RuntimeError(f"could not read the prompt (exit {proc.returncode}); see run/prompt.out")
    log.info(f"prompt encoded in {time.time() - t0:.1f} s: {path}")


def fill_writer(m: dict) -> tuple:
    """(write(path, rgb, metadata), "") for the fill as DWAA level 45, or the ZIP writer and why. Never raises.

    The OpenEXR package comes from the runtime, this effect's own folder, or LTX Inpaint Still's if it is there; else it is
    installed in our own on first use (cvt1.20). A job with "fill_format": "zip" (the tests) gets exact pixels."""
    if m.get("fill_format") == "zip":
        return exr.write_exr, ""
    own = os.path.join(m["cache_root"], "pylib")
    shared = os.path.expanduser("~/.cache/ltx-inpaint-still/pylib")
    library = shared if not os.path.isdir(own) and os.path.isdir(shared) else own
    try:
        openexr, why = exr.load_openexr(library, os.path.join(m.get("model_dir", ""), "runtime", "bin", "uv"))
    except Exception as exc:  # noqa: BLE001 - the take is made; this only decides its saved format
        openexr, why = None, str(exc)[:120]
    if openexr is None:
        return exr.write_exr, why
    return lambda path, rgb, metadata: exr.write_dwaa(openexr, path, rgb, exr.DWAA_LEVEL, metadata), ""


def save_take(take: str, clip, matte, start: int, metadata: dict, progress: Progress, write_fill=exr.write_exr) -> None:  # noqa: ANN001
    """The model's picture as it is, and the matte in every channel (a Merge's mask reads alpha). The matte is
    always ZIP: exact, and tiny anyway."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    os.makedirs(take)
    last = start + len(matte) - 1

    def one(i: int) -> None:
        write_fill(recipe.frame_file(take, "fill", start + i, last), clip[i], metadata)
        m = matte[i].astype(np.float16)
        exr.write_exr(recipe.frame_file(take, "matte", start + i, last), np.repeat(m[..., None], 3, axis=2), metadata, alpha=m)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for done, _ in enumerate(pool.map(one, range(len(matte))), 1):
            progress.note = f"Saving frame {done} of {len(matte)}"
            if progress.cancelled():
                pool.shutdown(wait=True, cancel_futures=True)
                raise KeyboardInterrupt


def only_job(cache_root: str):  # noqa: ANN201
    """Held until this process ends. A second job would wait behind the first with its pictures staged, and after a
    Cancel it would load the model again at once."""
    path = os.path.join(cache_root, "run", "job.lock")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    held = open(path, "w")
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        held.close()
        raise RuntimeError("another LTX Inpaint Video job is running: wait for it, or press Cancel in its window") from None
    return held


def run(m: dict, status: Status, progress: Progress, guard: Guard, stand_in: bool, scratch: list[str]) -> tuple[str, str]:
    """The whole job. Returns the take's folder and the message. Raises KeyboardInterrupt on Cancel."""
    import numpy as np

    from ltxag_worker import transport

    t0 = time.time()
    start, count = int(m["start"]), int(m["count"])
    if start < 0:
        raise ValueError("the range starts before frame 0, and files can't be numbered that way: start at 0 or later")
    where = None
    name = recipe.take_name(m["name"], "")
    if m.get("folder") and not stand_in:
        where = fusion_link.locate(m.get("host", "fusion"), m.get("node_id", ""), m["folder"])
        log.info(f"the take goes to {where['folder']} (as asked: {where['wanted']}); comp '{where['comp_name']}'; "
                 f"problem: {where['problem'] or 'none'}")
        name = recipe.take_name(m["name"], where["comp_name"])
    progress.note = "Growing the mask"
    mask = transport.read_frames(m["mask"])[..., 0] > 0.5
    if len(mask) != count:
        raise ValueError(f"{len(mask)} frames were read, {count} were asked for")
    matte = recipe.grow(mask, int(m["grow"]), int(m["grow_frames"]))
    notes = []
    space = m.get("input_color", hdr.AS_IS)
    if space not in hdr.SPACES:
        raise ValueError(f"unknown Input Color '{space}'")
    if space == hdr.AS_IS and recipe.looks_linear(transport.read_frames_range(m["picture"], 0, 1)):
        notes.append("The picture has values well above 1, so it may be linear. If it is ACEScg, set Input Color to ACEScg "
                     "and press Process again.")
    h, w = matte.shape[1:]
    size = m.get("work_size", recipe.FULL)
    if size not in (recipe.FULL, recipe.HALF):
        raise ValueError(f"unknown Work Size '{size}'")
    # cvt1.15: black under the mask, as the Outpaint Canvas leaves it, is a new edge: the take is named LTXOutpaint.
    picks = list(range(0, count, max(1, count // 8)))[:8]  # a few frames, never the whole range in memory
    sample = np.concatenate([transport.read_frames_range(m["picture"], i, 1) for i in picks])
    take_kind = recipe.OUTPAINT if recipe.is_outpaint(sample, mask[picks], every=1) else recipe.INPAINT
    del sample
    log.info(f"start: frames {start}+{count}, crop {w}x{h} at {m['box']} of {m['frame']}, {size} size, "
             f"{recipe.load_of(recipe.work_side(w, size), recipe.work_side(h, size), count):.0f} Mpx-frames, "
             f"grow {m['grow']} px {m['grow_frames']} frames, mask covers {matte.mean():.1%}, seed {m['seed']}, {space}, "
             f"{'outpaint' if take_kind == recipe.OUTPAINT else 'inpaint'}")
    folder = os.path.dirname(m["picture"])
    job = {"job_id": m["job_id"], "picture": m["picture"], "seed": int(m["seed"]), "precision": m["precision"],
           "model_dir": m["model_dir"], "input_color": space, "work_size": size, "matte": os.path.join(folder, f"ltxiv_job_{m['job_id']}_matte.npy"),
           "clip": os.path.join(folder, f"ltxiv_job_{m['job_id']}_clip.npy")}
    scratch += [job["matte"], job["clip"]]
    np.save(job["matte"], matte)
    text = prompt.clean(m.get("prompt", ""))
    if text and not stand_in:
        job["prompt_embedding"] = prompt.embedding_path(m.get("work_root") or m["cache_root"], text, m["model_dir"])
        log.info(f"prompt: {len(text)} characters")  # support logs get sent to people; the words stay out
        if not os.path.exists(job["prompt_embedding"]):
            progress.note = "Checking memory"
            memory.check_room(m["worker_socket"])
            encode_prompt(m, text, job["prompt_embedding"], progress, guard)
    progress.check()
    if not stand_in:
        progress.note = "Checking memory"
        memory.check_room(m["worker_socket"])
        guard.check()
    worker = StandIn(job) if stand_in else ResidentWorker(m, job, progress, guard)
    progress.run_t0 = time.time()
    progress.note = "Getting the model ready"
    made = False
    while True:
        if progress.cancelled():
            log.info("cancel pressed: stopping the worker")
            worker.kill()
            raise KeyboardInterrupt
        try:
            line = worker.lines.get(timeout=0.2)
        except queue.Empty:
            continue
        if line is EOF_LINE:
            guard.check()
            if not made:
                raise RuntimeError("the worker ended without a result")
            break
        kind = line.split(" ", 1)[0]
        if kind == "step":
            k, steps = (int(v) for v in line.split()[1:3])
            progress.note = f"Filling, step {k} of {steps}" if k < steps else "Building the frames"
            status.write("running", progress.note)
        elif kind == "done":
            made = True
            break
        elif kind == "error":
            raise RuntimeError(line[6:])
        elif kind in ("info", "memory", "clip"):
            log.info(f"worker: {line}")
        else:
            log.warn(f"worker output: {line}")
    guard.kill = None  # only saving is left
    log.info(f"lowest free memory during the job: {guard.watch.lowest:.0f} GB")
    clip = np.load(job["clip"], mmap_mode="r")
    folders = [m["out_dir"]] + ([where["folder"]] if where else [])
    take = os.path.join(m["out_dir"], recipe.take_folder(name, recipe.next_version(folders, name, take_kind), take_kind))
    metadata = {"cvtSeed": str(m["seed"]), "cvtCrop": ",".join(str(v) for v in m["box"]),
                "cvtMaskGrow": f"{m['grow']} px, {m['grow_frames']} frames", "cvtInputColor": space, "cvtWorkSize": size}
    # cvt1.17: in ACEScg and Linear sRGB the model's color error is a gain; it is measured and given to the comp.
    gains = None
    if space in hdr.LINEAR_SPACES:
        status.write("running", "Matching color")
        gains = recipe.color_match(lambda i: transport.read_frames_range(m["picture"], i, 1)[0], clip, matte)
        log.info(f"color match: {gains if gains else 'not measured, too little real picture around the hole'}")
        if gains:
            metadata["cvtColorMatch"] = ",".join(f"{g:.4f}" for g in gains)
    status.write("running", "Saving")
    os.makedirs(m["out_dir"], exist_ok=True)
    write_fill, why_zip = fill_writer(m)
    if why_zip:
        log.info(f"fill saved as ZIP: {why_zip}")
        notes.append(f"Saved as ZIP, not DWAA: {why_zip}.")
    try:
        save_take(take, clip, matte, start, metadata, progress, write_fill)
    except BaseException:
        shutil.rmtree(take, ignore_errors=True)  # a cancelled or failed job leaves nothing half done
        raise
    if where:  # never fails the job: the take is made
        progress.note = "Adding the Loaders"
        take, note = fusion_link.deliver(where, m.get("host", "fusion"), m.get("node_id", ""), take, start, count,
                                         (m["box"][0], m["box"][1]), (m["frame"][0], m["frame"][1]),
                                         outpaint=take_kind == recipe.OUTPAINT, gains=gains)
        log.info(f"delivered: {take}; {note or 'all as asked'}")
        if note:
            notes.append(note)
    if m.get("cache_note"):
        notes.append(m["cache_note"])
    message = (f"Made {os.path.basename(take)}: {count} frames from {start}, {w}x{h}"
               f"{' at half size' if size == recipe.HALF else ''}, in {mmss(time.time() - t0)}.")
    return take, " ".join([message] + notes)


def main() -> int:
    os.umask(0o022)  # Resolve starts this with umask 000, which would leave files anyone can change
    manifest_path = sys.argv[1]
    ui, stand_in = "--no-ui" not in sys.argv, "--stand-in" in sys.argv
    with open(manifest_path, encoding="utf-8") as f:
        m = json.load(f)
    log.node, log.job = m.get("node_id", "-"), m["job_id"]
    status = Status(m["cache_root"], m["job_id"])
    status.write("running", "Starting")
    progress = Progress(m.get("title", "LTX Inpaint Video"), ui,
                        recipe.expected_seconds(recipe.load_of(m["box"][2], m["box"][3], int(m["count"])),
                                                m.get("input_color") in hdr.LINEAR_SPACES))
    ticking = threading.Event()

    def tick() -> None:
        while not ticking.wait(0.5):
            progress.tick()

    threading.Thread(target=tick, daemon=True).start()
    scratch = [m["picture"], m["mask"], manifest_path]
    state, message, take = "failed", "", ""
    guard = None
    try:
        lock = only_job(m["cache_root"])  # noqa: F841 - held while this process lives
        guard = Guard()
        take, message = run(m, status, progress, guard, stand_in, scratch)
        state = "done"
    except KeyboardInterrupt:
        state, message = "cancelled", "cancelled"
    except Exception as exc:  # noqa: BLE001 - becomes the job's failure
        log.error(f"{type(exc).__name__}: {exc}")
        message = str(exc)
    if guard:
        guard.watch.close()
    ticking.set()
    progress.close()
    for path in scratch:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
    status.write(state, message, take=take)
    log.info(f"end: {state} {message}")
    if state == "failed":
        oslayer.message("error", "LTX Inpaint Video", f"Processing failed: {message}", 420, ui)
    return 0 if state == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
