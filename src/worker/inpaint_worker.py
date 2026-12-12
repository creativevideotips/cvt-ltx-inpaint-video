# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at
# https://mozilla.org/MPL/2.0/.
"""LTX Inpaint Video worker: fills a moving hole over a range of frames. Runs in the LTX venv.

Built on Alpha Gen's worker (ltx_worker.py: Engine, Accel, Server), which loads the model, keeps it
resident and reports its steps. This file swaps the LoRA for the in/outpainting one and runs one
generation per job, as a single stage at the crop's real size:

  one-shot:  inpaint_worker.py --job JOB.json --model-dir M --embeddings E
  serve:     inpaint_worker.py --serve SOCKET --model-dir M --embeddings E [--host-pid N]
             Each connection sends the job as one JSON line and receives the output lines back.

A job is {"job_id", "picture", "matte", "clip", "seed", "precision", "model_dir", "unload"} and optionally
"prompt_embedding" and "input_color" (hdr.SPACES; the fill comes back in the same space). "picture" is the plugin's staged file (ltxag_worker/transport.py), the crop only; "matte"
is an .npy of the grown mask. The model's picture goes to "clip", (n,h,w,3) half floats. Output lines: info
<text>, step <k> <n>, clip <path> <seconds>, memory <peak allocated GB> <peak reserved GB>, done, error
<kind> <text>.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import ltx_worker  # noqa: E402
from ltxag_worker import transport  # noqa: E402
from ltxag_worker.log import Logger  # noqa: E402
from ltxiv_worker import hdr, memory, recipe  # noqa: E402

log = Logger("inpaint")

LORA_FILE = "ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors"
FRAME_RATE = ltx_worker.FRAME_RATE

_alpha_gen_paths = ltx_worker.model_paths_for


def model_paths_for(model_dir: str) -> dict:
    return {**_alpha_gen_paths(model_dir), "lora": f"{model_dir}/loras/{LORA_FILE}"}


ltx_worker.model_paths_for = model_paths_for  # the Engine looks it up here


def classify(exc: BaseException) -> tuple[str, str]:
    """As Alpha Gen's, and it knows our own limit, which torch reports as a plain RuntimeError."""
    if "MPS backend out of memory" in str(exc):
        return "oom", (f"the model asked for more than the {memory.MODEL_LIMIT_GB:.0f} GB it may use. Make the range or the crop "
                       "smaller")
    if "Cannot fit a DiffVAE decode tile" in str(exc):
        return "too_large", ("this crop is too large for the LTX decoder, which has less room in ACEScg and Linear sRGB. Use a "
                             "lower Crop Margin, a tighter mask or a smaller frame")
    return ltx_worker.classify(exc)


def to_unit(video) -> np.ndarray:  # noqa: ANN001 - a torch tensor
    v = video.float()
    if not video.dtype.is_floating_point or float(v.max()) > 1.5:
        v = v / 255.0
    return v.clamp(0.0, 1.0).numpy()


def linear_tiles(vae: str, w: int, h: int, n: int):  # noqa: ANN201
    """The decoder's tiles for float32. Its own plan is for 16-bit values, and for the doubled size the pipeline is
    given. Measured 2026-12-11, the decode alone at 1280x736 over 177 frames under a 44 GB limit: planned at the real
    size, half the budget runs out and a quarter fits."""
    from ltx_pipelines.utils import helpers

    return helpers.tiling_config_for_vae(vae, height=h, width=w, num_frames=n,
                                         free_bytes=helpers.activation_budget_bytes() // 4)


def run_model(engine, reference: np.ndarray, seed: int, emit, linear: bool = False) -> np.ndarray:  # noqa: ANN001
    """The IC-LoRA pass at the reference's own size (the pipeline's skip_stage_2). linear: the values are ACEScct,
    which need the VAE's full precision, as in LTX's HDR path."""
    torch = engine.torch
    vae_dtype = torch.float32 if linear else torch.bfloat16 if engine.fp16 else None
    n, h, w = reference.shape[:3]
    tiles = {"tiling_config": linear_tiles(engine.pipeline.video_decoder.checkpoint_path, w, h, n)} if linear else {}
    # A copy: from_numpy shares memory, and mul_ would change the caller's picture.
    ltx_worker.MemoryFrameSource.frames = torch.from_numpy(reference.copy()).float().mul_(255.0)
    engine._on_step = lambda k, steps: emit("step", k, steps)
    try:
        with torch.inference_mode():
            decoded, _, _ = engine.pipeline.stream_chunks(
                prompt="", seed=seed, height=h * 2, width=w * 2, num_frames=n, frame_rate=FRAME_RATE, images=[],
                video_conditioning=[(ltx_worker.MEMORY_REF, 1.0)], skip_stage_2=True,
                vae_dtype=vae_dtype, **tiles)
            video = torch.cat([c.video.to("cpu") for c in decoded], dim=0)
    finally:
        ltx_worker.MemoryFrameSource.frames = None
        engine._on_step = lambda k, steps: None
    return to_unit(video)


def encode_prompt(text: str, out: str, model_dir: str) -> int:
    """Child-process mode: run the text encoder once for a prompt, save, exit. Its own process, so its
    26 GB are really gone before the model needs them."""
    import torch
    from safetensors.torch import save_file

    from ltx_pipelines.utils.blocks import PromptEncoder
    from ltx_pipelines.utils.model_paths import ModelPaths

    paths = ltx_worker.model_paths_for(model_dir)
    model_paths = ModelPaths.from_split(transformer_path=paths["transformer"], text_encoder_path=paths["text_encoder"],
                                        video_vae_path=paths["video_vae"])
    encoder = PromptEncoder(model_paths, torch.bfloat16, ltx_worker.Accel(torch).device)
    with torch.inference_mode():
        (encoded,) = encoder([text])
    tensors = {"video_encoding": encoded.video_encoding, "attention_mask": encoded.attention_mask}
    if encoded.audio_encoding is not None:
        tensors["audio_encoding"] = encoded.audio_encoding
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = f"{out}.tmp{os.getpid()}"
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, tmp)  # no prompt in the file: logs and caches get shared
    os.replace(tmp, out)
    return 0


def load_encoding(path: str, engine):  # noqa: ANN001, ANN201
    from safetensors.torch import load_file

    from ltx_core.text_encoders.gemma.embeddings_processor import EmbeddingsProcessorOutput

    t = load_file(path, device=engine.accel.kind)
    if engine.fp16:
        t = {k: v.half() if v.is_floating_point() else v for k, v in t.items()}
    return EmbeddingsProcessorOutput(t["video_encoding"], t.get("audio_encoding"), t["attention_mask"])


def run_job(engine, job: dict, emit) -> None:  # noqa: ANN001
    picture = transport.read_frames(job["picture"])
    matte = np.load(job["matte"])
    n, h, w = matte.shape
    space = job.get("input_color", hdr.AS_IS)
    size = job.get("work_size", recipe.FULL)
    emit("info", f"{w}x{h} at {size} size, {n} frames, "
                 f"{recipe.load_of(recipe.work_side(w, size), recipe.work_side(h, size), n):.0f} Mpx-frames, mask covers {matte.mean():.1%}, "
                 f"seed {job['seed']}, {space}")
    engine.accel.reset_peaks()
    sampling = threading.Event()  # torch.mps has no peak statistics

    def sample() -> None:
        while not sampling.wait(0.25):
            engine.accel.sample()

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    # The pipeline asks for "", and gets whatever this holds: the job's prompt, then back to empty.
    encoder = engine.pipeline.prompt_encoder
    usual = encoder.output
    t0 = time.time()
    try:
        if job.get("prompt_embedding"):
            encoder.output = load_encoding(job["prompt_embedding"], engine)
            emit("info", "using the job's prompt")
        fill = recipe.make_fill(picture, matte, int(job["seed"]),
                                lambda ref, seed: run_model(engine, ref, seed, emit, space in hdr.LINEAR_SPACES), space,
                                job.get("work_size", recipe.FULL))
        tmp = f"{job['clip']}.tmp{os.getpid()}.npy"
        np.save(tmp, fill.astype(np.float16))
        os.replace(tmp, job["clip"])
    finally:
        encoder.output = usual
        sampling.set()
        sampler.join()
    emit("clip", job["clip"], f"{time.time() - t0:.1f}")
    peak_allocated, peak_reserved = engine.accel.peaks_gb()
    engine.accel.empty_cache()
    emit("memory", f"{peak_allocated:.1f}", f"{peak_reserved:.1f}")


class Server(ltx_worker.Server):
    """Alpha Gen's resident server, with this effect's job in place of the matte job."""

    def handle(self, conn) -> str:  # noqa: ANN001
        conn.settimeout(None)
        f = conn.makefile("rwb", buffering=0)

        def emit(*parts) -> None:  # noqa: ANN002
            try:
                f.write((" ".join(str(p) for p in parts) + "\n").encode())
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                raise ltx_worker.Cancelled() from exc

        try:
            job = json.loads(f.readline().decode() or "{}")
        except json.JSONDecodeError as exc:
            emit("error", "input", f"bad request: {exc}")
            return "ok"
        if job.get("ping"):
            emit("pong", self.a.precision, self.a.model_dir)
            return "ok"
        if job.get("precision") != self.a.precision or job.get("model_dir") != self.a.model_dir:
            emit("restart")
            return "restart"
        self.write_info("busy")
        log.job = job.get("job_id", "-")
        t0 = time.time()
        try:
            run_job(self.engine, job, emit)
            emit("done")
            log.info(f"job done in {time.time() - t0:.1f} s")
        except ltx_worker.Cancelled:
            log.warn("client disconnected mid-job; job abandoned")
        except Exception as exc:  # noqa: BLE001 - report everything to the client
            kind, msg = classify(exc)
            log.error(f"job failed: {kind} {msg}\n{traceback.format_exc()}")
            try:
                emit("error", kind, msg)
            except ltx_worker.Cancelled:
                pass
            job["unload"] = True  # a failed job leaves nothing in memory
        finally:
            log.job = "-"
            self.write_info("ready")
        return "unload" if job.get("unload", False) else "ok"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", help="one-shot: a job file")
    ap.add_argument("--serve", help="resident: a Unix socket path")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--embeddings", default="")
    ap.add_argument("--encode-prompt", help="child process: encode this prompt to --out, then exit")
    ap.add_argument("--out", help="with --encode-prompt")
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--host-pid", type=int, default=0, help="serve: exit when this process is gone")
    ap.add_argument("--idle-timeout", type=float, default=ltx_worker.IDLE_TIMEOUT_DEFAULT)
    a = ap.parse_args()
    import torch

    # torch's own limit is above what the Mac can spare: past this it reports out of memory, and the job fails
    # with a message where it could have taken the Mac down.
    working_set = torch.mps.recommended_max_memory() / memory.GB
    torch.mps.set_per_process_memory_fraction(min(1.0, memory.MODEL_LIMIT_GB / working_set))
    if a.encode_prompt:
        return encode_prompt(a.encode_prompt, a.out, a.model_dir)
    if a.serve:
        # The transformer (39 GB) is let go before the decode and read again for the next job, which takes about
        # 10 seconds. Kept, as it was up to cvt1.02, it left the decode only 20 GB of MODEL_LIMIT_GB.
        a.flame_pid, a.rebuild_transformer, a.frames_on_gpu = a.host_pid, True, False
        return Server(a).serve()
    if not a.job:
        ap.error("give --job or --serve")

    def emit(*parts) -> None:  # noqa: ANN002
        print(" ".join(str(p) for p in parts), flush=True)

    t0 = time.time()
    try:
        with open(a.job) as f:
            job = json.load(f)
        engine = ltx_worker.Engine(a.model_dir, a.embeddings, a.precision, emit, keep_transformer=False)
        emit("info", f"model ready after {time.time() - t0:.1f} s")
        run_job(engine, job, emit)
    except Exception as exc:  # noqa: BLE001 - report everything, with traceback
        kind, msg = classify(exc)
        emit("error", kind, msg)
        traceback.print_exc(file=sys.stdout)
        return 2
    emit("info", f"job finished in {time.time() - t0:.1f} s")
    emit("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
