# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at
# https://mozilla.org/MPL/2.0/.
"""Tests with no model and no host: python -B tests/test_inpaint.py (from worker/, in the LTX venv)."""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from functools import partial
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.dirname(HERE)
sys.path.insert(0, WORKER)
import numpy as np  # noqa: E402

from ltxag_worker import transport  # noqa: E402
from ltxiv_worker import exr, fusion_link, hdr, memory, prompt, recipe  # noqa: E402


def stage(path: str, frames: np.ndarray) -> None:
    n, h, w, c = frames.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIIIII", b"LTXA", 1, w, h, n, c))
        f.write(frames.astype("<f2").tobytes())


class Recipe(unittest.TestCase):
    def test_size(self):
        self.assertAlmostEqual(recipe.load_of(832, 512, 321), 136.7, 1)
        self.assertLess(recipe.load_of(1920, 1080, 81), recipe.MAX_MPX_FRAMES)
        self.assertGreater(recipe.load_of(1920, 1080, 82), recipe.MAX_MPX_FRAMES)

    def test_matches_the_plugin(self):
        with open(os.path.join(WORKER, "..", "ofx", "src", "job_size.h"), encoding="utf-8") as f:
            header = f.read()
        self.assertEqual(float(re.search(r"kMaxMpxFrames = ([\d.]+)", header)[1]), recipe.MAX_MPX_FRAMES)
        self.assertEqual(int(re.search(r"kHoleMargin = (\d+)", header)[1]), recipe.HOLE_MARGIN)

    def test_grow(self):
        mask = np.zeros((7, 20, 30), bool)
        mask[3, 10, 15] = True
        got = recipe.grow(mask, 2, 1)
        want = np.zeros_like(got)
        want[2:5, 8:13, 13:18] = 1
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(recipe.grow(mask, 0, 0), mask)

    def test_the_model_sees_green_and_its_picture_comes_back_untouched(self):
        rng = np.random.default_rng(1)
        picture = rng.random((10, 70, 90, 3), np.float32).astype(np.float16)
        matte = np.zeros((10, 70, 90), np.float32)
        matte[4, 30:40, 40:50] = 1
        seen = {}

        def model(reference, seed):  # noqa: ANN001, ANN202
            seen["ref"], seen["seed"] = reference.copy(), seed
            return np.random.default_rng(2).random(reference.shape, np.float32)

        fill = recipe.make_fill(picture, matte, 43, model)
        ref = seen["ref"]
        self.assertEqual((ref.shape, seen["seed"]), ((17, 96, 96, 3), 43))  # 8k+1 frames, sides in 32s
        top, left = 13, 3
        inside = ref[:10, top:top + 70, left:left + 90]
        green = (inside == recipe.GREEN).all(-1)
        want = np.zeros_like(green)
        want[4, 24:46, 34:56] = True  # the matte and 6 pixels more
        np.testing.assert_array_equal(green, want)
        np.testing.assert_array_equal(inside[~want], picture.astype(np.float32)[~want])
        np.testing.assert_array_equal(
            fill, np.random.default_rng(2).random(ref.shape, np.float32)[:10, top:top + 70, left:left + 90])

    def test_half_size(self):
        """cvt1.15: the model sees the reference at half size, and its picture comes back at the crop's size."""
        picture = np.full((9, 70, 91, 3), 0.25, np.float32)
        matte = np.zeros((9, 70, 91), np.float32)
        matte[:, 0:20, :] = 1  # a band along the top, as an outpaint of one edge
        seen = {}

        def model(reference, seed):  # noqa: ANN001, ANN202
            seen["ref"] = reference.copy()
            return np.where((reference == recipe.GREEN).all(-1, keepdims=True), np.float32(0.75), reference)

        fill = recipe.make_fill(picture, matte, 43, model, size=recipe.HALF)
        self.assertEqual(seen["ref"].shape, (9, 64, 64, 3))  # 35x46 padded to 32s
        self.assertEqual(fill.shape, (9, 70, 91, 3))
        np.testing.assert_allclose(fill[:, :10], 0.75, atol=1e-4)  # the band (grown 6) is the model's
        np.testing.assert_allclose(fill[:, 40:], 0.25, atol=1e-4)  # the picture far from it comes back as it was
        self.assertEqual(recipe.halve(np.ones((1, 5, 7, 3), np.float32)).shape, (1, 3, 4, 3))
        tiny = np.zeros((1, 4, 4), np.float32)
        tiny[0, 3, 3] = 1
        self.assertEqual(recipe.halve_mask(tiny)[0, 1, 1], 1.0)  # one masked pixel masks its whole block
        self.assertEqual(recipe.work_side(1081, recipe.HALF), 541)
        with self.assertRaises(ValueError):  # the limit counts the half size
            recipe.make_fill(np.zeros((321, 1700, 1700, 3), np.float16), np.ones((321, 1700, 1700), np.float32), 1,
                             model, size=recipe.HALF)

    def test_color_match(self):
        """cvt1.17: the gains that take the fill back to the plate, measured away from the hole."""
        rng = np.random.default_rng(5)
        plate = (rng.random((6, 60, 80, 3), np.float32) * 0.5 + 0.05)
        matte = np.zeros((6, 60, 80), np.float32)
        matte[:, 40:] = 1
        fill = plate * np.array([1.33, 1.09, 0.84], np.float32)
        fill[:, 30:] = 0.9  # whatever the model made in and near the hole is not looked at
        gains = recipe.color_match(lambda i: plate[i], fill, matte)
        np.testing.assert_allclose(gains, (1 / 1.33, 1 / 1.09, 1 / 0.84), rtol=1e-3)
        self.assertIsNone(recipe.color_match(lambda i: plate[i], fill, np.ones_like(matte)))  # nothing real to measure
        self.assertIsNone(recipe.color_match(lambda i: plate[i], fill * 9, matte))  # out of range

    def test_outpaint_is_noticed(self):
        picture = np.random.default_rng(4).random((12, 40, 60, 3), np.float32) + 0.1
        mask = np.zeros((12, 40, 60), bool)
        mask[:, 30:, :] = True
        self.assertFalse(recipe.is_outpaint(picture, mask))  # something there under the mask: a removal
        picture[:, 30:, :] = 0
        self.assertTrue(recipe.is_outpaint(picture, mask))  # black under it, as the Outpaint Canvas leaves it
        self.assertFalse(recipe.is_outpaint(picture, np.zeros_like(mask)))
        self.assertEqual(recipe.take_folder("sh010", 2, recipe.OUTPAINT), "sh010_LTXOutpaint_v002")

    def test_refuses(self):
        picture, matte = np.zeros((9, 64, 64, 3), np.float16), np.zeros((9, 64, 64), np.float32)
        with self.assertRaisesRegex(ValueError, "empty"):
            recipe.make_fill(picture, matte, 1, None)
        big = np.ones((90, 1, 1), np.float32)
        with self.assertRaisesRegex(ValueError, "limit is 170"):
            recipe.make_fill(np.broadcast_to(np.float16(0), (90, 1080, 1920, 3)), np.broadcast_to(big, (90, 1080, 1920)), 1, None)

    def test_linear_is_noticed(self):
        sdr = np.full((1, 50, 50, 3), 0.9, np.float16)
        self.assertFalse(recipe.looks_linear(sdr))
        bright = sdr.copy()
        bright[:, :10] = 4.0
        self.assertTrue(recipe.looks_linear(bright))

    def test_acescct_is_the_published_curve(self):
        grey = np.full((1, 1, 1, 3), 0.18, np.float32)
        self.assertAlmostEqual(float(hdr.to_acescct(grey, hdr.ACESCG).flat[0]), 0.4135884, 5)
        self.assertEqual(float(hdr.to_acescct(grey * -1, hdr.ACESCG).flat[0]), np.float32(hdr._B_LIN))
        np.testing.assert_allclose(hdr.ACESCG_TO_SRGB @ hdr.SRGB_TO_ACESCG, np.eye(3), atol=1e-5)

    def test_linear_pictures_come_back_in_their_own_space(self):
        rng = np.random.default_rng(5)
        picture = (rng.random((9, 64, 64, 3), np.float32) ** 3 * 20.0).astype(np.float16)  # well above 1
        matte = np.zeros((9, 64, 64), np.float32)
        matte[4, 30:34, 30:34] = 1
        hole = recipe.grow(matte, recipe.HOLE_MARGIN) > 0
        for space in hdr.LINEAR_SPACES:
            seen = {}

            def model(reference, seed):  # noqa: ANN001, ANN202
                seen["ref"] = reference  # noqa: B023
                return reference

            fill = recipe.make_fill(picture, matte, 1, model, space)
            self.assertTrue(0.0 <= seen["ref"].min() and seen["ref"].max() <= 1.0)
            self.assertTrue((seen["ref"][hole] == recipe.GREEN).all())  # not converted: the LoRA knows it as it is
            np.testing.assert_allclose(fill[~hole], picture.astype(np.float32)[~hole], rtol=2e-3, atol=2e-3)

    def test_input_color_matches_the_plugin(self):
        with open(os.path.join(WORKER, "..", "ofx", "src", "plugin.cpp"), encoding="utf-8") as f:
            ids = re.search(r"kColorIds\[\] = \{(.*?)\}", f.read())[1]
        self.assertEqual(tuple(re.findall(r'"(.*?)"', ids)), hdr.SPACES)

    def test_names(self):
        self.assertEqual(recipe.take_name("legs", "sh 010-a"), "legs_sh_010_a")
        self.assertEqual(recipe.take_name("", ""), "shot")
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(recipe.next_version([d, d + "/none"], "sh010"), 1)
            os.makedirs(os.path.join(d, "sh010_LTXInpaint_v004"))
            os.makedirs(os.path.join(d, "sh010_LTXInpaint_v006.part"))
            os.makedirs(os.path.join(d, "legs_sh010_LTXInpaint_v009"))
            self.assertEqual(recipe.next_version([d], "sh010"), 7)
        self.assertEqual(recipe.frame_file("/a/sh010_LTXInpaint_v001", "fill", 1001),
                         "/a/sh010_LTXInpaint_v001/sh010_LTXInpaint_v001_fill.1001.exr")
        self.assertTrue(recipe.frame_file("/a", "fill", 9999, 10002).endswith("_fill.09999.exr"))

    def test_prompt_key_ignores_line_breaks(self):
        self.assertEqual(prompt.clean(" a street\nat  night "), "a street at night")


class Job(unittest.TestCase):
    """The whole job with the stand-in model."""

    def run_job(self, d: str, scale: float = 1.0, **changes) -> tuple[int, dict]:  # noqa: ANN003
        n, h, w = 12, 64, 96
        self.picture = np.random.default_rng(3).random((n, h, w, 3), np.float32) * np.float32(scale)
        self.picture = self.picture.astype(np.float16)
        self.mask = np.zeros((n, h, w, 1), np.float16)
        self.mask[5, 30:34, 40:44] = 1
        stage(d + "/p.bin", self.picture)
        stage(d + "/m.bin", self.mask)
        m = {"job_id": "t1", "node_id": "n", "picture": d + "/p.bin", "mask": d + "/m.bin", "start": 1001, "count": n,
             "box": [100, 200, w, h], "frame": [1920, 1080], "grow": 3, "grow_frames": 2, "seed": 43, "prompt": "",
             "name": "legs", "folder": "Comp:/x", "out_dir": d + "/takes", "work_root": d, "cache_note": "",
             "cache_root": d, "model_dir": d, "precision": "bf16", "title": "t", "fill_format": "zip", **changes}
        with open(d + "/job.json", "w") as f:
            json.dump(m, f)
        done = subprocess.run([sys.executable, "-I", "-B", WORKER + "/inpaint_job.py", d + "/job.json", "--no-ui", "--stand-in"],
                              capture_output=True, text=True, timeout=120)
        with open(d + "/jobs/t1.json") as f:
            return done.returncode, json.load(f)

    def test_makes_both_sequences(self):
        with tempfile.TemporaryDirectory() as d:
            code, status = self.run_job(d)
            self.assertEqual((code, status["state"]), (0, "done"), status)
            take = status["take"]
            self.assertEqual(os.path.basename(take), "legs_LTXInpaint_v001")
            self.assertEqual(len(os.listdir(take)), 24)
            fill, meta = exr.read_exr(recipe.frame_file(take, "fill", 1006))
            matte, alpha, _ = exr.read_exr_with_alpha(recipe.frame_file(take, "matte", 1006))
            self.assertEqual(meta["cvtCrop"], "100,200,96,64")
            hole = np.zeros((64, 96), bool)
            hole[27 - 6:37 + 6, 37 - 6:47 + 6] = True
            np.testing.assert_array_equal(fill[~hole], self.picture[5].astype(np.float32)[~hole])
            self.assertTrue((fill[hole] == 0.5).all())
            want = np.zeros((64, 96), np.float32)
            want[27:37, 37:47] = 1
            np.testing.assert_array_equal(alpha, want)
            np.testing.assert_array_equal(matte[..., 0], want)
            for frame, there in ((1003, False), (1004, True), (1008, True), (1009, False)):  # 2 frames either side
                self.assertEqual(exr.read_exr_with_alpha(recipe.frame_file(take, "matte", frame))[1].any(), there, frame)
            self.assertEqual(sorted(os.listdir(d)), ["jobs", "run", "takes"])  # the staged files are gone

    def test_fill_is_dwaa_and_matte_stays_exact(self):
        """cvt1.20"""
        OpenEXR, why = exr.load_openexr(os.path.expanduser("~/.cache/ltx-inpaint-still/pylib"), "")
        if why:
            self.skipTest(f"no OpenEXR package: {why}")
        with tempfile.TemporaryDirectory() as d:
            code, status = self.run_job(d, fill_format="dwaa")
            self.assertEqual((code, status["state"]), (0, "done"), status)
            self.assertNotIn("ZIP", status["message"])
            with OpenEXR.File(recipe.frame_file(status["take"], "fill", 1006)) as f:
                header, rgb = dict(f.header()), np.array(f.channels()["RGB"].pixels, np.float32)
            self.assertEqual(header["compression"], OpenEXR.DWAA_COMPRESSION)
            self.assertEqual((header["cvtCrop"], rgb.shape), ("100,200,96,64", (64, 96, 3)))
            self.assertLess(np.abs(rgb[:20] - self.picture[5, :20].astype(np.float32)).mean(), 0.02)  # rows the hole isn't in
            _, alpha, _ = exr.read_exr_with_alpha(recipe.frame_file(status["take"], "matte", 1006))  # this reader takes ZIP only
            self.assertEqual(set(np.unique(alpha)), {0.0, 1.0})

    def test_without_openexr_the_fill_is_zip_and_says_so(self):
        sys.path.insert(0, WORKER)
        import inpaint_job

        with mock.patch.object(exr, "load_openexr", return_value=(None, "no package today")):
            self.assertEqual(inpaint_job.fill_writer({"cache_root": "/none"}), (exr.write_exr, "no package today"))
        with mock.patch.object(exr, "load_openexr", side_effect=OSError("disk")):
            self.assertEqual(inpaint_job.fill_writer({"cache_root": "/none"}), (exr.write_exr, "disk"))

    def test_acescg_take(self):
        with tempfile.TemporaryDirectory() as d:
            code, status = self.run_job(d, input_color="acescg", scale=8.0)
            self.assertEqual((code, status["state"]), (0, "done"), status)
            fill, meta = exr.read_exr(recipe.frame_file(status["take"], "fill", 1001))
            self.assertEqual(meta["cvtInputColor"], "acescg")
            self.assertEqual(len(meta["cvtColorMatch"].split(",")), 3)  # cvt1.17
            self.assertGreater(fill.max(), 7.0)
            np.testing.assert_allclose(fill, self.picture[0].astype(np.float32), rtol=3e-3, atol=3e-3)
            self.assertNotIn("Input Color", status["message"])
            self.assertIn("set Input Color to ACEScg", self.run_job(d, scale=8.0)[1]["message"])

    def test_outpaint_take_at_half_size(self):
        """cvt1.15: black under the mask names the take LTXOutpaint; Work Size Half is used and recorded."""
        with tempfile.TemporaryDirectory() as d:
            n, h, w = 12, 64, 96
            picture = np.random.default_rng(3).random((n, h, w, 3), np.float32).astype(np.float16)
            picture[:, 40:] = 0
            mask = np.zeros((n, h, w, 1), np.float16)
            mask[:, 40:] = 1
            stage(d + "/p.bin", picture)
            stage(d + "/m.bin", mask)
            m = {"job_id": "t1", "node_id": "n", "picture": d + "/p.bin", "mask": d + "/m.bin", "start": 1001, "count": n,
                 "box": [0, 0, w, h], "frame": [w, h], "grow": 3, "grow_frames": 0, "seed": 43, "prompt": "",
                 "name": "vert", "folder": "", "out_dir": d + "/takes", "work_root": d, "cache_note": "",
                 "cache_root": d, "model_dir": d, "precision": "bf16", "title": "t", "work_size": "half", "fill_format": "zip"}
            with open(d + "/job.json", "w") as f:
                json.dump(m, f)
            subprocess.run([sys.executable, "-I", "-B", WORKER + "/inpaint_job.py", d + "/job.json", "--no-ui", "--stand-in"],
                           capture_output=True, text=True, timeout=120)
            with open(d + "/jobs/t1.json") as f:
                status = json.load(f)
            self.assertEqual(status["state"], "done", status)
            self.assertEqual(os.path.basename(status["take"]), "vert_LTXOutpaint_v001")
            self.assertIn("at half size", status["message"])
            fill, meta = exr.read_exr(recipe.frame_file(status["take"], "fill", 1001))
            self.assertEqual((fill.shape, meta["cvtWorkSize"]), ((64, 96, 3), "half"))
            np.testing.assert_allclose(fill[50:], 0.5, atol=2e-3)  # the stand-in model's grey, scaled back up

    def test_a_second_take_never_replaces_the_first(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_job(d)
            self.assertEqual(os.path.basename(self.run_job(d)[1]["take"]), "legs_LTXInpaint_v002")

    def test_failures_say_why_and_leave_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            code, status = self.run_job(d, start=-5)
            self.assertEqual((code, status["state"]), (1, "failed"))
            self.assertIn("before frame 0", status["message"])
            self.assertEqual(sorted(os.listdir(d)), ["jobs", "run"])


class Memory(unittest.TestCase):
    """What keeps a job from taking the Mac down."""

    def test_numbers_match_the_plugin(self):
        with open(os.path.join(WORKER, "..", "ofx", "src", "plugin.cpp"), encoding="utf-8") as f:
            need = float(re.search(r"kMemoryNeedGB = ([\d.]+)", f.read())[1])
        self.assertEqual(need, memory.JOB_GB + memory.RESERVE_GB)

    def test_reads_vm_stat(self):
        text = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:    65536.\nPages inactive: 999999.\n"
                "Pages purgeable:   65536.\nFile-backed pages:  131072.\n")
        self.assertEqual(memory.available_from(text), 4.0)  # not the inactive pages
        self.assertGreater(memory.available_gb(), 0.5)

    def test_room(self):
        room = partial(memory.check_room, "/s", wait=0)
        room(available=lambda: 60, models=lambda _: ([], 0.0))
        room(available=lambda: 20, models=lambda _: ([], 40.0))  # our own idle model is used again
        with self.assertRaisesRegex(RuntimeError, "not enough free memory: 50 GB, and 54"):
            room(available=lambda: 50, models=lambda _: ([], 0.0))
        with self.assertRaisesRegex(RuntimeError, "LTX alphagen"):
            room(available=lambda: 100, models=lambda _: (["LTX alphagen"], 0.0))

    def test_the_decode_gets_room(self):
        import inpaint_worker
        from ltx_pipelines.utils import helpers

        with mock.patch.object(helpers, "activation_budget_bytes", lambda device=None: 800), \
                mock.patch.object(helpers, "tiling_config_for_vae") as plan:
            inpaint_worker.linear_tiles("vae", 1280, 736, 177)
        plan.assert_called_once_with("vae", height=736, width=1280, num_frames=177, free_bytes=200)
        with open(os.path.join(WORKER, "inpaint_worker.py"), encoding="utf-8") as f:
            main = f.read()
        self.assertIn("a.frames_on_gpu = a.host_pid, True, False", main)  # the transformer goes before the decode
        self.assertIn("keep_transformer=False", main)
        self.assertEqual(inpaint_worker.classify(ValueError("Cannot fit a DiffVAE decode tile under"))[0], "too_large")

    def test_finds_other_tools_models(self):
        with tempfile.TemporaryDirectory() as d:
            for tool, pid in (("ltx-alphagen", os.getpid()), ("ltx-inpaint-video", os.getpid()), ("ltx-still-motion", 999999)):
                os.makedirs(f"{d}/{tool}/run")
                with open(f"{d}/{tool}/run/worker.sock.json", "w") as f:
                    json.dump({"pid": pid, "vram_gb": 36.0}, f)
            others, own = memory.loaded_models(f"{d}/ltx-inpaint-video/run/worker.sock", d + "/ltx-*/run/worker.sock.json")
            self.assertEqual((others, own), (["LTX alphagen"], 36.0))

    def test_watch(self):
        for free, level, ends in (([50, 9, 50, 9, 50], 1, False), ([50, 9, 8], 1, True), ([50], 4, True), ([50], 2, False)):
            readings, stopped = iter(free + [free[-1]] * 1000), []
            watch = memory.Watch(lambda: stopped.append(1), lambda: next(readings), lambda: level, every=0.002)
            time.sleep(0.15)
            watch.close()
            self.assertEqual((bool(watch.reason), len(stopped)), (ends, int(ends)), (free, level))

    def fake_model(self, d: str) -> dict:
        """A worker that says it is loading, then ignores everything until it is killed."""
        with open(d + "/fake.py", "w") as f:
            f.write("import json, os, signal, sys, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    "path = sys.argv[sys.argv.index('--serve') + 1]\n"
                    "json.dump({'pid': os.getpid(), 'state': 'loading'}, open(path + '.json', 'w'))\ntime.sleep(120)\n")
        return {"worker_socket": d + "/run/worker.sock", "worker_python": sys.executable, "worker": d + "/fake.py",
                "precision": "bf16", "model_dir": d, "embeddings": ""}

    def test_low_memory_ends_the_model_for_good(self):
        import inpaint_job

        progress = mock.Mock(cancelled=lambda: False)
        with tempfile.TemporaryDirectory() as d:
            m, t0 = self.fake_model(d), time.time()
            low = partial(memory.Watch, available=lambda: 5.0 if time.time() - t0 > 2 else 80.0, level=lambda: 1, every=0.1)
            with mock.patch.object(inpaint_job.memory, "Watch", low):
                guard = inpaint_job.Guard()
                with self.assertRaisesRegex(RuntimeError, "stopped to protect the Mac: only 5 GB"):
                    inpaint_job.ResidentWorker(m, {}, progress, guard)
            with open(d + "/run/worker.sock.json") as f:
                pid = json.load(f)["pid"]
            self.assertLess(time.time() - t0, 10)
            self.assertFalse(self.running(pid))

    def test_cancel_while_loading_ends_the_model(self):
        import inpaint_job

        with tempfile.TemporaryDirectory() as d:
            guard = mock.Mock(watch=mock.Mock(reason=""))
            with self.assertRaises(KeyboardInterrupt):
                inpaint_job.ResidentWorker(self.fake_model(d), {}, mock.Mock(cancelled=lambda: True), guard)
            with open(d + "/run/worker.sock.json") as f:
                self.assertFalse(self.running(json.load(f)["pid"]))

    @staticmethod
    def running(pid: int) -> bool:
        state = subprocess.run(["/bin/ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return bool(state) and not state.startswith("Z")

    def test_one_job_at_a_time(self):
        import inpaint_job

        with tempfile.TemporaryDirectory() as d:
            held = inpaint_job.only_job(d)
            with self.assertRaisesRegex(RuntimeError, "another LTX Inpaint Video job is running"):
                inpaint_job.only_job(d)
            held.close()
            inpaint_job.only_job(d).close()

    def test_the_model_process_is_limited(self):
        import torch

        with open(os.path.join(WORKER, "inpaint_worker.py"), encoding="utf-8") as f:
            main = f.read().split("def main()")[1]
        self.assertLess(main.index("set_per_process_memory_fraction"), main.index("encode_prompt(a.encode_prompt"))
        self.assertLess(main.index("set_per_process_memory_fraction"), main.index(".serve()"))
        # The limit is real: Metal refuses, and nothing more is taken.
        code = ("import torch; torch.mps.set_per_process_memory_fraction(1 * 2**30 / torch.mps.recommended_max_memory())\n"
                "try: torch.zeros(3 * 2**28, device='mps'); print('taken')\n"
                "except RuntimeError as e:\n    import sys; sys.path.insert(0, %r); import inpaint_worker\n"
                "    print(*inpaint_worker.classify(e))" % WORKER)
        if torch.backends.mps.is_available():
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
            self.assertIn("oom the model asked for more than the 60 GB", out.stdout, out.stderr)


# Enough of Fusion to run the script for real: every tool records what was set and connected.
MOCK = r"""
local tools, n = {}, 0
local function output(t) return {GetTool = function() return t end, of = t} end
local function new(id, x, y)
  local t = {id = id, x = x, y = y, Name = id, set = {}}
  local meta = {}
  t.GetAttrs = function() return {TOOLS_RegID = t.reg or id, TOOLI_ImageWidth = t.iw, TOOLI_ImageHeight = t.ih} end
  t.SetAttrs = function(_, a) t.Name = a.TOOLS_Name end
  t.GetInput = function(_, k) return t.set[k] end
  t.SetInput = function(_, k, v) t.set[k] = v print("SET " .. t.Name .. "." .. k .. " " .. v) end
  t.Output = output(t)
  local inputs = {}
  for _, k in ipairs({"Clip", "GlobalIn", "GlobalOut", "ClipTimeStart", "ClipTimeEnd", "HoldFirstFrame", "HoldLastFrame"}) do
    t[k] = setmetatable({}, {__index = function() return t.set[k] end, __newindex = function(_, _, v)
      if k == "Clip" then  -- a new Loader sits at the comp's start
        t.set.GlobalIn, t.set.GlobalOut, t.set.ClipTimeStart, t.set.ClipTimeEnd = 0, 11, 0, 11
        t.set.HoldFirstFrame, t.set.HoldLastFrame = 0, 0
      elseif k == "GlobalIn" and v > t.set.GlobalOut then  -- as Fusion does: the Loader freezes on one frame
        t.set.ClipTimeStart, t.set.HoldFirstFrame = t.set.ClipTimeEnd, t.set.ClipTimeEnd
      end
      t.set[k] = v
    end})
  end
  for _, k in ipairs({"Input", "Background", "Foreground", "EffectMask"}) do
    t[k] = {ConnectTo = function(_, o) print("WIRE " .. t.Name .. "." .. k .. " " .. o.of.Name) end}
  end
  tools[#tools + 1] = t
  return t
end
local plate = new("MediaIn", 0, 0)
plate.iw, plate.ih = 2048, 1152
local node = new("ofx", 1, 0)
node.reg = "ofx.com.creativevideotips.ltx.inpaintvideo"
node.set.nodeId = "abc"
node.FindMainInput = function() return {GetConnectedOutput = function() return plate.Output end} end
local old = new("Loader", 2, 3)
local comp = {}
comp.GetToolList = function() return tools end
comp.GetAttrs = function() return {COMPS_FileName = "/x/sh010.comp", COMPN_RenderStart = 1, COMPN_RenderEnd = 9} end
comp.MapPath = function(_, p) return (p:gsub("^Comp:", "/x")) end
comp.ReverseMapPath = function(_, p) return p end
comp.Render = function(_, a)
  print(string.format("RENDER %s %d %d %s", a.Tool.Name, a.Start, a.End, tostring(a.Wait)))
  return a.End < 2000
end
comp.AddTool = function(_, id, x, y)
  -- as Fusion does (2026-12-12): a half unit is cut off toward zero; SetPos keeps it (cvt1.13)
  local function cut(v) return v < 0 and math.ceil(v) or math.floor(v) end
  local t = new(id, cut(x), cut(y))
  t.Name = id .. "1"  -- as Fusion names them
  return t
end
for _, k in ipairs({"Lock", "Unlock", "StartUndo", "EndUndo", "AbortRender"}) do comp[k] = function() print("CALL " .. k) end end
comp.SetAttrs = function(_, a) print(string.format("ATTRS %s-%s", tostring(a.COMPN_RenderStart), tostring(a.COMPN_RenderEnd))) end
comp.CurrentFrame = {FlowView = {GetPos = function(_, t) return t.x, t.y end, SetPos = function(_, t, x, y) t.x, t.y = x, y end, Select = function() end}}
local app = {GetCompList = function() return {comp} end, GetCurrentComp = function() return comp end, TIME_UNDEFINED = -1}
bmd = {scriptapp = function() return app end, wait = function() end}
DUMP = function()
  for _, t in ipairs(tools) do
    local keys = {"XOffset", "YOffset", "XSize", "YSize"}
    if t.id == "Crop" then
      local v = {} for _, k in ipairs(keys) do v[#v + 1] = tostring(t[k]) end
      print("CROP " .. t.Name .. " " .. table.concat(v, " "))
    elseif t.id == "Loader" and t.set.Clip then
      print("CLIP " .. t.set.Clip .. " " .. t.set.ClipTimeStart .. " " .. t.set.ClipTimeEnd
        .. " hold " .. t.set.HoldFirstFrame .. " " .. t.set.HoldLastFrame)
    end
    if t.id == "Blur" then print(string.format("BLUR %s %g", t.Name, t.XBlurSize)) end
    if t.id == "ColorGain" then print(string.format("GAIN %s %g %g %g lock %g", t.Name, t.GainRed, t.GainGreen, t.GainBlue, t.LockRGB)) end
    print(string.format("AT %s %g %g", t.Name, t.x, t.y))
  end
end
"""


class Fusion(unittest.TestCase):
    def setUp(self):
        self.fuscript = fusion_link.find_fuscript("resolve") or fusion_link.find_fuscript("fusion")
        if not self.fuscript:
            self.skipTest("no fuscript on this Mac")

    def lua(self, code: str) -> list[str]:
        done = subprocess.run([self.fuscript, "-l", "lua", "-x", MOCK + code + "\nDUMP()"], capture_output=True, text=True,
                              timeout=60, stdin=subprocess.DEVNULL)
        return done.stdout.splitlines()

    def test_tree(self):
        out = self.lua(fusion_link.tree_lua("fusion", "abc", "sh010_LTXInpaint_v001", "/r/f.1001.exr", "/r/m.1001.exr", 1001, 12,
                                            (100, 200), (1920, 1080)))
        k = "sh010_LTXInpaint_v001"
        for line in (f"LTXIV LOADER Loader_Fill_{k} 1001 1012", f"LTXIV LOADER Loader_Matte_{k} 1001 1012", "LTXIV MERGE Merge1",
                     "LTXIV SIZE 2048 1152", f"CROP Crop_Uncrop_Fill_{k} -100 -200 2048 1152", f"CROP Crop_Uncrop_Matte_{k} -100 -200 2048 1152",
                     "CLIP /r/f.1001.exr 0 11 hold 0 0", "CLIP /r/m.1001.exr 0 11 hold 0 0", f"WIRE Crop_Uncrop_Fill_{k}.Input Loader_Fill_{k}", f"WIRE Crop_Uncrop_Matte_{k}.Input Loader_Matte_{k}",
                     "WIRE Merge1.Background MediaIn", f"WIRE Merge1.Foreground Crop_Uncrop_Fill_{k}",
                     f"WIRE Blur1.Input Crop_Uncrop_Matte_{k}", "WIRE Merge1.EffectMask Blur1", "BLUR Blur1 5", "AT Blur1 -1.5 3", "AT Merge1 -1.5 6", "CALL Lock", "CALL Unlock"):
            self.assertIn(line, out, "\n".join(out))
        self.assertFalse([line for line in out if "PROBLEM" in line])
        self.assertIn(f"AT Loader_Matte_{k} -4.5 3", out)  # left of the node and lower, the mask row on top (cvt1.11); the old Loader at 2,3 is not in the way
        self.assertIn(f"AT Loader_Fill_{k} -4.5 6", out)
        self.assertIn(f"AT Crop_Uncrop_Fill_{k} -3 6", out)
        self.assertEqual(len([line for line in out if line.startswith("WIRE")]), 6)  # nothing else was touched
        self.assertFalse([line for line in out if "Solid" in line])

    def test_outpaint_tree_has_a_solid_background(self):
        """cvt1.16: the canvas's alpha is the mask, so the Merge's Background goes through a ChannelBoolean, alpha White."""
        out = self.lua(fusion_link.tree_lua("fusion", "abc", "sh010_LTXOutpaint_v001", "/r/f.1001.exr", "/r/m.1001.exr", 1001,
                                            12, (0, 0), (1080, 1920), outpaint=True))
        k = "sh010_LTXOutpaint_v001"
        for line in (f"WIRE ChannelBoolean_Solid_{k}.Background MediaIn", f"WIRE Merge1.Background ChannelBoolean_Solid_{k}", f"LTXIV SOLID ChannelBoolean_Solid_{k}"):
            self.assertIn(line, out, "\n".join(out))
        self.assertFalse([line for line in out if "PROBLEM" in line])
        self.assertEqual(len([line for line in out if line.startswith("WIRE")]), 7)

    def test_color_match_tool(self):
        """cvt1.17: the measured gains go to a Color Gain between the fill's Uncrop and the Merge, below the Uncrop."""
        out = self.lua(fusion_link.tree_lua("fusion", "abc", "sh010_LTXInpaint_v001", "/r/f.1001.exr", "/r/m.1001.exr", 1001,
                                            12, (100, 200), (1920, 1080), gains=(0.7558, 0.9238, 1.1982)))
        k = "sh010_LTXInpaint_v001"
        for line in (f"GAIN ColorGain_Match_{k} 0.7558 0.9238 1.1982 lock 0", f"WIRE ColorGain_Match_{k}.Input Crop_Uncrop_Fill_{k}",
                     f"WIRE Merge1.Foreground ColorGain_Match_{k}", f"AT ColorGain_Match_{k} -3 7.5"):
            self.assertIn(line, out, "\n".join(out))
        self.assertFalse([line for line in out if "PROBLEM" in line])

    def test_locate(self):
        out = self.lua(fusion_link.locate_lua("fusion", "abc", "Comp:/LTX Inpaint Video/"))
        self.assertIn("LTXIV MAPPED /x/LTX Inpaint Video/", out)
        self.assertIn("LTXIV COMP /x/sh010.comp", out)

    def test_render(self):
        out = self.lua(fusion_link.render_lua("fusion", "abc", "t1-0", 1001, 1123))
        self.assertLess(out.index("SET ofx.readToken t1-0"), out.index("RENDER ofx 1001 1123 true"))
        self.assertIn("LTXIV RENDERED", out)
        self.assertEqual(len([line for line in out if line.startswith("SET")]), 1)
        self.assertEqual([line for line in out if line.startswith(("CALL", "RENDER"))], ["CALL Lock", "RENDER ofx 1001 1123 true", "CALL Unlock"])
        # cvt1.12: the comp's render range (1-9 in the mock) is put back after the render
        self.assertLess(out.index("CALL Unlock"), out.index("ATTRS 1-9"))
        # cvt1.19: in Resolve the time is put back again after a call that syncs Resolve's own playhead
        code = fusion_link.render_lua("resolve", "abc", "t1-0", 1001, 1123)
        self.assertIn("GetCurrentVideoItem()\n  if keepTime then comp.CurrentTime = keepTime end", code)
        self.assertNotIn("GetCurrentVideoItem", fusion_link.render_lua("fusion", "abc", "t1-0", 1001, 1123))
        # and in both apps the playhead and range are watched for a second after the render (Fusion Studio moves them late)
        self.assertIn("bmd.wait(0.1)", fusion_link.render_lua("fusion", "abc", "t1-0", 1001, 1123))
        out = self.lua(fusion_link.abort_lua("fusion", "abc"))
        self.assertEqual([line for line in out if line.startswith("CALL")], ["CALL AbortRender", "CALL Unlock"])
        out = self.lua(fusion_link.render_lua("fusion", "abc", "t1-1", 1001, 2123))
        self.assertTrue([line for line in out if line.startswith("LTXIV PROBLEM the render failed")], out)
        self.assertIn("CALL Unlock", out)

    def test_names_a_tool_can_have(self):
        self.assertEqual(fusion_link.tool_name("010.a_LTXInpaint_v001"), "LTX_010_a_LTXInpaint_v001")


class Deliver(unittest.TestCase):
    def test_moves_the_take_and_survives_no_scripting(self):
        with tempfile.TemporaryDirectory() as d:
            take = os.path.join(d, "cache", "sh010_LTXInpaint_v001")
            os.makedirs(take)
            open(recipe.frame_file(take, "fill", 1), "w").close()
            where = {"folder": d + "/out", "wanted": True, "problem": "", "fuscript": "", "requested": "Comp:/"}
            target, note = fusion_link.deliver(where, "fusion", "n", take, 1, 1, (0, 0), (10, 10))
            self.assertEqual(target, d + "/out/sh010_LTXInpaint_v001")
            self.assertEqual(len(os.listdir(target)), 1)
            self.assertFalse(os.path.exists(take))
            self.assertIn("were not all added", note)

    def test_keeps_the_take_if_the_folder_cannot_be_made(self):
        with tempfile.TemporaryDirectory() as d:
            take = os.path.join(d, "sh010_LTXInpaint_v001")
            os.makedirs(take)
            open(d + "/file", "w").close()
            where = {"folder": d + "/file/out", "wanted": True, "problem": "", "fuscript": "", "requested": "/x"}
            target, note = fusion_link.deliver(where, "fusion", "n", take, 1, 1, (0, 0), (10, 10))
            self.assertEqual(target, take)
            self.assertTrue(os.path.isdir(take))
            self.assertIn("stays in the plugin's cache", note)


if __name__ == "__main__":
    unittest.main()
