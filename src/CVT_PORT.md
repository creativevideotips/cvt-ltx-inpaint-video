# LTX Inpaint Video: where it comes from

Builds on the CVT port of LTX Alpha Gen (`../cvtLTXAlphaGen/src`), and so on Jan Klier's Flame_LTXAlphaGen_OFX,
maintained by Logik.tv, under the Mozilla Public License 2.0; and on LTX Inpaint Still and LTX Still Motion, which
build on the same port. Those files stay under the MPL 2.0.

## Unchanged, apart from folder and effect names

- From LTX Alpha Gen: `worker/ltx_worker.py`, `worker/ltxag_worker/`, `ofx/src/roi.*`, `ofx/src/transport.*`, and the
  test host in `ofx/tests/host/` (which here also fails on a picture read in a button press).
- From LTX Still Motion: `worker/ltxiv_worker/exr.py` and `prompt.py`, the rest of `ofx/src/` except `plugin.cpp`,
  `LICENSE`.

## New

- `worker/ltxiv_worker/recipe.py`: mask growth over pixels and frames, the green picture, the size limit, file names.
- `worker/inpaint_worker.py`: Alpha Gen's worker with LTX Inpaint Still's LoRA, over a range of frames.
- `worker/inpaint_job.py`: one press of Process; saves the fill and the matte as EXR sequences.
- `worker/ltxiv_worker/hdr.py`: ACEScg and linear sRGB to ACEScct and back, as LTX Inpaint Still's.
- `worker/ltxiv_worker/fusion_link.py`: adds Loaders, Uncrops and a Merge.
- `worker/ltxiv_worker/memory.py`: keeps a job from using up the Mac's memory.
- `ofx/src/job_size.h`: size limit and mask growth, for the plugin.
- `ofx/src/plugin.cpp`: reads the mask over the range, finds the crop, Check Size, the Crop and Mask view.

## Left out

Setup's model download, takes shown in the node (the Loaders show them), and OpenEXR in the plugin, which that needed.

## Versions

cvt1.00 (2026-12-10): first version. Changed the same day, before it was ever installed: frames are read on a separate
thread instead of in the button press, with Stop Reading; memory protection.

cvt1.01 (2026-12-11): the fill and matte Loaders always play. With a range that starts past the Loader's default one they
could hold their first frame, because Global In was set before Global Out.

cvt1.02 (2026-12-11): a mask whose alpha is blank over the whole range is read from its color, if that is black and white,
where Check Size used to say the mask was empty. The log says what the host delivered for the mask: size, channels and
the range of values in each. The test host can connect the Mask input.

cvt1.03 (2026-12-11): Input Color: Rec.709, ACEScg or Linear sRGB. The linear ones go to the model as ACEScct with the VAE
at float32, as in LTX Inpaint Still, and the take comes back in the same space with values above 1. The take's EXRs
say which (`cvtInputColor`). The Merge keeps Fusion's own name. First Frame and Last Frame are now Render Start and
Render End, with Set Render Start and Set Render End buttons (the ids are the same, so saved comps keep their values).
The model is released before the decode and read again for the next job (about 10 seconds), and float32 decodes use
smaller tiles: long ranges ran past the memory limit at the end, ACEScg for certain and Rec.709 very likely.
`build.sh` stops when the build fails; it used to carry on with the previous bundle.

cvt1.04 (2026-12-11): Status no longer changes while frames are read, and reading waits while the viewer draws the node.
Resolve crashed inside Fusion on a frame request right after a Status update. The test host now fails on any control
changed between two reads.

cvt1.05 (2026-12-11): a Blur (size 5) between the matte's Uncrop and the Merge, for a soft edge. The saved matte has none.

cvt1.06 (2026-12-11): frames whose mask arrives blank are read again. One shape that comes and goes is refused, because a
take had been made from a mask Fusion delivered on 3 of 123 frames. Check Size and Process say how many frames have a
mask when it isn't all of them, and the log lists the shapes that came in.

cvt1.07 (2026-12-11): Fusion renders the range through the node, and the node keeps each frame as it is drawn. Reading
from a background thread gave a keyframed mask blank or with the wrong shape on many frames. The second reading of blank
frames (cvt1.06) is gone with it. Status is a box of several lines.

cvt1.08 (2026-12-11): the comp is locked while Fusion renders the range, so no "Render completed" box needs a click.

cvt1.09 (2026-12-11): file numbers have 4 digits (1001), more only if the last frame needs them. It was 5.

cvt1.10 (2026-12-12): the tools a take adds go to the left of the node and 1.5 lower, the Merge 2 left of it and the
Loaders further left (Chadwick's layout); further down when that place is taken. They used to go below and to the right.

cvt1.11 (2026-12-12): the green input is labeled Fill Mask (was Mask; its name in saved comps is unchanged). The
take's tools follow Chadwick's layout: the matte row on top, 3 below the node (Loader 5.5, Uncrop 4, Blur 2.5 left of
it), the fill row 3 below that (Loader, Uncrop, Merge), so the Blur sits straight above the Merge.

cvt1.12 (2026-12-12): after the renders that read the masks and the picture, the comp's render range and current
frame are put back (as Alpha Gen cvt1.72). Fusion left them at the read frames (Fusion Studio: 1001-1066 became
1020-1036, current frame 1036). Tested on cvt1.11 in Fusion Studio: one press, 17 frames read in 0.7 s and 0.4 s,
the pot on sh160 filled in 30 s, the tools in the new layout. Frames read in a render are now proven in Fusion Studio too.

cvt1.13 (2026-12-12): the take's tools land at the half units of Chadwick's layout (Loader 5.5, Uncrop 4, Blur 2.5
left of the node). AddTool cut a half unit off toward zero, so Fusion Studio put them 5, 4 and 2 left and Resolve (node
at x 8) 6, 4 and 3, with the Blur touching the Uncrop; each tool is now moved to its place with SetPos, which keeps it.
Tested on cvt1.12 on Resolve's Fusion page: one press, masks and pictures read in 0.7 s and 0.5 s, take in 30 s, the
comp's render range and current frame unchanged.

cvt1.14 (2026-12-12): its own Setup, for the public release (Chadwick chose that over requiring LTX Inpaint Still):
Show Setup Options, the LTX-2.5 Model, In/Outpainting LoRA and Token pages, Hugging Face Token, Download, Existing
Models (Choose, Link), all as in LTX Inpaint Still, hidden once Setup is complete. Download runs Inpaint Still's
helper (helper/setup_helper.py, model_manifest.json and ltx2-uv.lock, copied unchanged but for its window title and
config file, ~/.config/ltx-inpaint-video), with the same pinned runtime and six model files. The settings are read
from this effect's config, else Inpaint Still's (new), else Alpha Gen's, so a Mac set up by either is ready at once.

cvt1.15 (2026-12-12): outpainting a shot, after tests on Chadwick's Grand Central shot (49 frames, 1080x1920 vertical
canvas, 62% new picture): one full-size pass over the whole canvas fell apart (a black void for a ceiling, a second crowd
on the floor); half size scaled up made a believable ceiling and floor in 101 s at 44 GB; LTX's two-stage refine was
smoother and needed 68 GB (over the 60 GB limit); the floor alone at full size (1088x864 crop) was sharpest, 192 s, 51 GB.
- Work Size (workSize): Full, or Half: the reference is halved (2x2 means, the hole by its max so nothing to fill is
  lost), the model works at half size, and its picture is scaled back up (cubic) to the crop. The size limit, Check Size
  and Too big count the half size (job_size.h workSide, recipe.work_side). The matte stays at full size.
- A take whose masked area is black (95% of the masked pixels on up to 8 frames, as Nano Banana tells an outpaint) is
  named <name>_LTXOutpaint_v001, numbered apart from the LTXInpaint takes. EXR metadata cvtWorkSize.
- ../macros/cvt_LTXOutpaintVideoCanvas_v1.00.setting: the canvas for it, from cvt_NanoBananaOutpaintCanvas v1.06, MPL
  2.0, with Fill: All Edges, Top, Bottom, Left or Right. One edge keeps the crop to that band plus Crop Margin of real
  picture, a much smaller job: a vertical version is two runs, Bottom then Top.

cvt1.16 (2026-12-12): the first outpaint in Resolve (Grand Central, 1080x1920 canvas, Bottom, 45 frames, ACEScg,
3:21, 41 GB peak) made a good floor, but its Merge showed the picture transparent: the Outpaint Canvas's alpha is the
mask, and the Merge keeps its Background's alpha. An outpaint's tools now put a <take>_Solid ChannelBoolean (color as
it is, alpha White) between the canvas and the Merge's Background (fusion_link.tree_lua outpaint=True).

cvt1.17 (2026-12-12): Color Match. On that outpaint the model's picture came back R x1.33, G x1.09, B x0.84 against the
plate, over the real area it redraws around the hole: a hard warm/cool line at the seam. ACEScg and ACEScct share AP1;
the conversion is exact. The model's error is small in ACEScct (+0.027 red, about half a stop), and an offset there is
a gain in linear. recipe.color_match measures plate over fill, per channel, on the real picture more than 14 px from the
matte (HOLE_MARGIN + 8), frame by frame; fusion_link adds <take>_ColorMatch, a Color Gain with R G B unlocked, between
the fill's Uncrop and the Merge. ACEScg and Linear sRGB only (in Rec.709 the model's error is not a gain). The EXRs stay
the model's; the gains are in their metadata (cvtColorMatch). On frame 1052 the gains 0.756 0.924 1.198 closed the seam
to within 4%.

cvt1.18 (2026-12-12, Chadwick): a take's tools are named with Fusion's tool type first, then the job, then the take, so
each node says what it is: Loader_Fill_<take>, Crop_Uncrop_Fill_<take>, Loader_Matte_<take>, Crop_Uncrop_Matte_<take>,
ColorGain_Match_<take>, ChannelBoolean_Solid_<take>. Blur and Merge keep Fusion's names (Blur1, Merge1), as before.

cvt1.19 (2026-12-12): after Check Size or Process in Resolve, the playhead goes back to where it was. A scripted render
also moves Resolve's own playhead to the last rendered frame, and the job's next call to Resolve's timeline (the
clip's name) pulled the comp there, though render_lua had put its time back. render_lua now makes that call itself and
puts the time back once more (RESOLVE_PLAYHEAD_LUA). Found and measured with LTX Inpaint Still cvt1.32. Fusion Studio (measured with Inpaint Still 2026-12-12) moves the playhead and the render range
about 0.1 s after the render has returned, so render_lua also watches them for a second and puts them back
(WATCH_PLAYHEAD_LUA), in both apps.

cvt1.20 (2026-12-29, Chadwick): the fill is saved as DWAA level 45 instead of ZIP: much smaller, and like his other tools.
The matte stays ZIP: exact, and tiny anyway. The OpenEXR package is LTX Inpaint Still's if it is there, else installed on
first use in this effect's own pylib folder; if that fails the fill is ZIP as before and Status says so.

cvt1.21 (2026-12-29, Chadwick): no more false "The mask is 3840x2160 but the picture is 1920x1080" when the picture isn't
the timeline's size. Resolve fits every mask to the picture before the node gets it (measured with a shape, and with UHD,
square and half HD pictures as the mask: all landed right); the check now looks at the mask that comes, not at
getRegionOfDefinition.

cvt1.22 (2026-12-29): the reference frames could reach the model with wrong values. Cause: the LTX runtime's
  encoder averages channels in groups of 1, and torch's mean over a dimension of size 1 on "mps" can return leftover
  memory. `ltxag_worker/encoder.py` repair() skips that average in our process (the shared runtime is not changed); the
  same file is in LTX Extend Edit. A/B outside a host, HD, 33 frames, one
  seed: outside the hole the model's picture strays 0.019 from the plate (was 0.041), and the grey cast of the patch is
  gone. Color Match was not part of the test.
Installed and tested the same day in Fusion Studio (12 frames) and on Resolve's Fusion page (11 frames), HD plate:
no box or ghost in the merged fill. The model still put a motorbike in the hole.
