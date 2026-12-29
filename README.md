# LTX Inpaint Video for Fusion

**Take something out of a moving shot, on your Mac.** An OFX plugin for Fusion Studio and DaVinci Resolve's Fusion page: connect a clip and a moving mask, and the masked area is filled across a range of frames with Lightricks' LTX-2.5 and its in/outpainting LoRA. It works in Rec.709 or scene-linear ACEScg. For a single frame, use [LTX Inpaint Still](https://github.com/creativevideotips/cvt-ltx-inpaint-still).

From [Creative Video Tips](https://creativevideotips.com), created by Chadwick. This is an independent tool, not made or endorsed by Lightricks or Blackmagic Design. It includes open source code; see [NOTICE](src/NOTICE).

## Download

### [Download the installer: LTXInpaintVideo-1.22.pkg](https://github.com/creativevideotips/cvt-ltx-inpaint-video/releases/download/v1.22/LTXInpaintVideo-1.22.pkg)

### [Download the guide (PDF)](https://github.com/creativevideotips/cvt-ltx-inpaint-video/releases/download/v1.22/LTX_Inpaint_Video_Guide.pdf)

### [Download the outpainting macro](https://github.com/creativevideotips/cvt-ltx-inpaint-video/releases/download/v1.22/cvt_LTXOutpaintVideoCanvas.setting)

![Grand Central: the American flag in the shot on the left, and the take with it removed on the right](ltx_inpaint_video_wipe.jpg)

## Is it for you?

- **It fills a range of frames in one go.** One generation per take, no chunks, so there is no seam or dissolve partway through. How long a range can be depends on the size of the crop: see "How long a range can be".
- **Fusion only.** Fusion Studio or Resolve's Fusion page. It doesn't work on the Edit or Color pages.
- **Mac with Apple Silicon only.** There is no Windows, Linux or NVIDIA version.
- **macOS 15 (Sequoia) or later.** The installer will not install on an older macOS.
- **128 GB of RAM.** A job needs 54 GB of free memory before it starts and uses up to about 51 GB, so it won't run on 64 GB. 96 GB is untested.
- **About 80 GB of disk space** for the models, or about 125 GB on M1 and M2 Macs, where Setup adds a faster copy of the main model. The takes are EXR sequences and need room too.
- **It needs Apple's Command Line Tools,** a free download from Apple. You don't need to install Python: Setup brings its own.

## Install

1. Quit Resolve and Fusion Studio, then double-click the pkg. It asks for your admin password and installs into `/Library/OFX/Plugins`.
2. Start Fusion. The node is under Effects > OpenFX > Creative Video Tips > LTX Inpaint Video.

## Setup: download the models

The installer is only the plugin. The models come from Hugging Face, and Lightricks asks each person to accept their terms, so you need a free Hugging Face account.

**Already have LTX Inpaint Still?** Then everything is there, and the Setup section says Licence: OK | Models: OK. Skip to "Using it".

First, install Apple's Command Line Tools if you don't have them:

```bash
xcode-select --install
```

Then, in the node's **Setup** section:

1. Press **View Licence** and tick **I Accept**. The models are under the LTX-2.x Community License, free below USD 10M annual revenue.
2. Press **LTX-2.5 Model Page** and **In/Outpainting LoRA Page**. Log in and accept the terms on both.
3. Press **Token Page** and create a **Read** token.
4. Paste the token into **Hugging Face Token** and press **Download**.

The token is used for that download and never stored. Every file is checked against a pinned checksum.

**Already have LTX Alpha Gen?** This node uses the same models and runtime, so it only downloads the LoRA, about 1.3 GB. **Already have the files elsewhere,** such as in a ComfyUI folder? Put that folder in **Existing Models** and they're reused instead of downloaded. Tick **Link Existing Models** to link to them instead of copying them, which saves up to 73 GB, as long as that folder stays available.

## Using it

1. Connect the clip to the yellow input and the mask to the green **Fill Mask** input, where white marks what to fill. Or give the clip an alpha that is white there.
2. Set **Input Color** to what the clip is: Rec.709, ACEScg or Linear sRGB.
3. Choose the frames to fill. Go to the first one and press **Set Render Start**, then to the last one and press **Set Render End**. Leave both at 0 to fill the whole shot. Include a few clean frames at one end if you can, where nothing is masked: they help the fill meet the real picture without a dissolve.
4. Press **Check Size**. It reads the mask and says whether the job fits and how long it takes. Set **View** to Crop and Mask to see the crop (bright) and what gets filled (green). View only changes what you see, never what Process does, but set it back to Picture before you render.
5. Write a **Prompt**: a plain description of the real scene as it looks without what you're removing. "A crowded square at dusk, people standing on wet cobblestones", not "remove the man".
6. Press **Process**. While Status says it is reading, don't play or scrub; that takes seconds for a short range. **Stop Reading** ends it. After that a progress window opens, with Cancel.

![The controls of LTX Inpaint Video in the Inspector](ltx_inpaint_video_inspector.jpg)

### What you get

Each Process saves a new take and never replaces an old one. It adds six tools or more to the left of the node and lower, in two rows flowing right toward it: the matte row on top, the fill row below it, with the Blur straight above the Merge:

- **Loader_Fill** and **Crop_Uncrop_Fill**: the model's picture, exactly as it came out, put back at its place in the frame.
- **Loader_Matte** and **Crop_Uncrop_Matte**: the grown mask.

Each name starts with Fusion's tool type and ends with the take, for example `Crop_Uncrop_Fill_sh010_LTXInpaint_v001`.
- A **Blur** on the matte, size 5, for a soft edge. Adjust it, or delete it for a hard edge; the matte files have no blur.
- A **Merge**, with Fusion's usual name (Merge1): the fill over your clip through the matte, centered at 0.5, 0.5.
- In ACEScg and Linear sRGB, a **ColorGain_Match** tool below the fill's Uncrop, that brings the fill's color to your picture's. An outpaint also gets a **ChannelBoolean_Solid** tool, so the Merge's background is opaque.

Nothing already in the comp is changed: connect the Merge where you want it. The LTX node itself only passes its picture through, so you can leave it or delete it.

Files are half-float EXR (the fill DWAA level 45, the matte lossless ZIP), in the same color space as the clip, in the **Output Folder**, for example `sh010_LTXInpaint_v001/sh010_LTXInpaint_v001_fill.1001.exr`.

## Finish the fill

The fill is left raw so you can adjust each step yourself. Put these between the fill's Uncrop and the Merge:

1. **Color match.** In ACEScg and Linear sRGB the model's color drifts, more in an outpaint. Each take gets a **ColorGain_Match** tool set from comparing the fill with your picture around the hole, so it already matches; adjust it, or delete it to see the raw fill. In Rec.709 the blacks come back lifted and a little milky, about 0.06 too high. Bring them down to match the plate.
2. **Temporal noise reduction.** The fill has random noise that changes every frame, seen as flicker on still areas, and a faint pixel mesh.
3. **Grain** that matches the plate, last.

Set the matte's edge with the **Blur**. If a much larger one brings back a trace of what you removed, put an Erode/Dilate before it and expand the matte by about as much as you blur.

## Outpainting: a new edge for the shot

To make a vertical version of a wide shot, or extend any edge, put the picture on a bigger canvas and let the node fill the rest.

1. Add the `cvt_LTXOutpaintVideoCanvas` macro to Fusion's Macros folder and restart.
2. Put it after your clip and connect it to the yellow input, leaving green empty: its alpha is the mask, 1 where the new picture goes.
3. Set the canvas size (**Set to Image Size** starts from the clip's), then the picture's size, filter and position.
4. Set **Fill** to one edge: **Top**, **Bottom**, **Left** or **Right**. Fill one edge per take: a whole new canvas in one go is a big job and it loses the scene. Raise **Crop Margin** (about 256) so the model sees more of the shot beside that edge.
5. Process. The take is named `_LTXOutpaint_` and its Merge goes over the canvas.
6. For the other edge, copy the canvas macro and the LTX node, set the copy's **Fill** to that edge, and Process the copied node. Then connect the second take's Merge **Background** to the first take's Merge, so both new edges are in one picture.

Your own pixels stay as they are: the Merge puts the new picture only where the canvas was empty. The node knows an outpaint because the area to fill is black.

**Work Size Half** suits a big outpaint: the fill is made at half size and scaled up, so the crop can be about four times bigger, or the range longer. It is softer than Full. Tested on a 1080 x 1920 vertical canvas from a wide shot: one Full pass over both edges fell apart, Half made a believable ceiling and floor in under 2 minutes, and the floor alone at Full was the sharpest.

## How long a range can be

The limit is the crop's width times height times the number of frames: 170 megapixel-frames (with **Work Size** Half, half the width times half the height). Above that, macOS refuses it, however much memory there is. The node checks before it starts and tells you the longest range your crop can do.

| Crop | Longest range |
|---|---|
| 832 x 512 | 393 frames |
| 1024 x 576 | 281 frames |
| 1280 x 736 | 177 frames |
| 1920 x 1088 | 81 frames |

The crop is fixed for the whole range and covers everywhere the mask goes, so a mask that crosses the frame makes a big one. To make a job smaller: shorten the range, lower **Crop Margin**, tighten the mask, or set **Work Size** to Half. If you can, paint out the easy parts first and mask only the hard part.

Measured on an M5 Max with 128 GB: 832 x 512 over 321 frames took about 8.5 minutes in Rec.709, and 1280 x 736 over 177 frames about 11.5 minutes in Rec.709 and 15 in ACEScg.

## Controls

| Control | What it does |
|---|---|
| Input Color | What the clip is. The fill comes back in the same space, so the Merge needs no conversion. |
| Render Start, Render End | The frames to fill. 0 means the start or end of the shot. The Set buttons use the frame on screen. |
| Mask Grow | Pixels added around the mask. 6 works well. |
| Mask Grow Frames | Also fills what is masked this many frames before and after. 2 covers fast movement. |
| Crop Margin | Real picture the model sees around the mask. More helps it match, and makes the job bigger. |
| Work Size | Full makes the fill at the crop's size, with the most detail. Half makes it at half size and scales it up: a crop about four times bigger, or a longer range. |
| Seed | Another seed gives another fill. The same seed and settings give the same one. |
| Output Folder | `ProjectMedia:` in Resolve, `Comp:` in Fusion Studio, or a full path. |
| Prefix | Goes before the clip's name in the take's name. |
| Release Memory | Unloads the model now. It otherwise unloads by itself after about 5 minutes. |

## Protecting your Mac

- Frames are read only while Fusion renders the node, never in a button press.
- Only one LTX model is loaded at a time, across LTX Alpha Gen, LTX Inpaint Still and this node. If another one still has its model loaded, Process says so: press Release Memory there first.
- A job doesn't start with less than 54 GB of memory free, and the model can't take more than 60 GB.
- Free memory is checked twice a second. Below 10 GB the job is ended and Status says why.

## Good to know

- **Check the mask count.** If the mask is missing from some frames, Check Size says "mask on 34 of 123 frames". That is right for clean frames at one end. If your mask should be on every frame, don't press Process.
- **Check Size and Process render the range.** Fusion shows its own render progress, once for Check Size and twice for Process, so a heavy comp takes longer to read. Resolve needs **Preferences > System > General > External scripting** set to **Local**.
- **ACEScg and Linear sRGB** keep values above 1 in the fill. Set Input Color to match; no Color Space Transform is needed. The model works on ACEScct values for these.
- A long range takes up to about 1.5 times as long in ACEScg or Linear sRGB, and a crop near UHD size may not fit.
- **Rec.709** cuts the fill off at 1; your clip keeps its own values.
- Convert log footage, or any other color space, to one of these three first with a Color Space Transform.
- The model can invent things: a hotel sign once came back as a lamp. Check the whole range, and try another seed or a clearer prompt.
- If the plate feeding the node is changed to another frame size, the Uncrops need the new size.
- If the tools can't be added (scripting is off in Resolve, or the comp was never saved), the take is still saved, and Status says where.

## What's where

| | |
|---|---|
| Models and runtime | Model Folder, `~/LTX-2.5` by default, shared with the other LTX tools |
| Takes | Output Folder |
| Takes in progress, encoded prompts | Cache Folder |
| Logs and helpers | `~/.cache/ltx-inpaint-video` |
| Settings | `~/.config/ltx-inpaint-video/config.conf` |

**Collect Logs** in Setup writes a support bundle to your home folder, with no pictures, no prompts and no token. Review it before sending it to anyone.

## Licences

The plugin is open source under the [Mozilla Public License 2.0](LICENSE); third-party notices are in [NOTICE](src/NOTICE). The models are not part of this repository. Each user downloads them under the LTX-2.x Community License.

To build it from source, see `build.sh` and `install.sh`.
