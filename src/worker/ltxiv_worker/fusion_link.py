# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at
# https://mozilla.org/MPL/2.0/.
"""Saves finished takes beside the comp and reads them back with Loaders, through Fusion's scripting.

An OFX plugin can't see its comp's path or range, or add tools, but Fusion's scripting can, from outside
the host, with the fuscript that ships with it. The node is found by the id saved in its nodeId input.
If this can't be done (scripting off in Resolve, a comp never saved) the takes still go to a fallback
folder, and the node's output never depends on any of this. Standard library only.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess

from ltxiv_worker import recipe

FALLBACK_FOLDER = "~/Documents/LTX Inpaint Videos"
PLUGIN_ID = "com.creativevideotips.ltx.inpaintvideo"
TIMEOUT_SECONDS = 30
PREFIX = "LTXIV "

RESOLVE_FUSCRIPT = "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fuscript"
FUSION_FUSCRIPTS = "/Applications/Blackmagic Fusion */Fusion.app/Contents/Libraries/fuscript"


def find_fuscript(host: str) -> str:
    if host == "resolve":
        return RESOLVE_FUSCRIPT if os.path.exists(RESOLVE_FUSCRIPT) else ""
    found = sorted(glob.glob(FUSION_FUSCRIPTS))
    return found[-1] if found else ""


def lua_string(s: str) -> str:
    out = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "")
    return f'"{out}"'


def _lua_header(host: str, node_id: str) -> str:
    connect = ('local app = bmd.scriptapp("Resolve", "localhost")\nlocal fu = app and app:Fusion()\n'
               if host == "resolve" else 'local fu = bmd.scriptapp("Fusion", "localhost")\n')
    return connect + f"""
local function say(s) io.write("{PREFIX}" .. s .. "\\n") end
if not fu then say("NOHOST") os.exit(0) end
local nodeId, pluginId = {lua_string(node_id)}, {lua_string(PLUGIN_ID)}
local function search(c)
  for _, t in pairs(c:GetToolList(false)) do
    if string.find(t:GetAttrs().TOOLS_RegID, pluginId, 1, true) and t:GetInput("nodeId") == nodeId then return t end
  end
end
local comp, node
local comps = fu:GetCompList() or {{}}
for _, c in pairs(comps) do
  node = search(c)
  if node then comp = c break end
end
if not comp then
  local c = fu:GetCurrentComp()
  node = c and search(c)
  if node then comp = c end
end
if not comp then say("NONODE") os.exit(0) end
"""


def locate_lua(host: str, node_id: str, folder: str) -> str:
    # On Resolve's Fusion page a comp has no file, so the clip under the playhead names the takes.
    clip = """
local ok, name = pcall(function()
  return app:GetProjectManager():GetCurrentProject():GetCurrentTimeline():GetCurrentVideoItem():GetName()
end)
if ok and name then say("CLIP " .. name) end
""" if host == "resolve" else ""
    return _lua_header(host, node_id) + f"""
say("MAPPED " .. comp:MapPath({lua_string(folder)}))
say("COMP " .. (comp:GetAttrs().COMPS_FileName or ""))
local a = comp:GetAttrs()
say(string.format("RANGE %d %d", a.COMPN_RenderStart, a.COMPN_RenderEnd))
""" + clip


# cvt1.19, measured with LTX Inpaint Still in Resolve 2026-12-12: the render also moves Resolve's own playhead to the
# last rendered frame, and the next call to Resolve's timeline (the job's locate, for the clip's name) brings the comp
# there too, though its time had been put back. So that call is made here, and the time put back once more after it.
RESOLVE_PLAYHEAD_LUA = """
pcall(function()
  app:GetProjectManager():GetCurrentProject():GetCurrentTimeline():GetCurrentVideoItem()
  if keepTime then comp.CurrentTime = keepTime end
end)"""

# cvt1.19, measured in Fusion Studio 2026-12-12: there the playhead moves to the last rendered frame about 0.1 s after the
# render has returned, and the render range can go with it, after the script has put them back. So the script watches
# them for a second and puts them back each time they move.
WATCH_PLAYHEAD_LUA = """
for _ = 1, 10 do
  bmd.wait(0.1)
  local now = comp:GetAttrs()
  if (keepTime and comp.CurrentTime ~= keepTime) or now.COMPN_RenderStart ~= keep.COMPN_RenderStart or
      now.COMPN_RenderEnd ~= keep.COMPN_RenderEnd then
    pcall(function()
      comp:SetAttrs({ COMPN_RenderStart = keep.COMPN_RenderStart, COMPN_RenderEnd = keep.COMPN_RenderEnd })
      if keepTime then comp.CurrentTime = keepTime end
    end)
  end
end"""


def render_lua(host: str, node_id: str, token: str, first: int, last: int) -> str:
    """Renders the node over a range, the way a Saver is rendered: the node keeps each frame as it draws it. The new
    token tells it which reading the frames are for, and makes Fusion draw them again instead of using its cache."""
    return _lua_header(host, node_id) + f"""
node:SetInput("readToken", {lua_string(token)})
if node:GetInput("readToken") ~= {lua_string(token)} then say("PROBLEM the node did not take the reading") os.exit(0) end
-- cvt1.12: a scripted render leaves the comp's render range at Start-End and the current frame at End (measured in
-- Fusion Studio 2026-12-12): both are put back afterwards.
local keep = comp:GetAttrs()
local keepTime = comp.CurrentTime
comp:Lock()  -- no "Render completed" box to click away, and the viewer doesn't draw in between
local fine, ok = pcall(function()
  return comp:Render({{ Tool = node, Start = {int(first)}, End = {int(last)}, Wait = true, HiQ = true, MotionBlur = true }})
end)
comp:Unlock()
pcall(function()  -- never fails the render
  comp:SetAttrs({{ COMPN_RenderStart = keep.COMPN_RenderStart, COMPN_RenderEnd = keep.COMPN_RenderEnd }})
  if keepTime then comp.CurrentTime = keepTime end
end)""" + (RESOLVE_PLAYHEAD_LUA if host == "resolve" else "") + WATCH_PLAYHEAD_LUA + """
say(fine and ok and "RENDERED" or "PROBLEM the render failed or was cancelled, see the Console")
"""


def abort_lua(host: str, node_id: str) -> str:
    # The script that asked for the render was ended before it could unlock the comp.
    return _lua_header(host, node_id) + '\ncomp:AbortRender()\ncomp:Unlock()\nsay("ABORTED")\n'


def render(host: str, node_id: str, token: str, first: int, last: int) -> tuple[list[str], str]:
    """Waits for the whole render, however long. The plugin ends this process if it has to."""
    return _run(find_fuscript(host), render_lua(host, node_id, token, first, last), host, None)


def abort(host: str, node_id: str) -> tuple[list[str], str]:
    return _run(find_fuscript(host), abort_lua(host, node_id), host)


# cvt1.10: Chadwick's layout: a new patch goes to the left of the main chain and a little lower, its Merge 2 left
# of the node and the Loaders further left, flowing right toward the chain. The first row from 1.5 below the node
# with room for the whole tree, so a later Process never stacks its tools on the last ones. Tools can sit anywhere once they have been dragged, so this measures overlap in the flow's
# units instead of comparing grid cells. A tool is about 1 wide, and with its thumbnail showing about 1.6
# tall, and more when a long name wraps, so the tree's two rows are 2 apart and need 3 around them.
ROW_FOR_LUA = """
local function rowFor(x, y, taken)
  local row = y + 3  -- cvt1.11: Chadwick's layout, the matte row 3 below the node and the fill row 3 below that
  while true do
    local free = true
    for _, t in ipairs(taken) do
      if t[1] > x - 6.55 and t[1] < x - 0.95 and t[2] > row - 1.9 and t[2] < row + 4.9 then free = false end
    end
    if free then return row end
    row = row + 1
  end
end
"""


# The soft edge, in the comp and not in the files. No more than the matte's 6 pixels of Mask Grow, so it stays
# off what was removed.
MATTE_BLUR = 5.0


def tree_lua(host: str, node_id: str, take: str, fill: str, matte: str, start: int, count: int,
             box: tuple[int, int], frame: tuple[int, int], dry_run: bool = False, outpaint: bool = False,
             gains: tuple[float, float, float] | None = None) -> str:
    """Adds, and wires to each other, the tools that put a take back on the plate:

      matte Loader -> Uncrop -> Blur -> the Merge's mask
      fill Loader  -> Uncrop -> Merge (foreground, center 0.5, 0.5; background: what feeds this node)

    The matte row is on top, 3 below the node, and the fill row 3 below it, left of the node (cvt1.11).

    Nothing that was already in the comp is changed. box is the crop's left and bottom in the frame, and
    frame the plate's size if the tool feeding this node can't say. An Uncrop is a Crop tool set to the full
    size with negative offsets. dry_run only reports where the tree would go.

    outpaint (cvt1.16): what feeds the node is the Outpaint Canvas, whose alpha is the mask (0 over the picture). A
    ChannelBoolean_Solid_<take>, color as it is and alpha White, goes between it and the Merge's Background, or the
    picture came out of the Merge transparent (seen in Resolve 2026-12-12).

    gains (cvt1.17): a ColorGain_Match_<take>, R G B unlocked, between the fill's Uncrop and the Merge, below the
    Uncrop. It brings the model's color back to the plate's (recipe.color_match); delete it to see the raw fill."""
    return _lua_header(host, node_id) + f"""
local take = {lua_string(tool_name(take))}
local first, count = {int(start)}, {int(count)}
local last = first + count - 1
local left, bottom = {int(box[0])}, {int(box[1])}
local width, height = {int(frame[0])}, {int(frame[1])}
local input = node:FindMainInput(1)
local plate = input and input:GetConnectedOutput()
if plate then
  local a = plate:GetTool():GetAttrs()
  if (a.TOOLI_ImageWidth or 0) >= width and (a.TOOLI_ImageHeight or 0) >= height then
    width, height = a.TOOLI_ImageWidth, a.TOOLI_ImageHeight
  end
end
local flow = comp.CurrentFrame and comp.CurrentFrame.FlowView
local x, y = 0, 0
local taken = {{}}
if flow then
  x, y = flow:GetPos(node)
  for _, t in pairs(comp:GetToolList(false)) do
    local tx, ty = flow:GetPos(t)
    if tx then taken[#taken + 1] = {{tx, ty}} end
  end
  flow:Select()  -- a tool added beside a selected one is wired into its chain
end
{ROW_FOR_LUA}
local row = rowFor(x, y, taken)
say(string.format("SIZE %d %d", width, height))
if {str(dry_run).lower()} then say("WOULD " .. (x - 5.5) .. "," .. row) os.exit(0) end
comp:StartUndo("LTX Inpaint Video")
comp:Lock()
local done, why = pcall(function()
  local function add(id, name, dx, dy)
    local t = comp:AddTool(id, x - 5.5 + dx, row + dy)
    -- cvt1.13: AddTool cuts a half unit off toward zero (-5.5 became -5 in Fusion Studio, 2.5 became 2 in Resolve,
    -- 2026-12-12); SetPos keeps it, so each tool is moved to its place after it is added.
    if flow then flow:SetPos(t, x - 5.5 + dx, row + dy) flow:Select() end
    -- cvt1.18 (Chadwick): Fusion's tool type first, then the job, then the take: Crop_Uncrop_Fill_sh010_LTXInpaint_v001
    if name then t:SetAttrs({{TOOLS_Name = name .. "_" .. take}}) end
    return t
  end
  local function part(path, name, dy)
    local loader = add("Loader", "Loader_" .. name, 0, dy)
    loader.Clip[fu.TIME_UNDEFINED] = comp:ReverseMapPath(path)
    -- The order matters (measured in Resolve): Global In set past Global Out turns frames into held ones, and
    -- the Loader then shows one still. So Global Out first, then clear the holds, and the clip's in and out last.
    loader.GlobalOut[fu.TIME_UNDEFINED] = last
    loader.GlobalIn[fu.TIME_UNDEFINED] = first
    loader.HoldFirstFrame[fu.TIME_UNDEFINED] = 0
    loader.HoldLastFrame[fu.TIME_UNDEFINED] = 0
    loader.ClipTimeStart[fu.TIME_UNDEFINED] = 0
    loader.ClipTimeEnd[fu.TIME_UNDEFINED] = count - 1
    say(string.format("LOADER %s %d %d", loader.Name, loader.GlobalIn[fu.TIME_UNDEFINED], loader.GlobalOut[fu.TIME_UNDEFINED]))
    local crop = add("Crop", "Crop_Uncrop_" .. name, 1.5, dy)
    crop.KeepAspect = 0
    crop.KeepCentered = 0
    crop.XSize = width
    crop.YSize = height
    crop.XOffset = -left
    crop.YOffset = -bottom
    crop.Input:ConnectTo(loader.Output)
    say("UNCROP " .. crop.Name)
    return crop
  end
  -- cvt1.11: the mask row on top, the fill row 3 below it, the Blur straight above the Merge (his layout)
  local matte = part({lua_string(matte)}, "Matte", 0)
  local fill = part({lua_string(fill)}, "Fill", 3)
  local blur = add("Blur", nil, 3, 0)  -- this and the Merge keep Fusion's own names: Blur1, Merge1
  blur.XBlurSize = {MATTE_BLUR}
  blur.Input:ConnectTo(matte.Output)
  say("BLUR " .. blur.Name)
  local merge = add("Merge", nil, 3, 3)
  if plate and {str(outpaint).lower()} then
    local solid = add("ChannelBoolean", "ChannelBoolean_Solid", 3, 1.5)
    solid.ToRed = 4  -- Do Nothing: the color stays
    solid.ToGreen = 4
    solid.ToBlue = 4
    solid.ToAlpha = 16  -- White
    solid.Background:ConnectTo(plate)
    plate = solid.Output
    say("SOLID " .. solid.Name)
  end
  if plate then merge.Background:ConnectTo(plate) end
  local front = fill.Output
  if {"true" if gains else "false"} then
    local match = add("ColorGain", "ColorGain_Match", 1.5, 4.5)
    match.LockRGB = 0
    match.GainRed = {gains[0] if gains else 1}
    match.GainGreen = {gains[1] if gains else 1}
    match.GainBlue = {gains[2] if gains else 1}
    match.Input:ConnectTo(fill.Output)
    front = match.Output
    say("COLORMATCH " .. match.Name)
  end
  merge.Foreground:ConnectTo(front)
  merge.EffectMask:ConnectTo(blur.Output)
  say("MERGE " .. merge.Name)
end)
comp:Unlock()
comp:EndUndo(true)
if not done then say("PROBLEM " .. tostring(why):gsub("%c+", " ")) end
"""


def parse_output(text: str) -> list[str]:
    """The script's own lines. fuscript's banner and anything else are ignored."""
    return [line[len(PREFIX):].strip() for line in text.splitlines() if line.startswith(PREFIX)]


RESOLVE_SCRIPTING_OFF = ("Resolve's scripting is not reachable: set Preferences > System > General > "
                         "External scripting to Local")


def _run(fuscript: str, code: str, host: str = "fusion",
         timeout: float | None = TIMEOUT_SECONDS) -> tuple[list[str], str]:
    if not fuscript:
        return [], "the host's scripting tool was not found"
    try:
        done = subprocess.run([fuscript, "-l", "lua", "-x", code], capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], f"scripting did not answer ({type(exc).__name__})"
    lines = parse_output(done.stdout)
    if "NOHOST" in lines:
        return lines, RESOLVE_SCRIPTING_OFF if host == "resolve" else "could not reach Fusion's scripting"
    if "NONODE" in lines:
        return lines, "could not find this node in an open comp"
    if not lines:
        tail = (done.stdout + done.stderr).strip().splitlines()[-1:] or ["no output"]
        return lines, f"scripting failed: {tail[0][:120]}"
    return lines, ""


def tool_name(take: str) -> str:
    """A tool name has letters, numbers and underscores, and starts with a letter."""
    name = re.sub(r"[^A-Za-z0-9_]", "_", take)
    return name if name[:1].isalpha() else f"LTX_{name}"


def requested_folder(host: str, folder: str) -> str:
    """Resolve's Fusion page has no comp file: Comp: there is a general folder in Documents, shared by
    every project. ProjectMedia: is Resolve's own per-project location, so a comp brought over from
    Fusion Studio saves there too, in its VFX folder."""
    if host == "resolve" and folder.startswith("Comp:"):
        return "ProjectMedia:/VFX/" + folder[len("Comp:"):].lstrip("/")
    return folder


def unreachable(folder: str, users: str = "/Users", volumes: str = "/Volumes") -> str:
    """Why a folder can never be made on this Mac, or "" if it can (or if only trying will tell).
    A project or comp set up on another Mac keeps that Mac's paths: a home folder of a user who isn't
    on this Mac, or a drive that isn't mounted. macOS refuses to make either, with a bare "Permission
    denied" or "No such file", which says nothing about the real cause."""
    folder = os.path.normpath(os.path.expanduser(folder))
    for root, what in ((users, "home folder"), (volumes, "drive")):
        prefix = os.path.normpath(root) + os.sep
        if not folder.startswith(prefix):
            continue
        top = folder[len(prefix):].split(os.sep)[0]
        if top and not os.path.isdir(os.path.join(root, top)):
            if what == "drive":
                return f"the drive {top} isn't mounted"
            return f"{os.path.join(root, top)} is the home folder of a user who isn't on this Mac"
    return ""


def fix_for(folder: str) -> str:
    """What to change, in the words of the setting the user can see."""
    if folder.startswith("ProjectMedia:"):
        return ("The project was probably set up on another Mac: change Project media location in Project "
                "Settings > General Options > Working Folders, or choose a Output Folder")
    if folder.startswith("Comp:"):
        return "The comp was probably saved on another Mac: save it on this one, or choose a Output Folder"
    return "Choose a Output Folder on this Mac"


def choose_folder(requested: str, mapped: str, comp_saved: bool = True) -> tuple[str, bool]:
    """(folder to save in, True if it is the one asked for). Only a real absolute path counts, and Comp:
    only for a saved comp: otherwise it maps to a general folder, which looks like an answer but isn't."""
    if requested.startswith("Comp:") and not comp_saved:
        mapped = ""
    if mapped.startswith("/"):
        return mapped, True
    if requested.startswith("/") or requested.startswith("~"):
        return os.path.expanduser(requested), True
    return os.path.expanduser(FALLBACK_FOLDER), False


def locate(host: str, node_id: str, folder: str, fuscript: str | None = None) -> dict:
    """Before the job: where takes go, the comp's name and its render range. Never raises."""
    fuscript = find_fuscript(host) if fuscript is None else fuscript
    folder = requested_folder(host, folder)
    lines, problem = _run(fuscript, locate_lua(host, node_id, folder), host)
    mapped = next((line[7:] for line in lines if line.startswith("MAPPED ")), "")
    comp_file = next((line[5:] for line in lines if line.startswith("COMP ")), "")
    clip = next((line[5:] for line in lines if line.startswith("CLIP ")), "")
    ends = next((line[6:].split() for line in lines if line.startswith("RANGE ")), [])
    frames = (int(ends[0]), int(ends[1])) if len(ends) == 2 and int(ends[1]) >= int(ends[0]) else None
    target, wanted = choose_folder(folder, mapped, bool(comp_file) or host == "resolve")
    stem = os.path.splitext(os.path.basename(comp_file or clip))[0]
    if not problem and not wanted:
        problem = f"{folder} has no location here" + (": save the comp first" if folder.startswith("Comp:") else "")
    why = unreachable(target) if wanted else ""
    if why:
        # Found now, before the slow part, so the takes still get saved and loaded, in the fallback folder.
        problem = f"{target} can't be made: {why}. {fix_for(folder)}"
        target, wanted = os.path.expanduser(FALLBACK_FOLDER), False
    return {"folder": target, "wanted": wanted, "comp_name": stem, "problem": problem, "fuscript": fuscript,
            "requested": folder, "range": frames}


def deliver(where: dict, host: str, node_id: str, take: str, start: int, count: int,  # noqa: PLR0913
            box: tuple[int, int], frame: tuple[int, int], outpaint: bool = False,
            gains: tuple[float, float, float] | None = None) -> tuple[str, str]:
    """Moves the finished take, a folder of EXRs, from the cache to the chosen folder and adds its tools.
    Returns where it is now, and what to tell the user (empty if all went well)."""
    folder, notes = where["folder"], []
    target = os.path.join(folder, os.path.basename(take))
    try:
        os.makedirs(folder, exist_ok=True)
        shutil.copytree(take, target + ".part", copy_function=shutil.copyfile)
        os.rename(target + ".part", target)  # complete or not there at all
    except OSError as exc:
        shutil.rmtree(target + ".part", ignore_errors=True)
        why = unreachable(folder)
        reason = f"{why}. {fix_for(where.get('requested', ''))}" if why else str(exc)[:200]
        notes.append(f"Could not save to {folder}: {reason}. The take stays in the plugin's cache: {take}.")
        target = take
    else:
        shutil.rmtree(take, ignore_errors=True)
        if not where["wanted"]:
            notes.append(f"Saved to {folder} because {where['problem']}.")
    files = [recipe.frame_file(target, part, start, start + count - 1) for part in ("fill", "matte")]
    lines, problem = _run(where["fuscript"], tree_lua(host, node_id, os.path.basename(target), *files, start, count,
                                                      box, frame, outpaint=outpaint, gains=gains), host)
    problem = problem or next((line[8:][:160] for line in lines if line.startswith("PROBLEM ")), "")
    if problem or not any(line.startswith("MERGE ") for line in lines):
        notes.append(f"The Loaders, Uncrops, Blur and Merge were not all added: {problem or 'scripting stopped early'}.")
    return target, " ".join(notes)
