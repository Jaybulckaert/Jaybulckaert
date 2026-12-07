"""Blender: line the splat up with the existing Knife Life building model.

Setup in Blender (4.x):
  1. Import the building model (the one exported from Unreal).
  2. File > Import > Stanford PLY: the PREVIEW ply made by `python -m splatkit.preview`.
     Rename that object to  splat_preview .
  3. Pick 4-6 features you can see on both (roof corners, door corners, base of a wall
     corner). Spread them out: different corners AND different heights.
     For each feature:
        - click the point on the splat preview (Shift+S > Cursor to Selected in Edit Mode
          on a vertex, or just Shift+right-click on it), Shift+A > Empty > Plain Axes,
          name it  SRC.1, SRC.2 ...
        - do the same on the building model, naming it  DST.1, DST.2 ... (same numbers)
  4. Open this file in the Text Editor, set KIT_DIR below if needed, press Run Script.

Result: the splat preview jumps onto the building, the error per point is printed
(System Console / terminal), and splat_transform.json is written next to the .blend.
Then run:  python -m splatkit.transform_splat full_splat.ply splat_transform.json aligned.ply
"""
import os
import sys
import bpy
from mathutils import Matrix

KIT_DIR = r""          # path to the knife-life-splat-poc folder; blank = auto-detect
SPLAT_OBJECT = "splat_preview"


def kit_dir():
    if KIT_DIR:
        return KIT_DIR
    for t in bpy.data.texts:
        if t.filepath and os.path.basename(t.filepath) == "blender_align.py":
            return os.path.dirname(os.path.dirname(bpy.path.abspath(t.filepath)))
    raise RuntimeError("Set KIT_DIR at the top of this script")


sys.path.insert(0, kit_dir())
import numpy as np                                    # noqa: E402
from splatkit.similarity import umeyama, save_transform  # noqa: E402


def pairs():
    def collect(prefix):
        return {o.name.split(".", 1)[1]: o for o in bpy.data.objects
                if o.name.startswith(prefix + ".") and o.type == "EMPTY"}
    src, dst = collect("SRC"), collect("DST")
    keys = sorted(set(src) & set(dst), key=lambda k: (len(k), k))
    missing = sorted(set(src) ^ set(dst))
    if missing:
        print("WARNING: unmatched markers ignored:", missing)
    return keys, src, dst


def main():
    splat = bpy.data.objects.get(SPLAT_OBJECT)
    if splat is None:
        raise RuntimeError(f"No object named {SPLAT_OBJECT!r}")
    keys, src, dst = pairs()
    if len(keys) < 3:
        raise RuntimeError(f"Need >= 3 matched SRC./DST. pairs, found {len(keys)}")
    to_local = splat.matrix_world.inverted()
    # SRC points expressed in the splat FILE's own coordinates; DST in world coordinates.
    S = np.array([list(to_local @ src[k].matrix_world.translation) for k in keys])
    D = np.array([list(dst[k].matrix_world.translation) for k in keys])
    M, scale, res = umeyama(S, D)
    for k, r in zip(keys, res):
        print(f"  pair {k}: error {r:.3f} m")
    rms = float(np.sqrt(np.mean(res ** 2)))
    print(f"scale {scale:.4f}, RMS error {rms:.3f} m")
    if rms > 0.5:
        print("WARNING: large error -- check for a mis-numbered pair or a mis-clicked point")
    # Move the preview (and the SRC markers riding on it) so you can eyeball the fit.
    old = splat.matrix_world.copy()
    new = Matrix([list(r) for r in M])
    splat.matrix_world = new
    for k in src:
        src[k].matrix_world = new @ old.inverted() @ src[k].matrix_world
    blend_dir = os.path.dirname(bpy.data.filepath) or kit_dir()
    out = os.path.join(blend_dir, "splat_transform.json")
    save_transform(out, M, scale, res, note=f"pairs: {keys}")
    print("wrote", out)


main()
