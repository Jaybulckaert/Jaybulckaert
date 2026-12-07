# Knife Life — "reskin a building with a splat" proof of concept

Goal: take one real building, capture it with the gear on hand, and make it appear
photoreal in Unreal **exactly on top of** the existing Knife Life model of that building.

How it really works: the splat does not wrap the mesh. The two sit in the same space.
The **mesh** is kept for collision, physics and gameplay but hidden from view. The
**splat** is what the player sees. This kit does the hard part: lining them up.

```
capture ──► frames ──► splat (Postshot) ──► crop ──► align in Blender ──► transform splat ──► Unreal
 drone 360    extract_frames.py                         blender_align.py    transform_splat
 Osmo Pocket                                            (4-6 point pairs)
```

Needs: Python 3 with `numpy`, `ffmpeg`, Blender 4.x, Unreal 5 with a Gaussian-splat plugin,
and a splat trainer (Jawset Postshot is the easiest; it needs an NVIDIA GPU).

---

## 1. Capture (one building, ~30–45 min on site)

**Light:** overcast is best. The splat freezes the lighting forever. In the Arctic,
low sun gives long hard shadows; avoid them when you can. Snow cover changes how the
building looks, so pick the season you want the game to show.

**Antigravity 360 drone** (record at max resolution and bitrate):
- Slow orbits around the building at 3 heights: about roof level, 1.5× roof, 2.5× roof.
  Aim for one full orbit per 60–90 s. Slow speed beats everything else.
- One slow low pass (3–5 m up) along each street side. This is the **bridge** that
  links the drone frames to the ground frames.

**Osmo Pocket 4** (4K, fixed exposure and white balance, high shutter speed so frames are
sharp, gimbal in follow mode):
- Walk each facade slowly about 3–5 m from the wall, twice: once at chest height and once
  held high.
- Overlap generously at every corner; keep walking around corners, don't stop and restart.

## 2. Frames

Export the drone clip from the Antigravity/Insta360 desktop app as a flat
**equirectangular** MP4 (the 2:1 "world map" layout), then:

```bash
python scripts/extract_frames.py drone_equirect.mp4 frames/drone  --equirect --fps 2
python scripts/extract_frames.py pocket.mp4         frames/pocket  --fps 2
```

Each 360 frame becomes 9 normal views (8 looking around and slightly down, plus 1 straight
down). Delete views full of sky, or of you, before training. Aim for a few hundred to
~1,500 frames for one building.

## 3. Train the splat

In Postshot, drop in **both** `frames/drone` and `frames/pocket` together so it solves them
as one scene. Train, then export the splat as **.ply**.
(COLMAP/GLOMAP + gsplat or Brush also work if you prefer open source.)

Crop to just the building in SuperSplat (free, in the browser): delete ground, sky,
neighbours and floaters. Export as a normal `.ply`, not the compressed format.

## 4. Align to the Knife Life model (Blender)

```bash
python -m splatkit.preview building_splat.ply building_preview.ply
```

1. In Blender: import the building model from Unreal (FBX), then import
   `building_preview.ply` (File > Import > Stanford PLY) and rename it `splat_preview`.
2. Pick 4–6 features visible on both, spread across different corners **and** heights
   (roof corners, base of wall corners, door corners).
   For each: put an Empty on the splat point named `SRC.1`, `SRC.2`, … and an Empty on
   the same spot on the model named `DST.1`, `DST.2`, …
3. Open `scripts/blender_align.py` in Blender's Text Editor, press **Run Script**.
   The preview snaps onto the model, the error per pair prints to the console, and
   `splat_transform.json` is saved next to your .blend.
   - The console shows `scale`. That fixes the size, because a camera-only capture
     doesn't know real-world size.
   - Errors under ~0.1–0.2 m are good for this demo. One big error usually means a
     mis-numbered pair.

Then apply that transform to the full-quality splat:

```bash
python -m splatkit.transform_splat building_splat.ply splat_transform.json building_aligned.ply
```

The script zeroes the higher-order colour terms (the subtle view-dependent shine), because
they can't be correctly rotated yet. The splat looks very slightly flatter but correct from
every angle. Use `--keep-sh` to keep them unrotated if the rotation was small.

## 5. Unreal

1. Install a Gaussian-splat plugin that supports your UE version (options include
   XScene's open-source 3DGS plugin, Postshot's UE plugin, Luma's, Volinga's; check
   which is current).
2. Import `building_aligned.ply` and place it at the **same transform as the building
   model**.
3. **One-time axis calibration:** Blender and Unreal (and each splat plugin) use different
   axis and unit conventions. If the splat comes in mirrored, sideways or 100× too small,
   fix it with a fixed rotation and scale on the splat actor (typically scale ×100 for
   metres → centimetres, and/or Y × −1 or a 90° X rotation). Write the fix down. It's the
   same for every building after that.
4. On the building mesh actor: **Rendering → Actor Hidden in Game = on** (collision still
   works). Turn on **Cast Hidden Shadow** if you want it to keep casting shadows.
5. Play in the editor and walk into the wall. If you're blocked exactly at the visible
   surface, the demo works.

---

## Layout

| Path | What |
|---|---|
| `scripts/extract_frames.py` | Video → frames; 360 equirect → normal views (ffmpeg) |
| `splatkit/preview.py` | Lightweight coloured point preview of a splat for Blender |
| `scripts/blender_align.py` | Point-pair alignment inside Blender, writes `splat_transform.json` |
| `splatkit/transform_splat.py` | Applies the transform to every Gaussian (position, rotation, size) |
| `splatkit/similarity.py` | Umeyama similarity solve (scale + rotation + translation) |
| `splatkit/ply3dgs.py` | Dependency-free 3DGS .ply reader/writer |
| `tests/` | `python -m pytest tests`: verifies the maths, including covariance correctness |

## Known limits of this demo

- Not geolocated: the splat is aligned to *your model*, not to true GPS. Real-world
  georeferencing (public LiDAR or RTK ground targets) is the next stage.
- If the existing model's proportions differ from the real building, the best fit is
  a compromise. That shows up as large alignment errors. Fix it by adjusting the model
  to match the splat, not the other way round.
- Lighting is baked into the splat; a day/night cycle won't relight it.
