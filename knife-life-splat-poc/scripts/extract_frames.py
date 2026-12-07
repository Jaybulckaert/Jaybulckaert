#!/usr/bin/env python3
"""Turn capture video into still frames for the camera solve.

Normal video (Osmo Pocket):
    python scripts/extract_frames.py pocket.mp4 frames/pocket --fps 2

360 video (Antigravity drone) -- first export it from the Antigravity/Insta360 desktop app
as a flat EQUIRECTANGULAR mp4 (the 2:1 "world map" layout), then:
    python scripts/extract_frames.py drone_equirect.mp4 frames/drone --fps 2 --equirect

Each 360 frame becomes several normal 90-degree "virtual camera" views (a ring looking
slightly down plus one straight down), which is what photogrammetry/splat tools expect.
Needs ffmpeg on PATH.
"""
import argparse
import os
import shutil
import subprocess
import sys

# (name, yaw, pitch) in degrees. Pitch negative = looking down. Tuned for a drone.
# ffmpeg wants yaw in -180..180, so 225 deg is passed as -135 etc.
DEFAULT_VIEWS = [(f"ring{y:03d}", ((y + 180) % 360) - 180, -25) for y in range(0, 360, 45)] + [("down", 0, -90)]


def build_cmd(video, out_dir, fps, equirect, size, quality, views):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-i", video]
    if not equirect:
        os.makedirs(out_dir, exist_ok=True)
        return cmd + ["-vf", f"fps={fps}", "-q:v", str(quality),
                      os.path.join(out_dir, "frame_%05d.jpg")]
    n = len(views)
    parts = [f"[0:v]fps={fps},split={n}" + "".join(f"[s{i}]" for i in range(n))]
    for i, (_, yaw, pitch) in enumerate(views):
        parts.append(f"[s{i}]v360=e:flat:yaw={yaw}:pitch={pitch}:h_fov=90:v_fov=90:"
                     f"w={size}:h={size}[o{i}]")
    cmd += ["-filter_complex", ";".join(parts)]
    for i, (name, _, _) in enumerate(views):
        os.makedirs(out_dir, exist_ok=True)
        cmd += ["-map", f"[o{i}]", "-q:v", str(quality),
                os.path.join(out_dir, f"{name}_%05d.jpg")]
    return cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("out_dir")
    ap.add_argument("--fps", type=float, default=2.0, help="frames per second to keep (default 2)")
    ap.add_argument("--equirect", action="store_true", help="input is 360 equirectangular video")
    ap.add_argument("--size", type=int, default=1600, help="pixel size of each 360 view (default 1600)")
    ap.add_argument("--quality", type=int, default=2, help="JPEG quality 2 (best) .. 31")
    ap.add_argument("--dry-run", action="store_true", help="print the ffmpeg command only")
    a = ap.parse_args()
    if not a.dry_run and shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH")
    cmd = build_cmd(a.video, a.out_dir, a.fps, a.equirect, a.size, a.quality, DEFAULT_VIEWS)
    print(" ".join(cmd))
    if not a.dry_run:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
