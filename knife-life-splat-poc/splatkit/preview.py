"""Make a light coloured point-cloud preview of a splat, for picking alignment points in Blender.

A full splat can be millions of Gaussians; this keeps a random subset of centres with their
base colour so Blender's built-in PLY importer can open it quickly.

usage: python -m splatkit.preview in_splat.ply preview.ply [--max-points 400000]
"""
import argparse
import numpy as np
from . import ply3dgs

SH_C0 = 0.28209479177387814  # zeroth-order spherical-harmonic constant


def make_preview(data, max_points=400_000, seed=0):
    idx = np.arange(len(data))
    if len(idx) > max_points:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_points, replace=False))
    d = data[idx]
    out = np.zeros(len(d), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                  ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for k in "xyz":
        out[k] = d[k]
    names = d.dtype.names
    for i, c in enumerate(("red", "green", "blue")):
        if f"f_dc_{i}" in names:
            out[c] = np.clip((0.5 + SH_C0 * d[f"f_dc_{i}"]) * 255, 0, 255).astype("u1")
        elif c in names:
            out[c] = d[c]
        else:
            out[c] = 200
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--max-points", type=int, default=400_000)
    a = ap.parse_args()
    out = make_preview(ply3dgs.read(a.input), a.max_points)
    ply3dgs.write(a.output, out)
    print(f"wrote preview with {len(out):,} points -> {a.output}")


if __name__ == "__main__":
    main()
