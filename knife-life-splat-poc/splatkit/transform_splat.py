"""Apply a similarity transform (from the Blender alignment step) to a 3DGS splat .ply.

Moves each Gaussian's centre, rotates its orientation quaternion, and grows/shrinks its
scale. Higher-order spherical harmonics (view-dependent shine) are NOT rotated; by default
they are zeroed so colours stay correct from every angle (slightly flatter look).
Use --keep-sh to keep them unrotated if the rotation is small.

usage: python -m splatkit.transform_splat in.ply transform.json out.ply [--keep-sh]
"""
import argparse
import numpy as np
from . import ply3dgs
from .similarity import load_transform, decompose


def quat_mul(a, b):
    """Hamilton product, quaternions as (w, x, y, z) rows."""
    aw, ax, ay, az = a.T
    bw, bx, by, bz = b.T
    return np.stack([aw*bw - ax*bx - ay*by - az*bz,
                     aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw], axis=1)


def matrix_to_quat(R):
    tr = np.trace(R)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        q = [0.25*S, (R[2,1]-R[1,2])/S, (R[0,2]-R[2,0])/S, (R[1,0]-R[0,1])/S]
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        S = np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2
        q = [(R[2,1]-R[1,2])/S, 0.25*S, (R[0,1]+R[1,0])/S, (R[0,2]+R[2,0])/S]
    elif R[1,1] > R[2,2]:
        S = np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2
        q = [(R[0,2]-R[2,0])/S, (R[0,1]+R[1,0])/S, 0.25*S, (R[1,2]+R[2,1])/S]
    else:
        S = np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2
        q = [(R[1,0]-R[0,1])/S, (R[0,2]+R[2,0])/S, (R[1,2]+R[2,1])/S, 0.25*S]
    q = np.array(q)
    return q / np.linalg.norm(q)


def transform(data, M, keep_sh=False):
    s, R, t = decompose(M)
    out = data.copy()
    xyz = np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float64)
    xyz = xyz @ (s * R).T + t
    out["x"], out["y"], out["z"] = xyz.T
    names = data.dtype.names
    if all(f"rot_{i}" in names for i in range(4)):
        q = np.stack([data[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        qn = quat_mul(np.broadcast_to(matrix_to_quat(R), q.shape), q)
        for i in range(4):
            out[f"rot_{i}"] = qn[:, i]
    for i in range(3):
        if f"scale_{i}" in names:          # 3DGS stores log(scale)
            out[f"scale_{i}"] = data[f"scale_{i}"] + np.log(s)
    if all(n in names for n in ("nx", "ny", "nz")):
        nrm = np.stack([data["nx"], data["ny"], data["nz"]], 1) @ R.T
        out["nx"], out["ny"], out["nz"] = nrm.T
    if not keep_sh:
        for n in names:
            if n.startswith("f_rest_"):
                out[n] = 0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("transform_json")
    ap.add_argument("output")
    ap.add_argument("--keep-sh", action="store_true")
    a = ap.parse_args()
    data = ply3dgs.read(a.input)
    out = transform(data, load_transform(a.transform_json), a.keep_sh)
    ply3dgs.write(a.output, out)
    print(f"wrote {len(out):,} splats -> {a.output}")


if __name__ == "__main__":
    main()
