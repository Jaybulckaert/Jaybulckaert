import os
import subprocess
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from splatkit import ply3dgs, similarity, transform_splat, preview  # noqa: E402

rng = np.random.default_rng(42)


def rand_rot():
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def quat_to_mat(q):
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def fake_splat(n=500):
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + \
            [f"f_rest_{i}" for i in range(45)] + ["opacity"] + \
            [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    d = np.zeros(n, dtype=[(k, "<f4") for k in names])
    for k in names:
        d[k] = rng.normal(size=n)
    for i in range(3):
        d[f"scale_{i}"] = rng.uniform(-4, -1, n)
    return d


def test_umeyama_recovers_known_transform():
    R, s, t = rand_rot(), 3.7, np.array([12.0, -4.0, 2.5])
    src = rng.uniform(-10, 10, (6, 3))
    dst = src @ (s * R).T + t
    M, scale, res = similarity.umeyama(src, dst)
    assert abs(scale - s) < 1e-9
    assert np.allclose(M[:3, :3], s * R) and np.allclose(M[:3, 3], t)
    assert res.max() < 1e-9


def test_umeyama_with_click_noise():
    R, s, t = rand_rot(), 0.8, np.array([1.0, 2.0, 3.0])
    src = rng.uniform(-20, 20, (6, 3))
    dst = src @ (s * R).T + t + rng.normal(scale=0.05, size=(6, 3))
    _, scale, res = similarity.umeyama(src, dst)
    assert abs(scale - s) < 0.01 and res.max() < 0.2


def test_ply_roundtrip():
    d = fake_splat()
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "a.ply")
        ply3dgs.write(p, d)
        back = ply3dgs.read(p)
    assert back.dtype == d.dtype and np.array_equal(back, d)


def test_transform_moves_gaussians_correctly():
    d = fake_splat()
    R, s, t = rand_rot(), 2.5, np.array([100.0, -50.0, 7.0])
    M = np.eye(4); M[:3, :3] = s * R; M[:3, 3] = t
    out = transform_splat.transform(d, M)
    xyz = np.stack([d[k] for k in "xyz"], 1).astype(np.float64)
    new = np.stack([out[k] for k in "xyz"], 1)
    assert np.allclose(new, xyz @ (s * R).T + t, atol=1e-3)
    # Each Gaussian's covariance must become s^2 R Sigma R^T.
    for i in range(20):
        q0 = np.array([d[f"rot_{j}"][i] for j in range(4)], dtype=np.float64)
        q1 = np.array([out[f"rot_{j}"][i] for j in range(4)], dtype=np.float64)
        S0 = np.diag(np.exp([d[f"scale_{j}"][i] for j in range(3)]).astype(np.float64))
        S1 = np.diag(np.exp([out[f"scale_{j}"][i] for j in range(3)]).astype(np.float64))
        C0 = quat_to_mat(q0) @ S0 @ S0 @ quat_to_mat(q0).T
        C1 = quat_to_mat(q1) @ S1 @ S1 @ quat_to_mat(q1).T
        assert np.allclose(C1, s * s * R @ C0 @ R.T, rtol=1e-4, atol=1e-8)
    assert all((out[f"f_rest_{i}"] == 0).all() for i in range(45))
    assert np.array_equal(out["f_dc_0"], d["f_dc_0"])


def test_cli_end_to_end():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = fake_splat()
    M = np.eye(4); M[:3, 3] = [5, 6, 7]
    with tempfile.TemporaryDirectory() as tmp:
        inp, tj, outp, prev = (os.path.join(tmp, n) for n in ("in.ply", "t.json", "out.ply", "p.ply"))
        ply3dgs.write(inp, d)
        similarity.save_transform(tj, M, 1.0, [0.0])
        subprocess.run([sys.executable, "-m", "splatkit.transform_splat", inp, tj, outp], cwd=root, check=True)
        subprocess.run([sys.executable, "-m", "splatkit.preview", outp, prev, "--max-points", "100"], cwd=root, check=True)
        out, pv = ply3dgs.read(outp), ply3dgs.read(prev)
    assert np.allclose(out["x"], d["x"] + 5, atol=1e-5)
    assert len(pv) == 100 and pv.dtype.names == ("x", "y", "z", "red", "green", "blue")
