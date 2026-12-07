"""Similarity transform (scale + rotation + translation) from point pairs.

Umeyama (1991): finds s, R, t minimising sum ||dst_i - (s R src_i + t)||^2.
Needs >= 3 non-collinear pairs; 4-6 spread-out pairs is better.
"""
import json
import numpy as np


def umeyama(src, dst):
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("src and dst must both be (N, 3) arrays")
    n = src.shape[0]
    if n < 3:
        raise ValueError("need at least 3 point pairs")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = (xs ** 2).sum() / n
    if var_s < 1e-12:
        raise ValueError("source points are coincident")
    cov = xd.T @ xs / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1  # prevent a mirror solution
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / var_s
    t = mu_d - s * R @ mu_s
    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = t
    residuals = np.linalg.norm((src @ (s * R).T + t) - dst, axis=1)
    return M, float(s), residuals


def save_transform(path, M, scale, residuals, note=""):
    with open(path, "w") as f:
        json.dump({
            "matrix_4x4_row_major": np.asarray(M).tolist(),
            "scale": scale,
            "residuals": [float(r) for r in residuals],
            "rms_residual": float(np.sqrt(np.mean(np.square(residuals)))),
            "note": note,
        }, f, indent=2)


def load_transform(path):
    with open(path) as f:
        return np.array(json.load(f)["matrix_4x4_row_major"], dtype=np.float64)


def decompose(M):
    """Split a similarity matrix into (scale, R, t)."""
    A = M[:3, :3]
    s = np.cbrt(np.linalg.det(A))
    if s <= 0:
        raise ValueError("matrix contains a mirror or is degenerate")
    return s, A / s, M[:3, 3]
