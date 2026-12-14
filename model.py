"""model.py -- the 3D CNN (RangeNet), the Fibonacci direction sampler and the positive-definite
tensor fitting used by the released checkpoint.

Extracted from the experiment code so that the release is self-contained:
the model takes a 2-channel 32x32x32 input (z-scored IDW grade grid + validity mask) and
outputs 64 directional ranges.
"""
import numpy as np
import torch
import torch.nn as nn

N_DIR = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fibonacci_sphere(n):
    pts = []
    phi = np.pi * (3 - np.sqrt(5))
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n
        r = np.sqrt(1 - z * z)
        theta = phi * i
        pts.append([r * np.cos(theta), r * np.sin(theta), z])
    return np.array(pts, dtype=np.float64)


def fit_anisotropy_tensor(directions, ranges):
    """Unconstrained least-squares fit of D to 1/r_i^2 = u_i^T D u_i."""
    A = []
    b = []
    for u, r in zip(directions, ranges):
        ux, uy, uz = u
        A.append([ux * ux, uy * uy, uz * uz, 2 * ux * uy, 2 * ux * uz, 2 * uy * uz])
        b.append(1.0 / (r * r))
    A = np.array(A)
    b = np.array(b)
    d = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.array([[d[0], d[3], d[4]],
                     [d[3], d[1], d[5]],
                     [d[4], d[5], d[2]]])


def tensor_to_axes_angles(D):
    eigvals, eigvecs = np.linalg.eigh(D)
    eigvals = np.maximum(eigvals, 1.0 / (500.0 ** 2))
    order = np.argsort(eigvals)
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    axes = 1.0 / np.sqrt(eigvals)
    return axes, eigvecs


def fit_tensor_psd(directions, ranges):
    """Positive-definite tensor fit: D = L L^T (Cholesky parameterization), so all eigenvalues
    are positive and the axis lengths are finite and physically interpretable."""
    from scipy.optimize import least_squares

    U = np.asarray(directions, dtype=np.float64)
    b = 1.0 / (np.asarray(ranges, dtype=np.float64) ** 2)

    A = np.array([[ux * ux, uy * uy, uz * uz, 2 * ux * uy, 2 * ux * uz, 2 * uy * uz] for ux, uy, uz in U])
    d = np.linalg.lstsq(A, b, rcond=None)[0]
    D0 = np.array([[d[0], d[3], d[4]], [d[3], d[1], d[5]], [d[4], d[5], d[2]]])
    w, V = np.linalg.eigh(D0)
    w = np.abs(w) + 1e-6
    D_psd = (V * w) @ V.T
    L0 = np.linalg.cholesky(D_psd + np.eye(3) * 1e-8)

    p0 = np.array([
        np.log(max(L0[0, 0], 1e-8)), L0[1, 0], np.log(max(L0[1, 1], 1e-8)),
        L0[2, 0], L0[2, 1], np.log(max(L0[2, 2], 1e-8)),
    ])

    def unpack(p):
        return np.array([[np.exp(p[0]), 0, 0],
                         [p[1], np.exp(p[2]), 0],
                         [p[3], p[4], np.exp(p[5])]])

    def residual(p):
        L = unpack(p)
        LtU = U @ L
        quad = np.einsum('ij,ij->i', LtU, LtU)
        return quad - b

    res = least_squares(residual, p0, method='lm', max_nfev=20000)
    L = unpack(res.x)
    return L @ L.T


def tensor_to_axes_angles_psd(D):
    eigvals, eigvecs = np.linalg.eigh(D)
    order = np.argsort(eigvals)
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    axes = 1.0 / np.sqrt(np.maximum(eigvals, 1e-16))
    return axes, eigvecs


def angle_between(v1, v2):
    cos = np.clip(np.abs(np.dot(v1, v2)), 0, 1)
    return np.degrees(np.arccos(cos))


class RangeNet(nn.Module):
    """Four-block 3D CNN: (2, 32, 32, 32) -> 64 directional ranges."""

    def __init__(self, out_dim=N_DIR):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(2, 16, 3, padding=1), nn.BatchNorm3d(16), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(16, 32, 3, padding=1), nn.BatchNorm3d(32), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(32, 64, 3, padding=1), nn.BatchNorm3d(64), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(64, 128, 3, padding=1), nn.BatchNorm3d(128), nn.ReLU(), nn.AdaptiveAvgPool3d((1, 1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, out_dim)
        )

    def forward(self, x):
        return self.head(self.features(x))
