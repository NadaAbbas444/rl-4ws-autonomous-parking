"""2D geometry helpers: oriented rectangles, SAT collision and lidar ray casting."""
from __future__ import annotations

import numpy as np


def rect_corners(cx: float, cy: float, yaw: float, length: float, width: float) -> np.ndarray:
    """(4, 2) corners of an oriented rectangle, counter-clockwise."""
    c, s = np.cos(yaw), np.sin(yaw)
    hl, hw = length / 2.0, width / 2.0
    local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([cx, cy])


def _axes(corners: np.ndarray) -> np.ndarray:
    e = np.roll(corners, -1, axis=0)[:2] - corners[:2]
    n = np.stack([-e[:, 1], e[:, 0]], axis=1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def rects_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis test for two convex quadrilaterals given as (4, 2) corners."""
    for axis in np.vstack([_axes(a), _axes(b)]):
        pa, pb = a @ axis, b @ axis
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False
    return True


def rect_inside(inner: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float) -> bool:
    return bool(
        (inner[:, 0] >= xmin).all()
        and (inner[:, 0] <= xmax).all()
        and (inner[:, 1] >= ymin).all()
        and (inner[:, 1] <= ymax).all()
    )


def rect_edges(corners: np.ndarray) -> np.ndarray:
    """(4, 2, 2) edge segments of a rectangle."""
    return np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)


def raycast(
    origin: np.ndarray, angles: np.ndarray, segments: np.ndarray, max_range: float
) -> np.ndarray:
    """Distance along each ray (world-frame angles) to the nearest segment.

    origin: (2,), angles: (N,), segments: (M, 2, 2). Returns (N,) clipped to max_range.
    """
    d = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (N, 2)
    a = segments[:, 0, :]  # (M, 2)
    e = segments[:, 1, :] - a  # (M, 2)
    ao = a - origin  # (M, 2)
    denom = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]  # (N, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (ao[None, :, 0] * e[None, :, 1] - ao[None, :, 1] * e[None, :, 0]) / denom
        u = (ao[None, :, 0] * d[:, None, 1] - ao[None, :, 1] * d[:, None, 0]) / denom
    hit = (np.abs(denom) > 1e-12) & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
    t = np.where(hit, t, np.inf)
    return np.minimum(t.min(axis=1), max_range)
