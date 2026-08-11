from dataclasses import dataclass

import numpy as np


@dataclass
class OffsetResult:
    points: np.ndarray
    segments: np.ndarray
    offset_segments: np.ndarray
    intersection_points: np.ndarray
    intersection_pairs: np.ndarray
    offset: float

def cross2d(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def extract_segments(points, closed):
    """Return directed line segments with shape (segment_count, 2, 2)."""
    starts = points if closed else points[:-1]
    ends = np.roll(points, -1, axis=0) if closed else points[1:]
    return np.stack((starts, ends), axis=1)


def offset_segments(segments, offset):
    """Translate each directed segment along its right-hand unit normal."""
    directions = segments[:, 1] - segments[:, 0]
    right_normals = np.column_stack((directions[:, 1], -directions[:, 0]))
    right_normals /= np.linalg.norm(right_normals, axis=1)[:, None]
    return segments + offset * right_normals[:, None, :]


def segment_intersections(segments):
    """Return intersections and segment indices for all unique segment pairs."""
    starts = segments[:, 0]
    directions = segments[:, 1] - starts
    first = directions[:, None]
    second = directions[None, :]
    delta = starts[None, :] - starts[:, None]

    denominator = cross2d(first, second)
    scale = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    nonparallel = np.abs(denominator) > 16 * np.finfo(float).eps * scale

    t = np.full_like(denominator, np.nan)
    u = np.full_like(denominator, np.nan)
    np.divide(
        cross2d(delta, second),
        denominator,
        out=t,
        where=nonparallel,
    )
    np.divide(
        cross2d(delta, first),
        denominator,
        out=u,
        where=nonparallel,
    )

    intersects = nonparallel & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    intersects &= np.triu(np.ones_like(intersects, dtype=bool), k=1)
    pairs = np.argwhere(intersects)
    points = starts[pairs[:, 0]] + t[intersects, None] * directions[pairs[:, 0]]
    return points, pairs


def evaluate_polyline(points, closed, offset):
    """Run the offset pipeline and return its inputs and intermediate results."""
    segments = extract_segments(points, closed)
    shifted_segments = offset_segments(segments, offset)
    intersections, pairs = segment_intersections(shifted_segments)
    return OffsetResult(
        points=points,
        segments=segments,
        offset_segments=shifted_segments,
        intersection_points=intersections,
        intersection_pairs=pairs,
        offset=offset,
    )


# arc stuff

def find_valid_arcs(points, closed):
    if closed:
        directed_edges = np.roll(points, -1, axis=0) - points
        cross = cross2d(np.roll(directed_edges, 1, axis=0), directed_edges)
        assert cross.shape[0] == points.shape[0]
        return cross > 0
    else:
        directed_edges = points[1:] - points[:-1]
        cross = cross2d(directed_edges[:-1], directed_edges[1:])
        assert cross.shape[0] == points.shape[0]-2
        res = np.zeros(points.shape[0], dtype=bool)
        res[1:-1] = cross > 0
        return res 


