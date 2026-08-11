from dataclasses import dataclass

import numpy as np


@dataclass
class OffsetResult:
    points: np.ndarray
    segments: np.ndarray
    offset_segments: np.ndarray
    intersection_points: np.ndarray
    intersection_pairs: np.ndarray
    intersection_curve_coordinates: np.ndarray
    arc_centers: np.ndarray
    arc_start_directions: np.ndarray
    arc_end_directions: np.ndarray
    arc_vertex_indices: np.ndarray
    arc_line_intersection_points: np.ndarray
    arc_line_intersection_pairs: np.ndarray
    arc_line_intersection_curve_coordinates: np.ndarray
    arc_arc_intersection_points: np.ndarray
    arc_arc_intersection_pairs: np.ndarray
    arc_arc_intersection_curve_coordinates: np.ndarray
    arc_segments: np.ndarray
    non_arc_segments: np.ndarray
    offset: float


def cross2d(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def rotate90(vectors):
    return np.stack((-vectors[..., 1], vectors[..., 0]), axis=-1)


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
    """Return intersections, segment indices, and local segment parameters."""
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
    parameters = np.column_stack((t[intersects], u[intersects]))
    return points, pairs, parameters


def extract_arcs(points, closed):
    """Return right-offset radial bounds for all convex polyline corners."""
    directed_edges = np.roll(points, -1, axis=0) - points if closed else points[1:] - points[:-1]
    if closed:
        previous_edges = np.roll(directed_edges, 1, axis=0)
        next_edges = directed_edges
        centers = points
        vertex_indices = np.arange(len(points))
    else:
        previous_edges = directed_edges[:-1]
        next_edges = directed_edges[1:]
        centers = points[1:-1]
        vertex_indices = np.arange(1, len(points) - 1)

    valid = cross2d(previous_edges, next_edges) > 0
    return (
        centers[valid],
        -rotate90(previous_edges[valid]),
        -rotate90(next_edges[valid]),
        vertex_indices[valid],
    )


def point_direction_on_ccw_arc(vectors, start_directions, end_directions):
    """Test whether vectors fall in a convex corner's minor CCW sweep."""
    angle_eps = 64 * np.finfo(float).eps
    start_cross = cross2d(start_directions, vectors)
    end_cross = cross2d(vectors, end_directions)
    start_tolerance = angle_eps * np.linalg.norm(start_directions, axis=-1) * np.linalg.norm(vectors, axis=-1)
    end_tolerance = angle_eps * np.linalg.norm(end_directions, axis=-1) * np.linalg.norm(vectors, axis=-1)
    return (start_cross >= -start_tolerance) & (end_cross >= -end_tolerance)


def arc_segment_intersections(segments, centers, start_directions, end_directions, radius):
    """Intersect every segment with every circular arc using broadcasting."""
    starts = segments[:, 0]
    directions = segments[:, 1] - starts
    length_squared = np.sum(directions * directions, axis=1)
    center_delta = centers[None, :] - starts[:, None]
    closest_parameters = np.sum(center_delta * directions[:, None], axis=-1) / length_squared[:, None]
    closest_points = starts[:, None] + closest_parameters[..., None] * directions[:, None]
    perpendicular_squared = np.sum((closest_points - centers[None, :]) ** 2, axis=-1)
    height_squared = radius**2 - perpendicular_squared
    distance_eps = 64 * np.finfo(float).eps * np.maximum(radius**2, length_squared[:, None])

    parameter_offsets = np.sqrt(np.maximum(height_squared, 0) / length_squared[:, None])
    parameters = np.stack(
        (closest_parameters - parameter_offsets, closest_parameters + parameter_offsets),
        axis=-1,
    )
    candidates = starts[:, None, None] + parameters[..., None] * directions[:, None, None]
    candidate_vectors = candidates - centers[None, :, None]
    on_arc = point_direction_on_ccw_arc(
        candidate_vectors,
        start_directions[None, :, None],
        end_directions[None, :, None],
    )
    valid = (
        (length_squared[:, None, None] > 0)
        & (height_squared[..., None] >= -distance_eps[..., None])
        & (parameters >= -64 * np.finfo(float).eps)
        & (parameters <= 1 + 64 * np.finfo(float).eps)
        & on_arc
    )
    # A tangent has identical minus/plus candidates, so retain only the first.
    valid[..., 1] &= height_squared > distance_eps
    indices = np.argwhere(valid)
    return candidates[valid], indices, parameters[valid]


def arc_arc_intersections(centers, start_directions, end_directions, radius):
    """Intersect every unique pair of equal-radius circular arcs."""
    center_delta = centers[None, :] - centers[:, None]
    distance_squared = np.sum(center_delta * center_delta, axis=-1)
    distance_eps = 64 * np.finfo(float).eps * np.maximum(radius**2, distance_squared)
    carrier_intersects = (
        (distance_squared > distance_eps)
        & (distance_squared <= (2 * radius) ** 2 + distance_eps)
        & np.triu(np.ones_like(distance_squared, dtype=bool), k=1)
    )

    distance = np.sqrt(distance_squared, where=carrier_intersects, out=np.ones_like(distance_squared))
    direction = np.divide(
        center_delta,
        distance[..., None],
        where=carrier_intersects[..., None],
        out=np.zeros_like(center_delta),
    )
    midpoint = (centers[:, None] + centers[None, :]) / 2
    half_chord_squared = radius**2 - distance_squared / 4
    half_chord = np.sqrt(np.maximum(half_chord_squared, 0))
    perpendicular = rotate90(direction)
    candidates = np.stack(
        (midpoint - half_chord[..., None] * perpendicular,
         midpoint + half_chord[..., None] * perpendicular),
        axis=2,
    )

    first_vectors = candidates - centers[:, None, None]
    second_vectors = candidates - centers[None, :, None]
    on_first = point_direction_on_ccw_arc(
        first_vectors,
        start_directions[:, None, None],
        end_directions[:, None, None],
    )
    on_second = point_direction_on_ccw_arc(
        second_vectors,
        start_directions[None, :, None],
        end_directions[None, :, None],
    )
    valid = carrier_intersects[..., None] & on_first & on_second
    # A tangent has a zero-length chord and identical candidates; keep one copy.
    valid[..., 1] &= half_chord_squared > distance_eps
    indices = np.argwhere(valid)
    return candidates[valid], indices


def evaluate_polyline(points, closed, offset):
    """Run the offset pipeline and return its inputs and intermediate results."""
    segments = extract_segments(points, closed)
    shifted_segments = offset_segments(segments, offset)
    intersections, pairs, local_parameters = segment_intersections(shifted_segments)
    intersection_curve_coordinates = pairs + local_parameters
    if closed:
        intersection_curve_coordinates %= len(points)
        intersection_curve_coordinates = orient_closed_seam_pairs(
            intersection_curve_coordinates, pairs, len(points)
        )
    arc_centers, arc_starts, arc_ends, arc_vertex_indices = extract_arcs(points, closed)
    radius = abs(offset)
    arc_line_points, arc_line_pairs, arc_line_parameters = arc_segment_intersections(
        shifted_segments, arc_centers, arc_starts, arc_ends, radius
    )
    segment_indices = arc_line_pairs[:, 0]
    arc_indices = arc_line_pairs[:, 1]
    arc_vertices = arc_vertex_indices[arc_indices]
    segment_end_vertices = segment_indices + 1
    if closed:
        segment_end_vertices = np.where(segment_end_vertices == len(points), 0, segment_end_vertices)
    incident = (
        (arc_vertices == segment_indices)
        | (arc_vertices == segment_end_vertices)
    )
    arc_line_points = arc_line_points[~incident]
    arc_line_pairs = arc_line_pairs[~incident]
    arc_line_parameters = arc_line_parameters[~incident]
    arc_line_curve_coordinates = np.column_stack((
        arc_line_pairs[:, 0] + arc_line_parameters,
        arc_vertex_indices[arc_line_pairs[:, 1]],
    ))
    if closed:
        arc_line_curve_coordinates[:, 0] %= len(points)
        arc_line_vertex_pairs = np.column_stack((
            arc_line_pairs[:, 0],
            arc_vertex_indices[arc_line_pairs[:, 1]],
        ))
        arc_line_curve_coordinates = orient_closed_seam_pairs(
            arc_line_curve_coordinates, arc_line_vertex_pairs, len(points)
        )
    arc_arc_points, arc_arc_pairs = arc_arc_intersections(
        arc_centers, arc_starts, arc_ends, radius
    )
    arc_arc_curve_coordinates = np.column_stack((
        arc_vertex_indices[arc_arc_pairs[:, 0]],
        arc_vertex_indices[arc_arc_pairs[:, 1]],
    ))
    if closed:
        arc_arc_vertex_pairs = arc_vertex_indices[arc_arc_pairs[:, :2]]
        arc_arc_curve_coordinates = orient_closed_seam_pairs(
            arc_arc_curve_coordinates, arc_arc_vertex_pairs, len(points)
        )
    # TODO: Arc identification is incomplete; it must also handle the bridging and island cases.
    curve_coordinate_segments = np.concatenate((
        intersection_curve_coordinates,
        arc_line_curve_coordinates,
        arc_arc_curve_coordinates,
    ))
    domain_size = len(points) if closed else len(points) - 1
    arc_segments = find_arc_segments(curve_coordinate_segments, domain_size, closed)
    non_arc_segments = complement_curve_segments(arc_segments, domain_size, closed)
    return OffsetResult(
        points=points,
        segments=segments,
        offset_segments=shifted_segments,
        intersection_points=intersections,
        intersection_pairs=pairs,
        intersection_curve_coordinates=intersection_curve_coordinates,
        arc_centers=arc_centers,
        arc_start_directions=arc_starts,
        arc_end_directions=arc_ends,
        arc_vertex_indices=arc_vertex_indices,
        arc_line_intersection_points=arc_line_points,
        arc_line_intersection_pairs=arc_line_pairs,
        arc_line_intersection_curve_coordinates=arc_line_curve_coordinates,
        arc_arc_intersection_points=arc_arc_points,
        arc_arc_intersection_pairs=arc_arc_pairs,
        arc_arc_intersection_curve_coordinates=arc_arc_curve_coordinates,
        arc_segments=arc_segments,
        non_arc_segments=non_arc_segments,
        offset=offset,
    )


def curve_coordinates_to_points(points, closed, coordinates):
    """Evaluate floating-point polyline coordinates on the original curve."""
    coordinates = np.asarray(coordinates)
    if closed:
        coordinates = coordinates % len(points)
    segment_indices = np.floor(coordinates).astype(int)
    if not closed:
        segment_indices = np.minimum(segment_indices, len(points) - 2)
    local_coordinates = coordinates - segment_indices
    end_indices = segment_indices + 1
    if closed:
        end_indices %= len(points)
    return (
        (1 - local_coordinates[..., None]) * points[segment_indices]
        + local_coordinates[..., None] * points[end_indices]
    )


def orient_closed_seam_pairs(coordinate_pairs, vertex_pairs, point_count):
    """Order a pair across the closing seam from the last edge to the first."""
    coordinate_pairs = coordinate_pairs.copy()
    crosses_seam = (
        (vertex_pairs[:, 0] == 0) & (vertex_pairs[:, 1] == point_count - 1)
    )
    coordinate_pairs[crosses_seam] = coordinate_pairs[crosses_seam, ::-1]
    return coordinate_pairs


def find_arc_segments(curve_coordinate_segments, domain_size, closed):
    """Remove curve-coordinate intervals fully contained in another interval."""
    segments = np.asarray(curve_coordinate_segments, dtype=float).reshape(-1, 2).copy()
    if closed:
        segments %= domain_size
        lifted_ends = segments[:, 1] + (segments[:, 1] < segments[:, 0]) * domain_size
    else:
        segments.sort(axis=1)
        lifted_ends = segments[:, 1]

    lifted = np.column_stack((segments[:, 0], lifted_ends))
    keep = np.ones(len(segments), dtype=bool)
    eps = 64 * np.finfo(float).eps * domain_size
    for i, (start, end) in enumerate(lifted):
        for j, (other_start, other_end) in enumerate(lifted):
            if i == j:
                continue
            shifts = (-domain_size, 0, domain_size) if closed else (0,)
            contained = any(
                other_start + shift <= start + eps
                and end <= other_end + shift + eps
                for shift in shifts
            )
            same = abs(start - other_start) <= eps and abs(end - other_end) <= eps
            if contained and (not same or j < i):
                keep[i] = False
                break
    segments = segments[keep]
    lifted = lifted[keep]
    for i, (start, end) in enumerate(lifted):
        for other_start, other_end in lifted[i + 1:]:
            shifts = (-domain_size, 0, domain_size) if closed else (0,)
            overlaps = any(
                max(start, other_start + shift) < min(end, other_end + shift) - eps
                for shift in shifts
            )
            if overlaps:
                print("Warning: overlapping arc segments remain after containment filtering.")
                return segments
    return segments


def complement_curve_segments(arc_segments, domain_size, closed):
    """Return the portions of the curve domain outside all arc segments."""
    if closed:
        linear_segments = []
        for start, end in arc_segments:
            if end < start:
                linear_segments.extend(((start, domain_size), (0, end)))
            elif end > start:
                linear_segments.append((start, end))
    else:
        linear_segments = [tuple(segment) for segment in arc_segments]

    linear_segments.sort()
    if not linear_segments:
        return np.array([[0.0, domain_size]])

    gaps = []
    cursor = 0.0
    for start, end in linear_segments:
        if cursor < start:
            gaps.append([cursor, start])
        cursor = max(cursor, end)
    if cursor < domain_size:
        gaps.append([cursor, domain_size])

    if closed and len(gaps) >= 2 and gaps[0][0] == 0 and gaps[-1][1] == domain_size:
        wrapping_gap = [gaps[-1][0], gaps[0][1]]
        gaps = gaps[1:-1] + [wrapping_gap]
    return np.asarray(gaps, dtype=float).reshape(-1, 2)


def curve_segments_to_polylines(points, closed, curve_segments):
    """Expand curve-coordinate intervals into paths through polyline vertices."""
    domain_size = len(points) if closed else len(points) - 1
    polylines = []
    for start, end in curve_segments:
        lifted_end = end + domain_size if closed and end <= start else end
        interior_vertices = np.arange(np.floor(start) + 1, np.ceil(lifted_end))
        coordinates = np.concatenate(([start], interior_vertices, [lifted_end]))
        polylines.append(curve_coordinates_to_points(points, closed, coordinates))
    return polylines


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
