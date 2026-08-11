import numpy as np

from core import (
    arc_arc_intersections,
    arc_segment_intersections,
    evaluate_polyline,
    extract_arcs,
    extract_segments,
    find_valid_arcs,
    segment_intersections,
)


def test_extract_segments_open_and_closed():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])

    assert len(extract_segments(points, closed=False)) == 2
    closed = extract_segments(points, closed=True)
    assert len(closed) == 3
    np.testing.assert_array_equal(closed[-1], [[1.0, 1.0], [0.0, 0.0]])


def test_offset_is_to_right_of_segment():
    result = evaluate_polyline(
        np.array([[0.0, 0.0], [2.0, 0.0]]), closed=False, offset=0.5
    )

    np.testing.assert_allclose(result.offset_segments[0], [[0.0, -0.5], [2.0, -0.5]])


def test_intersections_uses_each_pair_once_and_ignores_parallel_segments():
    segments = np.array([
        [[-1.0, 0.0], [1.0, 0.0]],
        [[0.0, -1.0], [0.0, 1.0]],
        [[-1.0, 2.0], [1.0, 2.0]],
    ])

    points, pairs = segment_intersections(segments)

    np.testing.assert_allclose(points, [[0.0, 0.0]])
    np.testing.assert_array_equal(pairs, [[0, 1]])


def test_find_valid_arcs_marks_left_turns_and_excludes_open_endpoints():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])

    np.testing.assert_array_equal(find_valid_arcs(points, closed=False), [False, True, False])


def test_extract_arcs_uses_right_side_normals_at_convex_corners():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])

    centers, starts, ends, indices = extract_arcs(points, closed=False)

    np.testing.assert_array_equal(centers, [[1.0, 0.0]])
    np.testing.assert_array_equal(starts, [[0.0, -1.0]])
    np.testing.assert_array_equal(ends, [[1.0, 0.0]])
    np.testing.assert_array_equal(indices, [1])


def test_arc_segment_intersection_filters_candidates_to_arc_sweep():
    segments = np.array([[[0.6, -1.0], [0.6, 1.0]]])

    points, indices = arc_segment_intersections(
        segments,
        centers=np.array([[0.0, 0.0]]),
        start_directions=np.array([[1.0, 0.0]]),
        end_directions=np.array([[0.0, 1.0]]),
        radius=1.0,
    )

    np.testing.assert_allclose(points, [[0.6, 0.8]])
    np.testing.assert_array_equal(indices[:, :2], [[0, 0]])


def test_arc_segment_tangency_is_returned_once():
    points, _ = arc_segment_intersections(
        np.array([[[1.0, -1.0], [1.0, 1.0]]]),
        centers=np.array([[0.0, 0.0]]),
        start_directions=np.array([[1.0, 0.0]]),
        end_directions=np.array([[0.0, 1.0]]),
        radius=1.0,
    )

    np.testing.assert_allclose(points, [[1.0, 0.0]])


def test_arc_arc_intersection_filters_candidates_to_both_arc_sweeps():
    points, indices = arc_arc_intersections(
        centers=np.array([[0.0, 0.0], [1.0, 0.0]]),
        start_directions=np.array([[1.0, 0.0], [0.0, 1.0]]),
        end_directions=np.array([[0.0, 1.0], [-1.0, 0.0]]),
        radius=1.0,
    )

    np.testing.assert_allclose(points, [[0.5, np.sqrt(3) / 2]])
    np.testing.assert_array_equal(indices[:, :2], [[0, 1]])


def test_evaluation_excludes_arc_intersections_with_incident_edges():
    result = evaluate_polyline(
        np.array([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]),
        closed=False,
        offset=0.25,
    )

    assert len(result.arc_centers) == 1
    assert len(result.arc_line_intersection_points) == 0
