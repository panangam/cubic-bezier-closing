import numpy as np

from core import (
    evaluate_polyline,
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
