from dataclasses import dataclass

import bezier
import numpy as np
from scipy.interpolate import BPoly

from .vector import cross2d


@dataclass
class CubicBezierAnalysis:
    extrema: np.ndarray
    inflections: np.ndarray
    pieces: list[bezier.Curve]
    bounding_box: np.ndarray


def sample_cubic_bezier(control_points, sample_count=201):
    """Sample one cubic Bézier segment represented by four control points."""
    curve = BPoly(control_points[:, None, :], [0.0, 1.0])
    parameters = np.linspace(0.0, 1.0, sample_count)
    return curve(parameters)


def coordinate_extrema(control_points):
    """Return the parameters of all interior x and y extrema."""
    cubic = (
        -control_points[0]
        + 3 * control_points[1]
        - 3 * control_points[2]
        + control_points[3]
    )
    quadratic = (
        3 * control_points[0]
        - 6 * control_points[1]
        + 3 * control_points[2]
    )
    linear = -3 * control_points[0] + 3 * control_points[1]

    roots = []
    for dimension in range(2):
        a = 3 * cubic[dimension]
        b = 2 * quadratic[dimension]
        c = linear[dimension]
        if np.isclose(a, 0.0):
            if not np.isclose(b, 0.0):
                root = -c / b
                if 0.0 < root < 1.0:
                    roots.append(root)
            continue

        discriminant = b * b - 4 * a * c
        if discriminant >= 0.0:
            sqrt_discriminant = np.sqrt(discriminant)
            for root in (
                (-b - sqrt_discriminant) / (2 * a),
                (-b + sqrt_discriminant) / (2 * a),
            ):
                if 0.0 < root < 1.0:
                    roots.append(root)

    return np.unique(np.round(roots, decimals=14))


def inflection_parameters(control_points):
    """Return interior parameters where the cubic's signed curvature is zero."""
    cubic = (
        -control_points[0]
        + 3 * control_points[1]
        - 3 * control_points[2]
        + control_points[3]
    )
    quadratic = (
        3 * control_points[0]
        - 6 * control_points[1]
        + 3 * control_points[2]
    )
    linear = -3 * control_points[0] + 3 * control_points[1]

    a = -6 * cross2d(cubic, quadratic)
    b = 6 * cross2d(linear, cubic)
    c = 2 * cross2d(linear, quadratic)
    if np.isclose(a, 0.0):
        if np.isclose(b, 0.0):
            return np.empty(0)
        roots = np.array([-c / b])
    else:
        discriminant = b * b - 4 * a * c
        if discriminant < 0.0:
            return np.empty(0)
        sqrt_discriminant = np.sqrt(discriminant)
        roots = np.array([
            (-b - sqrt_discriminant) / (2 * a),
            (-b + sqrt_discriminant) / (2 * a),
        ])
    return np.unique(np.round(roots[(roots > 0.0) & (roots < 1.0)], decimals=14))


def analyze_cubic_bezier(control_points):
    """Split at coordinate extrema and inflections and compute the exact box."""
    curve = bezier.Curve(np.asfortranarray(control_points.T), degree=3)
    extrema = coordinate_extrema(control_points)
    inflections = inflection_parameters(control_points)
    split_parameters = np.unique(
        np.concatenate(([0.0], extrema, inflections, [1.0]))
    )
    pieces = [
        curve.specialize(start, end)
        for start, end in zip(split_parameters[:-1], split_parameters[1:])
    ]
    extrema_points = curve.evaluate_multi(split_parameters).T
    bounding_box = np.stack((
        extrema_points.min(axis=0),
        extrema_points.max(axis=0),
    ))
    return CubicBezierAnalysis(extrema, inflections, pieces, bounding_box)


def subdivide_cubic_beziers(cubic_segments):
    """Split every cubic Bézier into its left and right halves."""
    subdivided = []
    for control_points in cubic_segments:
        curve = bezier.Curve(np.asfortranarray(control_points.T), degree=3)
        left, right = curve.subdivide()
        subdivided.extend((left.nodes.T, right.nodes.T))
    return np.array(subdivided)


def curvature_comb(control_points, sample_count=10):
    curve = BPoly(control_points[:, None, :], [0.0, 1.0])
    curve_p = curve.derivative()
    curve_pp = curve_p.derivative()
    parameters = np.linspace(0.0, 1.0, sample_count)

    points = curve(parameters)
    velocity = curve_p(parameters)
    acceleration = curve_pp(parameters)
    speed_squared = (velocity * velocity).sum(axis=-1, keepdims=True)
    normal_acceleration = acceleration - (
        (velocity * acceleration).sum(axis=-1, keepdims=True)
        * velocity
        / speed_squared
    )
    curvature_vectors = normal_acceleration / speed_squared
    return points, points + curvature_vectors
