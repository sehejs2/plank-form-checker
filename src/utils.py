"""Shared geometry helpers for exercise analysis."""

import numpy as np


def calculate_angle(point_a, point_b, point_c):
    """Return the interior angle (in degrees, 0-180) at point_b formed by
    the segments point_a-point_b and point_c-point_b.

    Each point is an (x, y) pair (pixel or normalized coordinates - the
    angle is scale-invariant either way).
    """
    a = np.array(point_a, dtype=float)
    b = np.array(point_b, dtype=float)
    c = np.array(point_c, dtype=float)

    vector_ba = a - b
    vector_bc = c - b

    norm_ba = np.linalg.norm(vector_ba)
    norm_bc = np.linalg.norm(vector_bc)
    if norm_ba == 0 or norm_bc == 0:
        return None

    cosine_angle = np.dot(vector_ba, vector_bc) / (norm_ba * norm_bc)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)  # guard against float rounding past +-1
    return float(np.degrees(np.arccos(cosine_angle)))


def vertical_offset(point, line_start, line_end):
    """Return how far point's y-coordinate is below (+) or above (-) the
    straight line between line_start and line_end's y-coordinates.

    Used to tell whether a joint (e.g. the hip) has dropped below or
    risen above the body line, since calculate_angle alone can't
    distinguish direction (it always returns an unsigned 0-180 value).
    """
    line_y = (line_start[1] + line_end[1]) / 2.0
    return point[1] - line_y
