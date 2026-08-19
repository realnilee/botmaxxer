import numpy as np
import pytest

from cv_pipeline.geometry import (
    angle_at_vertex,
    angle_to_horizontal,
    distance,
    midpoint,
    mirror_x,
    ratio,
)


def test_distance_simple():
    assert distance((0, 0), (3, 4)) == pytest.approx(5.0)


def test_midpoint():
    assert list(midpoint((0, 0), (2, 4))) == [1.0, 2.0]


def test_angle_at_vertex_right_angle():
    # vertex at origin, a to the right, b straight up -> 90 degrees
    assert angle_at_vertex((1, 0), (0, 0), (0, 1)) == pytest.approx(90.0)


def test_angle_at_vertex_straight_line():
    assert angle_at_vertex((-1, 0), (0, 0), (1, 0)) == pytest.approx(180.0)


def test_angle_at_vertex_same_direction():
    assert angle_at_vertex((1, 0), (0, 0), (2, 0)) == pytest.approx(0.0)


def test_angle_at_vertex_zero_length_raises():
    with pytest.raises(ValueError):
        angle_at_vertex((0, 0), (0, 0), (1, 0))


def test_angle_to_horizontal_flat_line():
    assert angle_to_horizontal((0, 0), (1, 0)) == pytest.approx(0.0)


def test_angle_to_horizontal_straight_down():
    assert angle_to_horizontal((0, 0), (0, 1)) == pytest.approx(90.0)


def test_ratio_division_by_zero():
    with pytest.raises(ValueError):
        ratio(1.0, 0.0)


def test_mirror_x():
    mirrored = mirror_x((3, 5), axis_x=0)
    assert mirrored[0] == pytest.approx(-3)
    assert mirrored[1] == pytest.approx(5)
