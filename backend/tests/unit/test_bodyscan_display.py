import numpy as np

from digitaltrack.bodyscan.display import GREY, transfer_colours


def _plane(n=10, z=0.0):
    xs, ys = np.meshgrid(np.linspace(0, 0.1, n), np.linspace(0, 0.1, n))
    v = np.c_[xs.ravel(), ys.ravel(), np.full(n * n, z)]
    f = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            f += [(a, a + 1, a + n), (a + 1, a + n + 1, a + n)]
    return v, np.array(f)


def test_colours_come_from_nearby_points_and_holes_are_filled():
    v, f = _plane()
    pts = v[v[:, 0] < 0.05] + [0, 0, 0.002]  # cloud covers the left half only, 2 mm off the surface
    cols = np.tile([1.0, 0.0, 0.0], (len(pts), 1))
    out, cov = transfer_colours(v, f, pts, cols, np.tile([0, 0, 1.0], (len(pts), 1)))
    assert np.allclose(out[v[:, 0] < 0.05], [1, 0, 0])
    assert cov["from_scan"] < 1.0 and cov["uncoloured"] == 0.0  # right half filled from neighbours
    assert np.allclose(out, [1, 0, 0])


def test_points_with_crossing_normals_are_ignored():
    v, f = _plane()
    pts = v + [0, 0, 0.002]
    out, cov = transfer_colours(v, f, pts, np.tile([0, 1.0, 0], (len(pts), 1)), np.tile([1.0, 0, 0], (len(pts), 1)))
    assert cov["from_scan"] == 0.0
    assert np.allclose(out, GREY)
