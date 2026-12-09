import numpy as np

from digitaltrack.bodyscan.texture import _sample, rasterise_atlas


def test_atlas_texels_map_back_to_their_uv_position():
    uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]])
    fuv = np.array([[0, 1, 2], [1, 3, 2]])
    size = 64
    rows, cols, tri, bary = rasterise_atlas(uv, fuv, size)
    assert set(tri.tolist()) == {0, 1}
    assert np.allclose(bary.sum(1), 1)
    # barycentric UV of each texel = the texel centre
    got = np.einsum("nk,nkd->nd", bary, uv[fuv[tri]])
    want = np.stack([(cols + 0.5) / size, 1 - (rows + 0.5) / size], 1)
    assert np.abs(got - want).max() < 1.5 / size
    # the square covers ~0.8^2 of the atlas
    assert abs(len(rows) / size**2 - 0.64) < 0.08


def test_sample_handles_more_points_than_one_remap_row():
    img = np.zeros((10, 10, 3), np.uint8)
    img[:, 5:] = 200
    n = 40000  # > 32767: needs the 2D layout
    x = np.where(np.arange(n) % 2 == 0, 2.0, 7.0)
    col = _sample(img, x, np.full(n, 4.0))
    assert col.shape == (n, 3)
    assert np.all(col[::2] == 0) and np.all(col[1::2] == 200)
