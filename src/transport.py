"""Interpolate corresponding edges across adjacent slices with symmetric 2-D flow."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom


def flow(source, target):
    """Estimate a target-to-source displacement in in-plane pixel units."""
    # Coarse-to-fine Lucas-Kanade follows edges over several pixels before
    # estimating the smaller adjustments at native resolution.
    disp = None
    for factor in (0.25, 0.5, 1.0):
        if factor < 1:
            s, t = [
                zoom(gaussian_filter(im, 0.5 / factor), factor, order=1)
                for im in (source, target)
            ]
        else:
            s, t = source, target
        if disp is None:
            disp = np.zeros((2, *s.shape), np.float32)
        else:
            ratio = np.array(s.shape) / np.array(disp.shape[1:])
            disp = zoom(disp, (1, *ratio), order=1) * ratio.astype("f")[:, None, None]
        coords = np.indices(s.shape, dtype=np.float32)
        gradients = np.gradient(gaussian_filter(s, 0.8))
        for _ in range(4):
            pts = coords + disp
            gx, gy = [
                map_coordinates(g, pts, order=1, mode="nearest") for g in gradients
            ]
            err = (t - map_coordinates(s, pts, order=1, mode="nearest")).clip(
                -0.15, 0.15
            )
            a, b, c, u, v = [
                gaussian_filter(im, 2.0)
                for im in (gx * gx, gx * gy, gy * gy, gx * err, gy * err)
            ]
            a += 0.0002
            c += 0.0002
            det = a * c - b * b
            delta = np.stack([(c * u - b * v) / det, (a * v - b * u) / det])
            disp = gaussian_filter(
                (disp + delta.clip(-1.0, 1.0)).clip(-8 * factor, 8 * factor),
                (0, 0.9, 0.9),
            )
    return disp


def interpolate(data, axis, subdivision):
    """Insert flow-interpolated planes while preserving the acquired planes."""
    planes = np.moveaxis(data, axis, 0)
    result = np.empty(
        ((len(planes) - 1) * subdivision + 1, *planes.shape[1:]), np.float32
    )
    result[::subdivision] = planes
    scale = max(np.percentile(planes[planes > 0], 98), 1e-6)
    xy = np.indices(planes.shape[1:], dtype="f")
    for i, (a, b) in enumerate(zip(planes[:-1], planes[1:])):
        f = flow(a / scale, b / scale)
        g = flow(b / scale, a / scale)
        # Warp both endpoints toward each intermediate plane before blending.
        for j in range(1, subdivision):
            t = j / subdivision
            pa = map_coordinates(a, xy + t * f, order=1, mode="nearest")
            pb = map_coordinates(b, xy + (1 - t) * g, order=1, mode="nearest")
            result[i * subdivision + j] = (1 - t) * pa + t * pb
    return np.moveaxis(result, 0, axis)
