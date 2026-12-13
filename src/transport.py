"""Interpolate corresponding edges across adjacent slices with symmetric 2-D flow."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom


def flow(source, target, device="cpu"):
    """Estimate a target-to-source displacement in in-plane pixel units."""
    # Coarse-to-fine Lucas-Kanade follows edges over several pixels before
    # estimating the smaller adjustments at native resolution.
    if device == "cpu":
        blur = gaussian_filter
        gradient = np.gradient
        stack = np.stack
        def resize(image, shape):
            factors = [n / previous for n, previous in zip(shape, image.shape[-2:])]
            return zoom(image, (1,) * (image.ndim - 2) + tuple(factors), order=1)
        def coordinates(shape):
            return np.indices(shape, dtype=np.float32)
        def sample(image, points):
            return map_coordinates(image, points, order=1, mode="nearest")
        def zeros(shape):
            return np.zeros(shape, dtype=np.float32)
    else:
        import torch
        from .cuda_ops import gaussian_filter as blur, linear_samples as sample, resize_linear as resize
        gradient = torch.gradient
        stack = torch.stack
        def coordinates(shape):
            axes = [torch.arange(n, device=device, dtype=torch.float32) for n in shape]
            return torch.stack(torch.meshgrid(*axes, indexing="ij"))
        def zeros(shape):
            return torch.zeros(shape, device=device, dtype=torch.float32)
    disp = None
    for factor in (0.25, 0.5, 1.0):
        if factor < 1:
            s, t = [
                resize(blur(im, 0.5 / factor), tuple(round(n * factor) for n in im.shape))
                for im in (source, target)
            ]
        else:
            s, t = source, target
        if disp is None:
            disp = zeros((2, *s.shape))
        else:
            ratio = np.array(s.shape) / np.array(disp.shape[1:])
            ratio = ratio.astype("f") if device == "cpu" else torch.as_tensor(ratio, device=device, dtype=torch.float32)
            disp = resize(disp, s.shape) * ratio[:, None, None]
        coords = coordinates(s.shape)
        gradients = gradient(blur(s, 0.8))
        for _ in range(4):
            pts = coords + disp
            gx, gy = [
                sample(g, pts) for g in gradients
            ]
            err = (t - sample(s, pts)).clip(
                -0.15, 0.15
            )
            a, b, c, u, v = [
                blur(im, 2.0)
                for im in (gx * gx, gx * gy, gy * gy, gx * err, gy * err)
            ]
            a += 0.0002
            c += 0.0002
            det = a * c - b * b
            delta = stack([(c * u - b * v) / det, (a * v - b * u) / det])
            disp = blur(
                (disp + delta.clip(-1.0, 1.0)).clip(-8 * factor, 8 * factor),
                (0, 0.9, 0.9),
            )
    return disp


def interpolate(data, axis, subdivision, valid=None, device="cpu"):
    """Insert flow-interpolated planes while preserving the acquired planes."""
    if device == "cpu":
        planes = np.moveaxis(data, axis, 0)
        def empty(shape):
            return np.empty(shape, dtype=np.float32)
        def scale_for(values):
            return max(np.percentile(values, 98), 1e-6) if values.size else 1.0
        def normalized(plane, scale):
            return plane / scale
        def warp(image, xy):
            return map_coordinates(image, xy, order=1, mode="nearest")
        xy = np.indices(planes.shape[1:], dtype="f")
    else:
        import torch
        from .cuda_ops import linear_samples as warp, percentile
        planes = data.movedim(axis, 0)
        def empty(shape):
            return torch.empty(shape, device=device, dtype=torch.float32)
        def scale_for(values):
            return percentile(values, 98).clamp_min(1e-6) if values.numel() else 1.0
        def normalized(plane, scale):
            return plane / scale
        axes = [torch.arange(n, device=device, dtype=torch.float32) for n in planes.shape[1:]]
        xy = torch.stack(torch.meshgrid(*axes, indexing="ij"))
    if valid is None:
        valid = np.arange(len(planes))
    valid = np.asarray(valid)
    result = empty(((len(planes) - 1) * subdivision + 1, *planes.shape[1:]))
    result[:valid[0] * subdivision] = planes[valid[0]]
    result[valid[-1] * subdivision:] = planes[valid[-1]]
    accepted = planes[valid[0]:valid[-1] + 1] if len(valid) == valid[-1] - valid[0] + 1 else planes[valid]
    result[valid * subdivision] = accepted
    positive = accepted[accepted > 0]
    scale = scale_for(positive)
    for left, right in zip(valid[:-1], valid[1:]):
        a, b = planes[left], planes[right]
        width = (right - left) * subdivision
        if right - left > 1:
            # Use a smooth initializer across a gap. No optical flow is fitted
            # across nonadjacent measurements.
            for j in range(1, width):
                fraction = j / width
                result[left * subdivision + j] = (1 - fraction) * a + fraction * b
            continue
        if subdivision == 1:
            continue
        f = flow(normalized(a, scale), normalized(b, scale), device)
        g = flow(normalized(b, scale), normalized(a, scale), device)
        # Warp both endpoints toward each intermediate plane before blending.
        for j in range(1, subdivision):
            t = j / subdivision
            pa = warp(a, xy + t * f)
            pb = warp(b, xy + (1 - t) * g)
            result[left * subdivision + j] = (1 - t) * pa + t * pb
    return np.moveaxis(result, 0, axis) if device == "cpu" else result.movedim(0, axis)
