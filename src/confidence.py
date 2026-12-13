"""Cross-view validation of transported fine detail, on the active fit device."""

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .fusion import StackProjections, numpy_coordinate_batches, torch_coordinate_batches
from .transport import flow
from utils.acquisition import usable_slices


def candidates(data, axis, valid, subdivision, device):
    """Return two signed detail corrections, two prior weights and edge agreement.

    The ordinary transport blends warped A and B with weights 1-t and t.
    Substituting just A's high band adds t*(HA-HB), and substituting B's
    adds -(1-t)*(HA-HB). The original low band is unchanged in both cases.
    """
    if device == "cpu":
        xp, blur = np, gaussian_filter
        planes = np.moveaxis(data, axis, 0)
        xy = np.indices(planes.shape[1:], dtype="f")
        scale = np.percentile

        def warp(image, points):
            return map_coordinates(image, points, order=1, mode="nearest")

        def zeros(shape):
            return np.zeros(shape, "f")
    else:
        import torch as xp
        from .cuda_ops import gaussian_filter as blur, linear_samples as warp, percentile as scale
        planes = xp.as_tensor(data, device=device).movedim(axis, 0)
        axes = [xp.arange(n, device=device, dtype=xp.float32) for n in planes.shape[1:]]
        xy = xp.stack(xp.meshgrid(*axes, indexing="ij"))

        def zeros(shape):
            return planes.new_zeros(shape)

    kept = planes[valid]
    positive = kept[kept > 0]
    gain = scale(positive, 98).clip(1e-6, None) if len(positive) else 1.
    extent = (len(planes) - 1) * subdivision + 1
    fields = zeros((5, extent, *planes.shape[1:]))
    # A measured slice has unit trust and no correction. Never transport
    # over an excluded plane. Gap interiors have zero trust.
    fields[4, valid * subdivision] = 1

    def consistency(displacement, reverse):
        mapped = xy + displacement
        error = sum((d + warp(r, mapped))**2 for d, r in zip(displacement, reverse))
        return 1 / (1 + error)  # half confidence at a one-pixel return error

    for k, following in zip(valid[:-1], valid[1:]):
        if following != k + 1:
            continue
        a, b = planes[k], planes[following]
        f = flow(a / gain, b / gain, device)
        g = flow(b / gain, a / gain, device)
        # f maps B to A and g maps A to B.
        ca, cb = consistency(g, f), consistency(f, g)
        ha, hb = a - blur(a, 1.2), b - blur(b, 1.2)
        for j in range(1, subdivision):
            t = j / subdivision
            u, v = xy + t * f, xy + (1-t) * g
            diff = warp(ha, u) - warp(hb, v)
            ga = xp.gradient(warp(a / gain, u))
            gb = xp.gradient(warp(b / gain, v))
            # Signed local gradient correlation, regularized in flat patches.
            product = blur(sum(2*x*y for x, y in zip(ga, gb)), 1.)
            power = blur(sum(x*x + y*y for x, y in zip(ga, gb)), 1.)
            agreement = ((product + .02**2) / (power + .02**2)).clip(0, 1)
            row = k * subdivision + j
            fields[0, row] = t * diff
            fields[1, row] = -(1-t) * diff
            fields[2, row] = (1-t) * warp(ca, u)
            fields[3, row] = t * warp(cb, v)
            fields[4, row] = agreement
    return (np.moveaxis(fields, 1, axis+1) if device == "cpu"
            else fields.movedim(1, axis+1))


def project_fields(fields, source, affine, shape, axis, poses, subdivision, device):
    """Use the same posed coordinates for all fields and linear interpolation
    for bounded weights and corrections. Zero-weight gaps cannot create detail.
    """
    base = np.linalg.solve(source.affine, affine)
    extent = source.shape[axis]
    if poses is None:
        poses = np.broadcast_to(np.eye(4), (extent, 4, 4))
    maps = (np.linalg.inv(source.affine) @ np.linalg.inv(poses) @ affine).astype("f")
    if device == "cpu":
        out = np.empty((len(fields), *shape), "f")
        for sl, xyz in numpy_coordinate_batches(maps, base, shape, axis, extent):
            xyz[axis] *= subdivision
            for volume, field in zip(out, fields):
                volume[sl] = map_coordinates(field, xyz, order=1, mode="nearest")
    else:
        import torch
        from torch.nn.functional import grid_sample

        out = fields.new_empty((len(fields), *shape))
        values = fields.double()[None]
        for sl, xyz in torch_coordinate_batches(maps, base, shape, axis, extent, device):
            xyz[axis] *= subdivision
            grid = [p.double() * (2 / (n-1)) - 1 if n > 1 else p.double()*0
                    for p, n in zip(xyz, fields.shape[1:])]
            grid = torch.stack(grid[::-1], dim=-1)
            out[:, sl] = grid_sample(values, grid[None], mode="bilinear",
                                     padding_mode="border", align_corners=True)[0]
    return out


def crossing_score(delta, region, residual, forward, adjoint, blur):
    """Compare the pilot and candidate by their errors on *other* acquired slabs.

    Compute a signed normalized reduction in squared residual at each measured
    pixel. Backproject to attribute the change to its local slab footprint.
    """
    proposed = residual - forward(delta.ravel())
    change = (residual**2 - proposed**2) / (residual**2 + proposed**2 + .02**2)
    change[region] = 0
    return blur(adjoint(change).reshape(delta.shape), .8)


def choose_detail(fields, cover, gain, region, residual, forward, adjoint, blur):
    """Use crossing evidence to arbitrate opposing high-band predictions."""
    if isinstance(fields, np.ndarray):
        xp = np
    else:
        import torch as xp
    a, b, left, right, agreement = fields
    rows = xp.ones_like(residual)
    rows[region] = 0
    support = blur(adjoint(rows).reshape(a.shape), .8).clip(.08, None)
    sa = (crossing_score(a * cover * gain, region, residual, forward, adjoint, blur)
          / support).clip(-1, 1)
    sb = (crossing_score(b * cover * gain, region, residual, forward, adjoint, blur)
          / support).clip(-1, 1)
    del support
    evidence = xp.maximum(sa, sb).clip(0, 1)
    reliability = (left + right).clip(0, 1)
    # When the endpoints disagree, require independent support. A zero
    # denominator keeps the conservative pilot and omits the fine target.
    trust = agreement + (1 - agreement) * evidence
    wa = left * xp.exp(3 * sa)
    wb = right * xp.exp(3 * sb)
    update = (wa*a + wb*b) / (wa + wb).clip(1e-7, None)
    # At acquired planes both proposal weights are zero and trust is one.
    return update * trust * reliability * cover, trust


def update_transport(settings, manifest, poses, projections, init, affine,
                     regions, residual, forward, adjoint, blur, median):
    """Correct the transported observations once, keeping all pilot scores fixed."""
    from .fusion import project_stack

    device = settings.device
    corrected = StackProjections(affine, init.shape, True, {})
    confidence = {}
    for stack in manifest["stacks"]:
        name = stack["path"]
        image = nib.load(settings.case / name)
        if projections is None:
            obs, cover = project_stack(image, init.shape, affine, True, poses.get(name),
                                       device=device, accepted_slices=stack.get("usable_slices"),
                                       keep_device=True)
        else:
            obs, cover = projections.stacks[name]
            if device != "cpu" and isinstance(obs, np.ndarray):
                import torch
                obs, cover = (torch.as_tensor(x, device=device) for x in (obs, cover))
        overlap = (cover > .9) & (init > .08) & (obs > .03)
        if name not in regions or not overlap.any():
            corrected.stacks[name] = (obs, cover)
            continue
        gain = median(init[overlap] / obs[overlap])
        data = image.get_fdata(dtype=np.float32)
        axis = np.argmax(nib.affines.voxel_sizes(image.affine))
        valid = usable_slices(data, axis, stack.get("usable_slices"))
        fields = candidates(data, axis, valid, 5, device)
        fields = project_fields(fields, image, affine, init.shape, axis, poses.get(name), 5, device)
        change, confidence[name] = choose_detail(fields, cover, gain, regions[name],
                                                 residual, forward, adjoint, blur)
        corrected.stacks[name] = (obs + change, cover)
        del fields, change
    return corrected, confidence
