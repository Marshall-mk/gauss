"""Initialize a shared volume from the registered stacks.

Project each stack onto the output grid and weight its local frequencies by
the native spacing and slice profile. The fused intensities are values at grid
nodes. The Gaussian amplitudes are computed from those values at export.
"""

import itertools
import json
from dataclasses import dataclass
from time import perf_counter

import nibabel as nib
import numpy as np
from utils.acquisition import slice_profile_factor, usable_slices
from scipy import fft
from scipy.ndimage import (
    affine_transform,
    gaussian_filter,
    map_coordinates,
    spline_filter,
)

INITIAL_VOLUME_NAME = "initial_reconstruction.nii.gz"
RECONSTRUCTION_NAME = "reconstruction.nii.gz"


def regrid(shape, affine, mm):
    """Retain the field of view while changing the sampling interval."""
    R = np.asarray(affine, dtype=np.float64)[:3, :3]
    step = np.linalg.norm(R, axis=0)  # current mm per voxel
    scale = np.asarray(mm, dtype=float) / step
    new_shape = tuple(int(round(s / f)) for s, f in zip(shape, scale))
    new = np.array(affine, dtype=np.float64, copy=True)
    new[:3, :3] = R * scale
    # Keep the FOV: the old grid's first voxel centre sits half an old voxel in
    # from the FOV corner, the new one half a new voxel.
    corner = np.asarray(affine, dtype=np.float64)[:3, 3] - 0.5 * R @ np.ones(3)
    new[:3, 3] = corner + 0.5 * new[:3, :3] @ np.ones(3)
    return new_shape, new


def moving_coordinates(points, native_slice, maps, axis, extent, as_index):
    """Invert the piecewise-linear extension of the rigid slice poses."""
    # A point's native slice coordinate determines which two poses to blend.
    # Recompute it after applying the blend. Six updates approximate the inverse.
    for _ in range(6):
        clipped = native_slice.clip(0, extent - 1)
        lower = as_index(clipped)
        upper = (lower + 1).clip(max=extent - 1)
        fraction = clipped - lower
        left = (maps[lower, axis] * points).sum(-1)
        right = (maps[upper, axis] * points).sum(-1)
        native_slice = 0.5 * native_slice + 0.5 * ((1 - fraction) * left + fraction * right)
    coords = []
    for direction in range(3):
        left = (maps[lower, direction] * points).sum(-1)
        right = (maps[upper, direction] * points).sum(-1)
        coords.append((1 - fraction) * left + fraction * right)
    return coords


def numpy_coordinate_batches(maps, base, shape, axis, extent):
    grid = np.indices(shape[1:], dtype="f")
    for i in range(shape[0]):
        points = np.stack([np.full_like(grid[0], i), *grid, np.ones_like(grid[0])], -1)
        yield i, moving_coordinates(points, points @ base[axis], maps, axis, extent,
                                    lambda clipped: clipped.astype(np.int32))


def torch_coordinate_batches(maps, base, shape, axis, extent, device):
    import torch

    maps = torch.as_tensor(maps, device=device)
    base = torch.as_tensor(base[axis], device=device)
    y, z = torch.meshgrid(
        torch.arange(shape[1], dtype=torch.float32, device=device),
        torch.arange(shape[2], dtype=torch.float32, device=device), indexing="ij"
    )
    # Limit the working set regardless of the size of the output field of view.
    planes = max(1, 524288 // (shape[1] * shape[2]))
    for start in range(0, shape[0], planes):
        end = min(start + planes, shape[0])
        batch_shape = (end - start, *shape[1:])
        x = torch.arange(start, end, dtype=torch.float32, device=device)[:, None, None]
        points = torch.stack(
            [x.expand(batch_shape), y.expand(batch_shape), z.expand(batch_shape),
             torch.ones(batch_shape, dtype=torch.float32, device=device)], dim=-1
        )
        coords = moving_coordinates(points, points.to(base.dtype) @ base,
                                    maps, axis, extent, lambda clipped: clipped.long())
        yield slice(start, end), torch.stack(coords).cpu().numpy()


def sample_moving_stack(
    data, src_affine, dst_affine, shape, axis, poses, subdivision, extent, idx,
    device="cpu",
):
    """Resample one posed stack with cubic interpolation and compute its support."""
    # Output voxel -> common world -> native world for each slice -> native voxel.
    maps = np.linalg.inv(src_affine) @ np.linalg.inv(poses) @ dst_affine
    maps = maps.astype(np.float32)
    base = np.linalg.solve(src_affine, dst_affine)
    coeff = spline_filter(data, output=np.float32, mode="nearest")
    out = np.empty(shape, np.float32)
    coverage = np.empty_like(out)
    batches = (numpy_coordinate_batches(maps, base, shape, axis, extent) if device == "cpu"
               else torch_coordinate_batches(maps, base, shape, axis, extent, device))
    gapped = len(idx) != idx[-1] - idx[0] + 1
    for destination, coords in batches:
        w = slice_coverage(coords[axis], idx, gapped)
        for d in range(3):
            if d != axis:
                w *= (coords[d] >= 0) & (coords[d] <= data.shape[d] - 1)
        coords[axis] *= subdivision
        out[destination] = map_coordinates(
            coeff, coords, order=3, mode="nearest", prefilter=False
        )
        coverage[destination] = w
    return out, coverage


def slice_coverage(position, idx, gapped):
    """Taper the stack ends and withdraw support near missing planes."""
    dist = np.minimum(position - idx[0] + 0.5, idx[-1] + 0.5 - position)
    weight = np.clip(dist / 1.4, 0, 1)
    if gapped:
        # The taper is piecewise linear between half-slice positions. Build a
        # short table instead of allocating nearest-index arrays for the volume.
        samples = np.arange(2 * idx[0] - 2, 2 * idx[-1] + 3) / 2
        upper = np.searchsorted(idx, samples)
        before = idx[(upper - 1).clip(0, len(idx) - 1)]
        after = idx[upper.clip(0, len(idx) - 1)]
        nearest = np.minimum(abs(samples - before), abs(samples - after))
        weight *= np.interp(position, samples, np.clip(2 * (1 - nearest), 0, 1))
    return weight


def project_stack(image, shape, affine, transport, poses=None, *, device="cpu",
                  accepted_slices=None):
    """Return projected intensities and acquisition coverage on the output grid."""
    data = image.get_fdata(dtype=np.float32)
    transform = np.linalg.solve(image.affine, affine)
    axis = np.argmax(nib.affines.voxel_sizes(image.affine))
    # Work on full native planes, including acquired background. Extrapolate
    # the outer slice for block transforms; the coverage weights taper it out.
    idx = usable_slices(data, axis, accepted_slices)
    if len(idx) == 0:
        raise ValueError("Expected at least one usable slice")
    gapped = len(idx) != idx[-1] - idx[0] + 1
    extent = data.shape[axis]
    sampling = transform.copy()
    subdivision = 5 if transport else 1
    if transport or gapped:
        from .transport import interpolate

        data = interpolate(data, axis, subdivision, idx)
        sampling[axis] *= subdivision
    else:
        data = data.take(np.arange(extent).clip(idx[0], idx[-1]), axis=axis)
    if poses is not None:
        return sample_moving_stack(
            data,
            image.affine,
            affine,
            shape,
            axis,
            poses,
            subdivision,
            extent,
            idx,
            device=device,
        )
    obs = affine_transform(
        data,
        sampling[:3, :3],
        sampling[:3, 3],
        output_shape=shape,
        order=3,
        mode="nearest",
    )
    axis_pos = transform[axis, 3]
    for i, grid in enumerate(np.ogrid[tuple(slice(n) for n in shape)]):
        axis_pos = axis_pos + transform[axis, i] * grid.astype(np.float32)
    coverage = slice_coverage(axis_pos, idx, gapped).astype(np.float32)
    # All stacks have broad in-plane FOV here. Check each in-plane border.
    for j in range(3):
        if j != axis:
            p = transform[j, 3]
            for i, grid in enumerate(np.ogrid[tuple(slice(n) for n in shape)]):
                p = p + transform[j, i] * grid.astype(np.float32)
            coverage *= (p >= 0) & (p <= data.shape[j] - 1)
    return obs, coverage


@dataclass
class StackProjections:
    """Per-stack intensity and coverage arrays before matching stack intensities."""

    affine: np.ndarray
    shape: tuple
    transport: bool
    stacks: dict


def fourier_patches(blocks, weights, models, window, penalty, starts):
    n = len(window)
    for i, j, k in starts:
        sl = np.s_[i : i + n, j : j + n, k : k + n]
        strengths = [float(w[sl].mean()) for w in weights]
        if max(strengths) < 0.001:
            continue
        numerator = 0.0
        denominator = 0.0
        for block, strength, (h, r) in zip(blocks, strengths, models):
            if strength < 0.001:
                continue
            spectrum = fft.rfftn(block[sl] * window)
            numerator += spectrum * (strength * r * h)
            denominator += strength * r * h * h
        patch = fft.irfftn(numerator / (denominator + penalty + 1e-7), s=window.shape)
        yield sl, patch


def batched_fourier_patches(blocks, weights, models, window, penalty, starts, device):
    import torch

    n = len(window)

    def tensor(array):
        return torch.as_tensor(array, device=device)

    def patch_view(volumes):
        # Keep a strided view on the device and gather only this batch's blocks.
        return (
            tensor(np.stack(volumes))
            .unfold(1, n, 1).unfold(2, n, 1).unfold(3, n, 1)
        )

    values = patch_view(blocks)
    coverage = patch_view(weights)
    transfer, reliability = tensor(np.asarray(models, dtype=np.float32)).unbind(1)
    window, penalty = tensor(window), tensor(penalty)
    while batch := tuple(itertools.islice(starts, 32)):
        i, j, k = tensor(np.asarray(batch, dtype=np.int64)).T
        strengths = coverage[:, i, j, k].mean(dim=(-3, -2, -1))
        supported = strengths >= 0.001
        strengths = strengths.masked_fill(~supported, 0)[:, :, None, None, None]
        weighted_transfer = strengths * reliability[:, None] * transfer[:, None]
        spectrum = torch.fft.rfftn(values[:, i, j, k] * window, dim=(-3, -2, -1))
        numerator = (spectrum * weighted_transfer).sum(dim=0)
        denominator = (weighted_transfer * transfer[:, None]).sum(dim=0)
        patches = torch.fft.irfftn(numerator / (denominator + penalty + 1e-7),
                                  s=window.shape, dim=(-3, -2, -1)).cpu().numpy()
        for (i, j, k), patch, active in zip(batch, patches, supported.any(dim=0).tolist()):
            if active:
                yield np.s_[i : i + n, j : j + n, k : k + n], patch


def stack_gain(values, coverage, anchor=None, anchor_coverage=None):
    """Match a stack in overlapping coverage or normalize its own signal."""
    if anchor is not None:
        overlap = (coverage > 0.9) & (anchor_coverage > 0.9)
        if np.any(overlap):
            source = np.percentile(values[overlap], 95)
            target = np.percentile(anchor[overlap], 95)
            if source > 0 and target > 0:
                return target / source
    inside = values[coverage > 0.9]
    scale = np.percentile(inside, 98) if inside.size else 0
    if scale <= 0:
        signal = values[(coverage > 0) & (values > 0)]
        scale = np.percentile(signal, 98) if signal.size else 1
    return 1 / scale


def initialize_volume(settings, *, keep_projections=False):
    """Write the initial volume and optionally retain projections for refinement."""
    started = perf_counter()
    manifest = json.loads((settings.case / "manifest.json").read_text())
    grid = manifest["grid"]
    if grid.get("exact"):
        shape, aff = tuple(grid["shape"]), np.asarray(grid["affine"])
    else:
        shape, aff = regrid(grid["shape"], grid["affine"], settings.mm)
    spacing = float(nib.affines.voxel_sizes(aff)[0])
    method = getattr(settings, "method", "fourier")
    if method not in ("fourier", "mean"):
        raise ValueError(f"Unknown fusion method: {method}")
    transport = settings.transport and method == "fourier"
    device = getattr(settings, "device", "cpu")
    projected = StackProjections(aff, shape, transport, {}) if keep_projections else None
    poses = json.loads(settings.pose.read_text())["transforms"] if settings.pose else {}
    if method == "mean":
        volume = registered_mean(settings.case, manifest["stacks"], shape, aff, poses, projected, device)
        save_lattice(
            volume, aff, settings.out, volume_name=INITIAL_VOLUME_NAME, save_amplitudes=False
        )
        return projected
    n = settings.block
    pad = n // 2
    f = [
        fft.fftfreq(n).astype("f"),
        fft.fftfreq(n).astype("f"),
        fft.rfftfreq(n).astype("f"),
    ]
    k = np.meshgrid(*f, indexing="ij")
    radius = np.sqrt(sum(v * v for v in k)) / spacing
    penalty = settings.ridge * (radius / 0.32) ** 2
    blocks, weights, models = [], [], []
    core = tuple(slice(pad, pad + d) for d in shape)
    for s in manifest["stacks"]:
        img = nib.load(settings.case / s["path"])
        v, w = project_stack(img, shape, aff, transport, poses.get(s["path"]), device=device,
                             accepted_slices=s.get("usable_slices"))
        if projected is not None:
            projected.stacks[s["path"]] = (v, w)
        if blocks:
            gain = stack_gain(v, w, blocks[0][core], weights[0][core])
        else:
            gain = stack_gain(v, w)
        blocks.append(np.pad((v * gain).astype("f"), pad, mode="edge"))
        weights.append(np.pad(w, pad, mode="edge"))
        axis = np.argmax(nib.affines.voxel_sizes(img.affine))
        delta = np.linalg.solve(aff[:3, :3], img.affine[:3, axis])
        fn = abs(sum(d * q for d, q in zip(delta, k)))  # cycles per slice interval
        # Cubic spline interpolation response along the coarse axis. At the
        # Nyquist transition smoothly suppress aliased interpolated frequencies.
        response = np.sinc(fn) ** 4 / ((2 + np.cos(2 * np.pi * fn)) / 3)
        thickness = slice_profile_factor(s, settings.thickness)
        transfer = response * np.exp(-2 * np.pi**2 * (fn * thickness / 2.35482) ** 2)
        reliability = np.exp(-np.minimum((fn / 0.48) ** 6, 60))
        if transport:
            # Treat inferred inter-slice detail as a low-weight prior only.
            # No deconvolution gain on frequencies inferred from flow.
            transfer = 1 - (1 - transfer) * reliability
            reliability = 0.12 + 0.88 * reliability
        models.append((transfer.astype("f"), reliability.astype("f")))
    projected_at = perf_counter()
    # Normalize the sum of overlapping patches to avoid seams at block edges.
    padded = blocks[0].shape
    output, total = np.zeros(padded, "f"), np.zeros(padded, "f")
    win = np.sin(np.pi * (np.arange(n) + 0.5) / n).astype("f")
    window = win[:, None, None] * win[None, :, None] * win[None, None, :]
    window_squared = window**2
    axes = [list(range(0, d - n, pad)) + [d - n] for d in padded]
    starts = itertools.product(*axes)
    patch_args = (blocks, weights, models, window, penalty, starts)
    patches = (fourier_patches(*patch_args) if device == "cpu"
               else batched_fourier_patches(*patch_args, device=device))
    for sl, patch in patches:
        output[sl] += patch * window
        total[sl] += window_squared
    vol = output[core] / np.maximum(total[core], 1e-7)
    vol *= np.maximum.reduce([w[core] for w in weights]).clip(0, 1)
    print(f"Fusion stages: stack projections ({device} poses) {projected_at - started:.1f}s, "
          f"Fourier ({device}) {perf_counter() - projected_at:.1f}s", flush=True)
    save_lattice(
        vol, aff, settings.out, volume_name=INITIAL_VOLUME_NAME, save_amplitudes=False
    )
    return projected


def registered_mean(case, stacks, shape, affine, poses, projected=None, device="cpu"):
    """Average intensity-matched cubic projections where the stacks overlap."""
    total = np.zeros(shape, np.float32)
    coverage = np.zeros(shape, np.float32)
    taper = np.zeros(shape, np.float32)
    for index, stack in enumerate(stacks):
        name = stack["path"]
        values, weights = project_stack(nib.load(case / name), shape, affine,
                                        transport=False, poses=poses.get(name), device=device,
                                        accepted_slices=stack.get("usable_slices"))
        if projected is not None:
            projected.stacks[name] = (values, weights)
        if index == 0:
            gain = stack_gain(values, weights)
            anchor, covered = values * gain, weights
        else:
            gain = stack_gain(values, weights, anchor, covered)
        total += (values * gain) * weights
        coverage += weights
        np.maximum(taper, weights, out=taper)
    return total / np.maximum(coverage, 1e-7) * taper


def save_reconstruction(image, path, dtype):
    """Encode with NIfTI linear scaling over the image range for signed int8."""
    if dtype not in ("int8", "float32"):
        raise ValueError("output.dtype must be int8 or float32")
    image.set_data_dtype(dtype)
    image.header.set_slope_inter(None, None)
    nib.save(image, path)


def save_lattice(vol, aff, out, output_dtype="float32", *,
                 volume_name=RECONSTRUCTION_NAME, save_amplitudes=True):
    """Export the reconstructed NIfTI and optionally the Gaussian amplitudes."""
    shape = vol.shape
    out.mkdir(parents=True, exist_ok=True)
    # Convert nodal values to signed amplitudes of overlapping Gaussian atoms.
    # The discrete separable kernel below is the field restricted to its nodes.
    h = np.arange(-2, 3)
    kern = np.exp(-0.5 * (h / 0.65) ** 2)
    kern /= kern.sum()

    def kernel_response(freq):
        return sum(w * np.cos(2 * np.pi * freq * i) for w, i in zip(kern, h)).astype(
            "f"
        )

    spectrum = fft.rfftn(vol)
    for ax, size in enumerate(shape):
        bins = fft.rfftfreq(size) if ax == 2 else fft.fftfreq(size)
        dims = [1, 1, 1]
        dims[ax] = -1
        spectrum /= kernel_response(bins).reshape(dims)
    amps = fft.irfftn(spectrum, s=shape)
    reconstructed = gaussian_filter(amps, 0.65, radius=2, mode="wrap")
    print(
        "grid",
        shape,
        "Gaussian synthesis max error",
        abs(reconstructed - vol).max(),
        flush=True,
    )
    save_reconstruction(
        nib.Nifti1Image(reconstructed.clip(0), aff), out / volume_name, output_dtype
    )
    if save_amplitudes:
        np.savez_compressed(
            out / "gaussians.npz",
            amplitude=amps,
            affine=aff,
            sigma_mm=0.65 * float(nib.affines.voxel_sizes(aff).mean()),
        )
