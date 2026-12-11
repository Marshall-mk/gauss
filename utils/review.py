"""Compare unblurred output and slab predictions to corresponding native planes."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import label, map_coordinates, spline_filter
from src import continuous_gaussian


def sample(coeff, transform, pts):
    """Sample spline coefficients on a plane mapped into the output grid."""
    xyz = transform[:3, :3] @ pts.reshape(3, -1) + transform[:3, 3:4]
    return map_coordinates(coeff, xyz, order=3, prefilter=False).reshape(pts.shape[1:])


def write_review(settings):
    """Compare the native acquisition with thin, slab and halfway views."""
    manifest = json.loads((settings.case / "manifest.json").read_text())
    poses = json.loads(settings.pose.read_text())["transforms"] if settings.pose else {}
    methods = []
    for spec in settings.methods:
        name, path = spec.split("=", 1)
        if path.endswith(".npz"):
            with np.load(path) as model:
                if "field" not in model or str(model["field"]) != "continuous":
                    raise ValueError("Direct Gaussian review requires a continuous fit")
                parameters = tuple(float(model[key]) for key in
                                   ("sigma_mm", "gaussian_cutoff", "normalization"))
                methods.append((name, model["affine"], model["amplitude"], parameters))
            continue
        img = nib.load(path)
        methods.append(
            (
                name,
                img.affine,
                spline_filter(img.get_fdata(dtype=np.float32), output=np.float32),
                None,
            )
        )
    cols = 1 + (3 if settings.detail else 2) * len(methods)
    fig, axes = plt.subplots(3, cols, figsize=(3 * cols, 8.8), squeeze=False)
    brain = nib.load(settings.case / manifest["grid_mask"]) if manifest.get("grid_mask") else None
    for row, s in enumerate(manifest["stacks"]):
        img = nib.load(settings.case / s["path"])
        src = img.get_fdata(dtype=np.float32)
        ax = np.argmax(nib.affines.voxel_sizes(img.affine))
        k = int(np.round((src.shape[ax] - 1) * settings.fraction))
        stack = np.take(src, k, axis=ax)
        if not np.any(stack > 0):
            acquired = np.flatnonzero(np.any(src > 0, axis=tuple(d for d in range(3) if d != ax)))
            if not acquired.size:
                raise ValueError(f"No positive intensities in {s['path']}")
            k = int(acquired[np.argmin(abs(acquired - k))])
            stack = np.take(src, k, axis=ax)
        pts = np.insert(np.indices(stack.shape, dtype=float), ax, k, axis=0)
        mask = stack > 0
        # Use legacy masks when available, or localize the plot from native
        # foreground alone. This choice does not affect the reconstruction.
        for mask_img in (nib.load(settings.case / s["mask"]) if s.get("mask") else None, brain):
            if mask_img is None:
                continue
            mapped = nib.affines.apply_affine(
                np.linalg.solve(mask_img.affine, img.affine), pts.reshape(3, -1).T
            ).T
            mask &= map_coordinates(
                mask_img.get_fdata(dtype=np.float32), mapped, order=0
            ).reshape(stack.shape) > 0.5
        if not s.get("mask") and brain is None:
            mask &= stack > 0.10 * np.percentile(stack[mask], 95)
        components, count = label(mask)
        if count:
            mask = components == np.bincount(components.ravel())[1:].argmax() + 1
        if not np.any(mask):
            mask = stack > 0
        if not np.any(mask):
            raise ValueError(f"Selected review slice {k} in {s['path']} is empty")
        x, y = np.where(mask)
        crop = (
            slice(max(0, x.min() - 8), min(stack.shape[0], x.max() + 9)),
            slice(max(0, y.min() - 8), min(stack.shape[1], y.max() + 9)),
        )
        if settings.detail:
            # RAS-oriented stacks: lateral/posterior in axial, superior/lateral
            # in coronal, posterior/superior in sagittal. Same physical crop.
            pos = {2: (0.29, 0.27), 1: (0.30, 0.77), 0: (0.26, 0.75)}[int(ax)]
            centre = np.array([x.min(), y.min()]) + pos * np.array(
                [np.ptp(x), np.ptp(y)]
            )
            half = np.rint(
                30 / np.delete(nib.affines.voxel_sizes(img.affine), ax)
            ).astype(int)
            crop = tuple(
                slice(max(0, int(c) - h), min(n, int(c) + h))
                for c, h, n in zip(centre, half, stack.shape)
            )
        panels = [("Native acquisition", stack)]
        lo, hi = np.percentile(stack[mask], [1, 99.5])
        for name, aff, coeff, gaussian in methods:
            native_aff = img.affine
            if poses and name in settings.pose_method:
                native_aff = np.array(poses[s["path"]][k]) @ native_aff
            trans = np.linalg.solve(aff, native_aff)
            if gaussian is not None:
                sigma, cutoff, normalization = gaussian
                profile = getattr(settings, "profile", "gaussian")
                if profile != "gaussian":
                    raise ValueError("Continuous review requires a Gaussian slice profile")

                def render_plane(width, shift=0.0):
                    precision, scale = continuous_gaussian.slab_geometry(
                        aff, native_aff, ax, width, sigma, normalization
                    )
                    points = nib.affines.apply_affine(trans, pts.reshape(3, -1).T)
                    points += shift * trans[:3, ax]
                    return continuous_gaussian.render(coeff, points, precision, scale,
                                             cutoff).reshape(stack.shape)

                thin = render_plane(0).clip(0)
                slab = render_plane(settings.thickness)
                mid = render_plane(0, 0.5).clip(0) if settings.detail else None
            else:
                thin = sample(coeff, trans, pts)
                if getattr(settings, "profile", "gaussian") == "box":
                    offsets = np.linspace(-0.5, 0.5, 17) * settings.thickness
                    w = np.ones_like(offsets)
                else:
                    offsets = np.linspace(-1.25, 1.25, 17) * settings.thickness
                    w = np.exp(-0.5 * (offsets * 2.35482 / settings.thickness) ** 2)
                slab = np.zeros_like(thin)
                for off, weight in zip(offsets, w / w.sum()):
                    coords = pts.copy()
                    coords[ax] += off
                    slab += weight * sample(coeff, trans, coords)
                if settings.detail:
                    between = pts.copy()
                    between[ax] += 0.5
                    mid = sample(coeff, trans, between)
            l, h = np.percentile(slab[mask], [1, 99.5])
            scale = (hi - lo) / max(h - l, 1e-8)
            panels += [
                (name + "\nthin section", (thin - l) * scale + lo),
                (name + "\nslab prediction", (slab - l) * scale + lo),
            ]
            if settings.detail:
                panels.append((name + "\n+½ slice interval", (mid - l) * scale + lo))
        for col, (name, arr) in enumerate(panels):
            axp = axes[row, col]
            axp.imshow(
                arr[crop].T,
                origin="lower",
                cmap="gray",
                vmin=lo,
                vmax=hi,
                interpolation="nearest",
            )
            axp.set_xticks([])
            axp.set_yticks([])
            if row == 0:
                axp.set_title(name)
            if col == 0:
                axp.set_ylabel(s["path"].split("_")[0] + f"  {k}")
    fig.suptitle(
        settings.case.name + "   |   native pixel coordinates   |   matched brain window"
    )
    fig.tight_layout()
    settings.out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(settings.out, dpi=130)
    plt.close(fig)
