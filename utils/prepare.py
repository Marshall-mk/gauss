"""Prepare native stacks and their geometry for the reconstruction runner."""

import json
import os
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize


def restore_native_sampling(prepared, raw, destination):
    """Transfer prepared registration to the raw pixels and write a native case."""
    manifest = json.loads((prepared / "manifest.json").read_text())
    destination.mkdir(parents=True, exist_ok=True)
    stacks = []
    for stack in manifest["stacks"]:
        registered = nib.load(prepared / stack["path"])
        native = nib.as_closest_canonical(
            nib.load(raw / stack["path"].replace("_orig", ""))
        )
        pixels = native.get_fdata(dtype=np.float32)
        # Hydra's prepared spacing preserves the first voxel centre in this
        # cohort. Check the mapping against the registered pixels before using it.
        ratio = nib.affines.voxel_sizes(native.affine) / nib.affines.voxel_sizes(
            registered.affine
        )
        affine = registered.affine @ np.diag([*ratio, 1])
        expected = registered.get_fdata(dtype=np.float32)
        # Recover small sub-pixel origin shifts introduced by resampling. The
        # calibration target here is the same stack before/after preparation.
        pts = np.array(np.nonzero(expected > np.percentile(expected, 85)))[:, ::13]
        pts = pts[:, ((pts > 1) & (pts < np.array(expected.shape)[:, None] - 2)).all(0)]
        measured = expected[tuple(pts)]

        def mismatch(offset):
            v = map_coordinates(
                pixels,
                pts / ratio[:, None] + offset[:, None],
                order=1,
                mode="nearest",
            )
            return 1 - np.corrcoef(v, measured)[0, 1]

        opt = minimize(mismatch, np.zeros(3), method="Powell", bounds=[(-3, 3)] * 3)
        print(
            stack["path"],
            native.shape,
            "origin offset (native vox)",
            opt.x,
            "correlation",
            1 - opt.fun,
            flush=True,
        )
        if not opt.fun < 0.035:
            raise ValueError("Native-to-prepared geometry or signal mismatch")
        affine[:3, 3] -= affine[:3, :3] @ opt.x
        nib.save(nib.Nifti1Image(pixels, affine), destination / stack["path"])
        stacks.append(
            dict(stack, acquisition_spacing=nib.affines.voxel_sizes(affine).tolist())
        )
    manifest["stacks"] = stacks
    for name in (
        [manifest.get(k) for k in ("recon_grid", "grid_mask", "grid_coverage", "gt_mask")]
        + list(manifest.get("gt", {}).values())
        + [s.get("mask") for s in stacks]
    ):
        if name and not (destination / name).exists():
            (destination / name).symlink_to(
                os.path.relpath(prepared / name, destination)
            )
    manifest["source"] = (
        "Native acquired samples reoriented and reheadered using prepared rigid geometry"
    )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))


def union_grid(shapes, affines, spacing):
    """Cover the outer voxel faces of all registered stacks in a RAS grid."""
    if not isinstance(spacing, (int, float)) or not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("fusion.mm must be positive for a union grid")
    corners = np.concatenate([
        nib.affines.apply_affine(affine, list(product(*[(-0.5, n - 0.5) for n in shape])))
        for shape, affine in zip(shapes, affines)
    ])
    low, high = corners.min(axis=0), corners.max(axis=0)
    shape = np.ceil((high - low) / spacing - 1e-8).astype(int)
    affine = np.diag([spacing, spacing, spacing, 1.0])
    affine[:3, 3] = low + spacing / 2
    return shape.tolist(), affine


def registration_image(image, sitk):
    """Copy a NIfTI to SimpleITK with both images using RAS world coordinates."""
    data = image.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(data).all() or np.min(data) == np.max(data):
        raise ValueError("Expected an image with finite, varying intensities")
    affine = image.affine
    spacing = nib.affines.voxel_sizes(affine)
    direction = affine[:3, :3] / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4):
        raise ValueError("Expected an orthogonal image affine")
    # SimpleITK's NumPy interface uses z, y, x array order.
    result = sitk.GetImageFromArray(data.T)
    result.SetSpacing(tuple(spacing))
    result.SetOrigin(tuple(affine[:3, 3]))
    result.SetDirection(tuple(direction.ravel()))
    return result


def correct_bias_field(image, source, sitk):
    """Fit a smooth 3D N4 field and apply it on the original voxel grid."""
    try:
        native = registration_image(image, sitk)
        spacing = native.GetSpacing()
        size = native.GetSize()
        # Subsample fine in-plane axes for fitting and keep thick slices.
        shrink = [max(1, min(4, round(3.0 / step), n // 8)) for step, n in zip(spacing, size)]
        shrink[int(np.argmax(spacing))] = 1
        sampled = sitk.Shrink(native, shrink)
        mask = sitk.OtsuThreshold(sampled, 0, 1, 200) & (sampled > 0)
        foreground = sitk.GetArrayViewFromImage(mask) != 0
        if not foreground.any():
            raise ValueError("No positive foreground for estimating a bias field")

        correction = sitk.N4BiasFieldCorrectionImageFilter()
        correction.SetNumberOfThreads(4)
        correction.SetMaximumNumberOfIterations([40, 20])
        # A coarse spline and two levels constrain the fit to smooth changes.
        correction.SetNumberOfControlPoints([
            3 + int(np.ceil(n * step / 150)) for n, step in zip(size, spacing)
        ])
        correction.Execute(sampled, mask)
        sampled_field = sitk.GetArrayFromImage(correction.GetLogBiasFieldAsImage(sampled))
        log_field = sitk.GetArrayFromImage(correction.GetLogBiasFieldAsImage(native)).T
        # Remove the arbitrary global gain. Fusion still matches stack scales.
        log_field -= np.median(sampled_field[foreground])
        corrected = sitk.GetArrayViewFromImage(native).T / np.exp(log_field)
        if not np.isfinite(corrected).all():
            raise ValueError("Correction produced non-finite intensities")
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"N4 bias correction failed for {source}: {exc}") from exc
    print(f"N4 bias correction: {source}", flush=True)
    return nib.Nifti1Image(corrected, image.affine)


def correct_prepared_case_bias(case, destination):
    """Stage corrected stacks from a prepared case and preserve review mask paths."""
    import SimpleITK as sitk

    manifest = json.loads((case / "manifest.json").read_text())
    destination.mkdir()
    if manifest.get("grid_mask"):
        manifest["grid_mask"] = str((case / manifest["grid_mask"]).resolve())
    for index, stack in enumerate(manifest["stacks"]):
        name = Path(stack["path"])
        path = case / name
        corrected = correct_bias_field(nib.load(path), path.name, sitk)
        if name.is_absolute() or ".." in name.parts:
            name = Path(str(index)) / name.name
        staged = destination / name
        staged.parent.mkdir(parents=True, exist_ok=True)
        nib.save(corrected, staged)
        stack["path"] = str(name)
        if stack.get("mask"):
            stack["mask"] = str((case / stack["mask"]).resolve())
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))


def register_stack(fixed, moving, sitk):
    """Estimate a rigid moving-world to fixed-world transform."""
    registration = sitk.ImageRegistrationMethod()
    registration.SetNumberOfThreads(4)
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration.SetInterpolator(sitk.sitkLinear)
    fixed_centre = fixed.TransformContinuousIndexToPhysicalPoint(
        tuple((n - 1) / 2 for n in fixed.GetSize())
    )
    identity = sitk.Euler3DTransform()
    identity.SetCenter(fixed_centre)
    centred = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS
    )

    # Let the acquired world alignment compete with intensity-centred
    # initialization so changes in acquisition FOV alone do not shift a stack.
    score_stride = int(np.ceil((np.prod(fixed.GetSize()) / 300_000) ** (1 / 3)))
    coarse = sitk.Shrink(fixed, [
        min(score_stride, max(1, n // 12)) for n in fixed.GetSize()
    ])

    def score(transform):
        registration.SetInitialTransform(transform, inPlace=False)
        try:
            return registration.MetricEvaluate(coarse, moving)
        except RuntimeError:
            return np.inf

    initial = min((identity, centred), key=score)
    initial_score = score(initial)
    if not np.isfinite(initial_score):
        raise ValueError("No useful overlap between the fixed image and a native stack")

    # The coarsest levels still need several samples across a thick stack.
    levels = [factor for factor in (4, 2, 1)
              if factor == 1 or min(fixed.GetSize()) // factor >= 5]
    registration.SetShrinkFactorsPerLevel(levels)
    registration.SetSmoothingSigmasPerLevel([{4: 2, 2: 1, 1: 0}[factor] for factor in levels])
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentagePerLevel([
        min(1.0, max(0.1, 2000 / np.prod([max(1, n // factor) for n in fixed.GetSize()])))
        for factor in levels
    ], seed=1234)
    registration.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4, numberOfIterations=160,
        gradientMagnitudeTolerance=1e-8,
    )
    registration.SetOptimizerScalesFromPhysicalShift()
    # SimpleITK samples the moving image at a point in fixed coordinates.
    # Invert this map to express the unchanged moving voxels in fixed space.
    fitted = registration.Execute(fixed, moving)
    fitted_score = score(fitted)
    selected = fitted if fitted_score <= initial_score else initial
    inverse = selected.GetInverse()
    transform = np.eye(4)
    origin = np.asarray(inverse.TransformPoint((0.0, 0.0, 0.0)))
    transform[:3, :3] = np.column_stack([
        np.asarray(inverse.TransformPoint(tuple(unit))) - origin for unit in np.eye(3)
    ])
    transform[:3, 3] = origin
    return transform, float(initial_score), float(min(initial_score, fitted_score))


def prepare_native_stacks(paths, destination, spacing, *, reference_grid=None,
                          rigid_registration=True, bias_field=False):
    """Prepare the native headers and output grid, with optional rigid alignment."""
    if len(paths) != 3:
        raise ValueError("Supply three native stacks")
    images = [nib.as_closest_canonical(nib.load(path)) for path in paths]
    if any(len(image.shape) != 3 or min(image.shape) < 4 for image in images):
        raise ValueError("Native stacks must be 3D with at least four voxels on each axis")
    spacings = [nib.affines.voxel_sizes(image.affine) for image in images]
    axes = [int(np.argmax(step)) for step in spacings]
    if sorted(axes) != [0, 1, 2]:
        raise ValueError("Expected three native views with different thick axes")
    if rigid_registration or bias_field:
        import SimpleITK as sitk

    if bias_field:
        images = [correct_bias_field(image, path.name, sitk) for path, image in zip(paths, images)]
    reference = nib.load(reference_grid) if reference_grid else images[0]
    if reference_grid:
        if len(reference.shape) != 3 or min(reference.shape) < 4:
            raise ValueError("reference_grid must be a 3D image")
        basis = reference.affine[:3, :3]
        scale2 = np.sum(basis[:, 0] ** 2)
        if not np.allclose(basis.T @ basis, np.eye(3) * scale2, rtol=1e-5, atol=1e-5):
            raise ValueError("reference_grid must have an isotropic, orthogonal affine")
    if rigid_registration:
        fixed = registration_image(reference, sitk)

    destination.mkdir()
    stacks, affines, records = [], [], []
    for index, (path, image, axis, step) in enumerate(zip(paths, images, axes, spacings)):
        transform, before, after = np.eye(4), None, None
        if rigid_registration and (reference_grid or index):
            try:
                transform, before, after = register_stack(fixed, registration_image(image, sitk), sitk)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"Rigid registration failed for {path}: {exc}") from exc
            print(f"Rigid registration {path.name}: negative MI {before:.4f} -> {after:.4f}",
                  flush=True)
        affine = transform @ image.affine
        affines.append(affine)
        name = ("sagittal", "coronal", "axial")[axis] + ".nii.gz"
        registered = nib.Nifti1Image(
            image.get_fdata(dtype=np.float32, caching="unchanged"), affine
        )
        nib.save(registered, destination / name)
        stacks.append(dict(path=name, contrast="t2", acquisition_spacing=step.tolist()))
        records.append(dict(
            source=str(path), prepared_stack=name,
            moving_world_to_fixed_world=transform.tolist(), registered_affine=affine.tolist(),
            negative_mutual_information_before=before, negative_mutual_information_after=after,
        ))

    if reference_grid:
        shape, affine = list(reference.shape), reference.affine
    else:
        shape, affine = union_grid([image.shape for image in images], affines, spacing)
    grid = dict(shape=shape, affine=affine.tolist(), exact=True)
    (destination / "manifest.json").write_text(json.dumps(dict(grid=grid, stacks=stacks), indent=2))
    (destination / "registration.json").write_text(json.dumps(dict(
        enabled=rigid_registration,
        fixed_image=str(reference_grid or paths[0]) if rigid_registration else None,
        grid=grid, stacks=records,
    ), indent=2))
