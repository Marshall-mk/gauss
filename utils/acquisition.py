"""Resolve acquisition metadata and flag suspect native slices."""

import json
from itertools import combinations, product
from pathlib import Path

import nibabel as nib
import numpy as np


VIEWS = ("sagittal", "coronal", "axial")


def usable_slices(data, axis, usable=None):
    """Return available indices without compressing the native slice axis."""
    present = np.flatnonzero(np.any(data != 0, axis=tuple(d for d in range(3) if d != axis)))
    return present if usable is None else np.intersect1d(present, usable)


def slice_profile_factor(stack, fallback):
    """Convert the resolved profile width in mm to native slice intervals."""
    width = stack.get("slice_thickness_mm")
    return fallback if width is None else width / max(stack["acquisition_spacing"])


def slice_flags(planes, present):
    """Flag intensity and extent anomalies for review, without dropping data."""
    first, last = present[[0, -1]]
    stats = []
    for plane in planes:
        positive = plane[plane > 0]
        stats.append((float(np.percentile(positive, 90)) if positive.size else 0.0, positive.size))
    foreground_cutoff = 0.10 * np.median([stats[i][0] for i in present])
    records = []
    for i, plane in enumerate(planes):
        intensity, foreground = stats[i]
        flags = []
        if i not in present:
            flags.append("empty_interior" if first < i < last else "empty_edge")
        else:
            if (i > first and np.array_equal(plane, planes[i - 1])):
                flags.append("duplicate_previous")
            # Compare both neighbours to avoid treating a gradual change in
            # anatomy or coil sensitivity as an abrupt signal dropout.
            if first < i < last:
                if intensity < 0.4 * min(stats[i - 1][0], stats[i + 1][0]):
                    flags.append("low_signal")
                if foreground < 0.35 * min(stats[i - 1][1], stats[i + 1][1]):
                    flags.append("abrupt_foreground_loss")
            border = np.concatenate((plane[0], plane[-1], plane[1:-1, 0], plane[1:-1, -1]))
            if foreground_cutoff > 0 and np.mean(border > foreground_cutoff) > 0.1:
                flags.append("foreground_at_border")
        records.append(dict(index=i, positive_pixels=foreground, signal_p90=intensity, flags=flags))
    return records


def inspect_header(source):
    """Check coded transforms in the original NIfTI header."""
    warnings = []
    units, _ = source.header.get_xyzt_units()
    if units not in ("mm", "unknown"):
        raise ValueError(f"Expected millimetre NIfTI coordinates, found {units}")
    if units == "unknown":
        warnings.append("Assumed millimetres because spatial units are unspecified")
    qform, qcode = source.get_qform(coded=True)
    sform, scode = source.get_sform(coded=True)
    if qcode and scode:
        corners = list(product(*[(0, n - 1) for n in source.shape[:3]]))
        delta = nib.affines.apply_affine(qform - sform, corners)
        distance = float(np.linalg.norm(delta, axis=1).max())
        if distance > 0.5:
            warnings.append(f"qform and sform differ by up to {distance:.2f} mm at image corners")
    elif not (qcode or scode):
        warnings.append("NIfTI has no coded qform or sform")
    return warnings


def stage_acquisitions(case, destination, config, profile_fallbacks, sources=None):
    """Write a temporary manifest carrying per-stack metadata and usable slices."""
    manifest = json.loads((case / "manifest.json").read_text())
    destination.mkdir()
    report = dict(slice_indexing="zero-based indices in the prepared native stack", stacks={})
    normals = {}
    if manifest.get("grid_mask"):
        manifest["grid_mask"] = str((case / manifest["grid_mask"]).resolve())
    for stack in manifest["stacks"]:
        name = stack["path"]
        path = case / name
        source_path = Path((sources or {}).get(name, path))
        if not source_path.is_file():
            source_path = path
        source = nib.load(source_path)
        image = nib.load(path)
        step = nib.affines.voxel_sizes(image.affine)
        basis = image.affine[:3, :3] / step
        if not np.isfinite(image.affine).all() or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-3):
            raise ValueError(f"Expected a finite, orthogonal affine for {name}")
        axis = int(np.argmax(step))
        view = VIEWS[axis]
        normals[view] = basis[:, axis]
        options = config.get(view, {})
        if not isinstance(options, dict):
            raise ValueError(f"input_qc.{view} must be a mapping")
        warnings = inspect_header(source)
        width = options.get("slice_thickness_mm")
        if width is not None:
            if type(width) not in (int, float) or not np.isfinite(width) or width <= 0:
                raise ValueError(f"input_qc.{view}.slice_thickness_mm must be positive or null")
        width_source = "config" if width is not None else "profile_fallbacks"
        stem = source_path.name.removesuffix(".gz").removesuffix(".nii")
        sidecar = source_path.with_name(stem + ".json")
        if sidecar.is_file():
            try:
                metadata = json.loads(sidecar.read_text())
                if not isinstance(metadata, dict):
                    raise ValueError("expected a JSON object")
                candidate = metadata.get("SliceThickness")
                if width is None and candidate is not None:
                    if type(candidate) in (float, int) and np.isfinite(candidate) and candidate > 0:
                        width, width_source = candidate, str(sidecar)
                    else:
                        warnings.append("Invalid SliceThickness in NIfTI sidecar")
                interval = metadata.get("SpacingBetweenSlices")
                if type(interval) in (float, int) and not np.isclose(
                    abs(interval), step[axis], rtol=0.02, atol=0.05
                ):
                    warnings.append("Sidecar slice spacing disagrees with the NIfTI affine")
            except (OSError, ValueError):
                warnings.append("Could not read NIfTI sidecar")
        if width is None and stack.get("slice_thickness_mm") is not None:
            width, width_source = stack["slice_thickness_mm"], "case_manifest"
        if width is not None:
            if type(width) not in (float, int) or not np.isfinite(width) or width <= 0:
                raise ValueError(f"Expected positive slice thickness for {name}")
            stack["slice_thickness_mm"] = float(width)
        else:
            stack.pop("slice_thickness_mm", None)

        planes = np.moveaxis(image.get_fdata(dtype=np.float32), axis, 0)
        if not np.isfinite(planes).all():
            raise ValueError(f"Non-finite image values in {name}")
        present = usable_slices(planes, 0)
        exclusions = options.get("exclude_slices", [])
        if not isinstance(exclusions, list) or any(
            type(i) is not int or not 0 <= i < len(planes) for i in exclusions
        ):
            raise ValueError(f"input_qc.{view}.exclude_slices must contain valid zero-based indices")
        eligible = np.intersect1d(present, stack.get("usable_slices", present))
        usable = np.setdiff1d(eligible, exclusions)
        if not len(usable) or not any(np.any(planes[i] > 0) for i in usable):
            raise ValueError(f"No usable positive image signal remains in {name}")
        # Give prior and fit stages precisely the same eligibility list.
        stack["usable_slices"] = usable.tolist()
        slices = []
        if config["enabled"]:
            raw = nib.as_closest_canonical(source)
            if (source_path.resolve() != path.resolve() and raw.shape == image.shape
                    and np.argmax(nib.affines.voxel_sizes(raw.affine)) == axis):
                qc_data = np.moveaxis(raw.get_fdata(dtype=np.float32), axis, 0)
                qc_present = usable_slices(qc_data, 0)
                slices = slice_flags(qc_data, qc_present) if qc_present.size else []
            if not slices:
                slices = slice_flags(planes, present)
        for i in set(exclusions):
            if slices:
                slices[i]["flags"].append("excluded_by_user")
        report["stacks"][view] = dict(
            path=name, source=str(source_path), shape=list(image.shape), thick_axis=axis,
            in_plane_spacing_mm=np.delete(step, axis).tolist(), slice_spacing_mm=float(step[axis]),
            first_voxel_center_mm=image.affine[:3, 3].tolist(),
            slice_normal=basis[:, axis].tolist(),
            slice_thickness_mm=width, thickness_source=width_source,
            profile_factors={stage: slice_profile_factor(stack, fallback)
                             for stage, fallback in profile_fallbacks.items()},
            excluded_slices=sorted(set(exclusions)), usable_slices=usable.tolist(),
            warnings=warnings, slices=slices,
        )
        if stack.get("mask"):
            stack["mask"] = str((case / stack["mask"]).resolve())
        # Preserve stack names used by pose files. Inputs may be archived cases.
        if not Path(name).is_absolute():
            if ".." in Path(name).parts:
                raise ValueError(f"Expected a contained stack path in the case manifest: {name}")
            link = destination / name
            link.parent.mkdir(exist_ok=True, parents=True)
            link.symlink_to(path.resolve())

    angles = {}
    for a, b in combinations(normals, 2):
        angle = float(np.degrees(np.arccos(np.clip(abs(normals[a] @ normals[b]), 0, 1))))
        angles[f"{a}-{b}"] = angle
        if angle < 20:
            raise ValueError(f"{a} and {b} stack normals are nearly parallel ({angle:.1f} degrees)")
    report["stack_normal_angles_degrees"] = angles
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return report


def add_intersection_flags(report, measurements):
    """Attach held-out slice scores where there is sufficient cross-view support."""
    for stack in report["stacks"].values():
        scores = measurements.get(stack["path"])
        if scores is None:
            continue
        errors = [m["error"] for m in scores if m["error"] is not None]
        threshold = np.inf
        if len(errors) >= 5:
            median = np.median(errors)
            mad = np.median(np.abs(np.asarray(errors) - median))
            threshold = median + max(4 * 1.4826 * mad, 0.025)
        for record, measurement in zip(stack["slices"], scores):
            record["held_out_intersections"] = measurement
            if measurement["error"] is not None and measurement["error"] > threshold:
                record["flags"].append("high_intersection_error")
