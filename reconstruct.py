"""Reconstruct three native MRI stacks using the registered Gaussian lattice."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import nibabel as nib
import numpy as np
import torch
import yaml

from src.continuous_gaussian import CUTOFF, load_kernel
from src.fusion import (
    INITIAL_VOLUME_NAME, RECONSTRUCTION_NAME, initialize_volume, save_reconstruction,
)
from src.refinement import refine_volume
from src.registration import estimate_slice_poses
from utils.acquisition import add_intersection_flags, stage_acquisitions
from utils.prepare import correct_prepared_case_bias, prepare_native_stacks, restore_native_sampling

DEFAULT_CONFIG = Path(__file__).with_name("reconstruction.yaml")


def apply_overrides(cfg, overrides):
    """Apply dotted CLI keys using the supplied YAML template's setting types."""
    schema = yaml.safe_load(DEFAULT_CONFIG.read_text())
    schema["refinement"]["gaussian_cutoff"] = CUTOFF
    for override in overrides:
        key, separator, raw_value = override.partition("=")
        if not separator or not key or not raw_value.strip():
            raise ValueError(f"Expected KEY=VALUE for --set, got {override!r}")
        section, settings = schema, cfg
        parts = key.split(".")
        for part in parts[:-1]:
            section = section.get(part)
            if not isinstance(section, dict):
                raise ValueError(f"Unknown configuration key: {key}")
            settings = settings.setdefault(part, {})
            if not isinstance(settings, dict):
                raise ValueError(f"Cannot override {key} inside a value that is not a mapping")
        name = parts[-1]
        if name not in section:
            raise ValueError(f"Unknown configuration key: {key}")
        default = section[name]
        if isinstance(default, dict):
            raise ValueError(f"Use a dotted setting inside {key}, such as {key}.{next(iter(default))}")
        value = yaml.safe_load(raw_value)
        if key.endswith(".slice_thickness_mm"):
            if value is not None and type(value) not in (int, float):
                raise ValueError(f"{key} expects a number in mm or null")
        elif default is None:
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{key} expects a path or null")
        elif isinstance(default, float):
            if type(value) not in (float, int):
                raise ValueError(f"{key} expects a number")
        elif type(value) is not type(default):
            raise ValueError(f"{key} expects a YAML {type(default).__name__} value")

        # CLI paths are relative to the working directory, even with --config.
        if key == "native_stacks":
            if not all(isinstance(path, str) for path in value):
                raise ValueError("native_stacks expects a list of paths")
            value = [str(Path(path).expanduser().resolve()) for path in value]
        elif key == "review.fractions":
            if any(
                type(position) not in (int, float) or not 0 <= position <= 1
                for position in value
            ):
                raise ValueError("review.fractions expects numbers between 0 and 1")
        elif key in {"reference_grid", "out"} and value is not None:
            value = str(Path(value).expanduser().resolve())
        settings[name] = value


def main():
    """Prepare and validate the inputs, fit one volume, then write its review."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Named flags take precedence over --set, which takes precedence over YAML. "
               "CLI paths are relative to the working directory. "
               "Paths in YAML are relative to the config file.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--case",
        type=Path,
        help="Native registered case directory, or prepared case with --raw",
    )
    inputs.add_argument(
        "--native-stacks", nargs=3, type=Path, metavar=("AXIAL", "CORONAL", "SAGITTAL"),
        help="Paths to three native T2 NIfTIs. The first is fixed in union mode.",
    )
    parser.add_argument(
        "--reference-grid", type=Path, help="Isotropic NIfTI for the exact output grid",
    )
    parser.add_argument(
        "--raw",
        type=Path,
        help="Original stacks corresponding to an existing Hydra FOV prepared case",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--qc-only", action="store_true",
                        help="Prepare stacks and write input QC without reconstructing")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"),
        help="Device for reconstruction (preparation and file I/O run on CPU)",
    )
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
        help="Override a YAML setting by dotted name, e.g. --set review.enabled=false. Repeatable.",
    )
    args = parser.parse_args()
    try:
        cfg = yaml.safe_load(args.config.read_text())
    except (OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if not isinstance(cfg, dict):
        parser.error("The configuration must be a YAML mapping")
    if "registration" in cfg:
        if "slice_pose" in cfg:
            parser.error("Use one section for slice-pose fitting: slice_pose or legacy registration")
        cfg["slice_pose"] = cfg.pop("registration")
    if args.overrides:
        try:
            apply_overrides(cfg, args.overrides)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            parser.error(str(exc))
    if args.native_stacks:
        cfg["native_stacks"] = [str(path.expanduser().resolve()) for path in args.native_stacks]
    if args.reference_grid:
        cfg["reference_grid"] = str(args.reference_grid.expanduser().resolve())
    for stage in ("input_qc", "bias_field", "rigid_registration", "slice_pose", "review"):
        stage_cfg = cfg.setdefault(stage, {})
        if not isinstance(stage_cfg, dict) or not isinstance(
            stage_cfg.setdefault("enabled", stage != "bias_field"), bool
        ):
            parser.error(f"{stage} must be a mapping with a boolean enabled setting")
    rigid_cfg = cfg["rigid_registration"]
    slice_pose_cfg = cfg["slice_pose"]
    review_cfg = cfg["review"]
    qc_cfg = cfg["input_qc"]
    if args.qc_only:
        qc_cfg["enabled"] = True
    bias_field = cfg["bias_field"]["enabled"]
    if slice_pose_cfg["enabled"]:
        defaults = dict(profile_factor=0.75, steps=100, lr=0.06, pose_penalty=0.00065)
        for name, value in defaults.items():
            slice_pose_cfg.setdefault(name, value)
    if review_cfg["enabled"]:
        review_cfg.setdefault("fractions", [0.32, 0.5, 0.68])
        review_cfg.setdefault("detail", True)
    device = args.device or cfg.get("device", "cpu")
    if device not in ("cpu", "cuda"):
        parser.error("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use a CUDA-enabled PyTorch environment with a GPU.")
    output = cfg.setdefault("output", {})
    if not isinstance(output, dict):
        parser.error("output must be a mapping with a dtype setting")
    output_dtype = output.setdefault("dtype", "float32")
    if output_dtype not in ("int8", "float32"):
        parser.error("output.dtype must be int8 or float32")
    save_initial = output.setdefault("save_initial", False)
    if not isinstance(save_initial, bool):
        parser.error("output.save_initial must be true or false")
    refinement_cfg = cfg["refinement"]
    fusion_cfg = cfg["fusion"]
    if fusion_cfg.get("method", "fourier") not in ("fourier", "mean"):
        parser.error("fusion.method must be fourier or mean")
    confidence = fusion_cfg.setdefault("confidence_transport", False)
    adaptive = refinement_cfg.setdefault("adaptive_guide", False)
    if not isinstance(confidence, bool) or not isinstance(adaptive, bool):
        parser.error("confidence_transport and adaptive_guide must be true or false")
    strength = refinement_cfg.setdefault("tensor_strength", 0.65)
    if type(strength) not in (int, float) or not 0 <= strength < 1:
        parser.error("refinement.tensor_strength must be between 0 inclusive and 1 exclusive")
    if confidence and (not fusion_cfg["transport"] or fusion_cfg.get("method", "fourier") != "fourier"):
        parser.error("confidence_transport requires Fourier fusion with transport enabled")
    if refinement_cfg.get("profile", "gaussian") not in ("gaussian", "box"):
        parser.error("refinement.profile must be gaussian or box")
    sampling = refinement_cfg.get("sampling", "linear")
    if sampling not in ("linear", "quadratic", "continuous"):
        parser.error("refinement.sampling must be linear, quadratic or continuous")
    preconditioner = refinement_cfg.setdefault("preconditioner", "legacy")
    if preconditioner not in ("legacy", "jacobi"):
        parser.error("refinement.preconditioner must be legacy or jacobi")
    if sampling == "continuous" and preconditioner == "jacobi":
        parser.error("Jacobi is available for linear and quadratic sampling")
    if sampling == "continuous" and refinement_cfg.get("profile", "gaussian") != "gaussian":
        parser.error("Continuous sampling requires refinement.profile: gaussian")
    if sampling == "continuous":
        cutoff = refinement_cfg.setdefault("gaussian_cutoff", CUTOFF)
        if not isinstance(cutoff, (int, float)) or not np.isfinite(cutoff) or cutoff < 4:
            parser.error("refinement.gaussian_cutoff must be finite and at least 4")
    if refinement_cfg.get("coverage_reg", 0) < 0:
        parser.error("refinement.coverage_reg must be nonnegative")
    base = args.config.resolve().parent
    paths = [(base / path).resolve() for path in cfg.get("native_stacks", [])]
    reference = (base / cfg["reference_grid"]).resolve() if cfg.get("reference_grid") else None
    # Archived Hydra manifests can still skip stack-wise registration.
    legacy_case = args.case or (base / cfg["case"] if cfg.get("case") and not paths else None)
    source_case = legacy_case.resolve() if legacy_case else None
    raw = args.raw or (base / cfg["raw"] if source_case and cfg.get("raw") else None)
    if source_case and reference:
        parser.error("reference_grid is used with native_stacks")
    if raw and not source_case:
        parser.error("--raw requires a prepared --case")
    if not source_case and len(paths) != 3:
        parser.error("Supply three native T2 images with --native-stacks or native_stacks in YAML")
    case = source_case
    out = (args.out or args.config.parent / cfg["out"]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        parser.error(f"Choose a new output directory ({out} already exists)")
    if sampling == "continuous" and device == "cpu" and not args.qc_only:
        try:
            load_kernel()
        except (OSError, RuntimeError) as exc:
            parser.error(str(exc))
    if device == "cuda" and not args.qc_only:
        from src.cuda_ops import full_precision
        full_precision()
    # Stage all generated files beside the output so the final rename publishes
    # a complete run. Prepared inputs and the temporary prior are discarded.
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".svr-") as tmp:
        work = Path(tmp)
        try:
            if source_case is None:
                case = work / "native"
                prepare_native_stacks(
                    paths, case, fusion_cfg.get("mm"), reference_grid=reference,
                    rigid_registration=rigid_cfg["enabled"], bias_field=bias_field,
                )
            else:
                if raw:
                    restore_native_sampling(case, raw.resolve(), work / "native")
                    case = work / "native"
                if bias_field:
                    correct_prepared_case_bias(case, work / "corrected")
                    case = work / "corrected"
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        manifest = json.loads((case / "manifest.json").read_text())
        axes = []
        for stack in manifest["stacks"]:
            img = nib.load(case / stack["path"])
            axes.append(int(np.argmax(stack["acquisition_spacing"])))
            if not np.allclose(
                nib.affines.voxel_sizes(img.affine),
                stack["acquisition_spacing"],
                rtol=0.01,
            ):
                parser.error(
                    "Inputs must preserve registered native sampling in RAS orientation"
                )
        if (
            sorted(axes) != [0, 1, 2]
            or len({stack["contrast"] for stack in manifest["stacks"]}) != 1
        ):
            parser.error("Expected three orthogonal same-contrast stacks")
        result = work / "result"
        result.mkdir()
        if source_case is None:
            (case / "registration.json").rename(result / "registration.json")
            registration = json.loads((result / "registration.json").read_text())
            sources = {stack["prepared_stack"]: stack["source"] for stack in registration["stacks"]}
        else:
            rigid_cfg["enabled"] = False
            original = raw.resolve() if raw else source_case
            sources = {
                s["path"]: original / (s["path"].replace("_orig", "") if raw else s["path"])
                for s in manifest["stacks"]
            }
        try:
            checked = work / "checked"
            report = stage_acquisitions(case, checked, qc_cfg, {
                "slice_pose": slice_pose_cfg.get("profile_factor", 0.75),
                "fusion": fusion_cfg["thickness"],
                "refinement": refinement_cfg["thickness"],
            }, sources)
            case = checked
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        pose_path = None
        started = perf_counter()
        if slice_pose_cfg["enabled"]:
            pose_path = result / "poses.json"
            estimate_slice_poses(
                SimpleNamespace(case=case, out=pose_path, device=device,
                                report_slice_qc=qc_cfg["enabled"], **slice_pose_cfg)
            )
            print(f"Pose estimation ({device}): {perf_counter() - started:.1f}s", flush=True)
        if qc_cfg["enabled"]:
            if pose_path:
                add_intersection_flags(report, json.loads(pose_path.read_text())["held_out_by_slice"])
            (result / "input_qc.json").write_text(json.dumps(report, indent=2))
            if review_cfg["enabled"]:
                from utils.review import write_input_qc_review

                write_input_qc_review(case, report, result / "input_qc.png")
            print(f"Input QC: {out / 'input_qc.json'}", flush=True)

        cfg.pop("brain_mask", None)
        cfg.pop("case", None)
        cfg.pop("raw", None)
        cfg.update(
            device=device,
            out=str(out),
            native_stacks=[] if source_case else [str(p) for p in paths],
            reference_grid=str(reference) if reference else None,
        )
        if source_case:
            cfg["case"] = str(source_case)
            if raw:
                cfg["raw"] = str(raw.resolve())
        (result / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        if args.qc_only:
            result.rename(out)
            return

        # Refinement can reuse projected stacks when its guide uses the same
        # interpolation as the initializer.
        prior_uses_transport = (
            fusion_cfg["transport"] and fusion_cfg.get("method", "fourier") == "fourier"
        )
        keep_projections = (
            fusion_cfg.get("reuse_projections", True)
            and prior_uses_transport == refinement_cfg.get("guide_transport", True)
            and (refinement_cfg["directional"] > 0 or refinement_cfg.get("coverage_reg", 0) > 0)
        )
        prior_dir = work / "prior"
        prior_path = prior_dir / INITIAL_VOLUME_NAME
        fusion = SimpleNamespace(case=case, out=prior_dir, pose=pose_path, device=device, **fusion_cfg)
        initialized = initialize_volume(
            fusion,
            keep_projections=keep_projections,
            keep_prior=device == "cuda",
        )
        projections, prior_tensor = initialized if device == "cuda" else (initialized, None)
        refine_volume(
            SimpleNamespace(
                case=case,
                out=result,
                output_dtype=output_dtype,
                device=device,
                prior=prior_path,
                pose=pose_path,
                **cfg["refinement"],
            ),
            projections=projections,
            prior_tensor=prior_tensor,
            transport_fusion=fusion if confidence else None,
        )
        del initialized, projections, prior_tensor
        if save_initial:
            initial_output = result / INITIAL_VOLUME_NAME
            # Quantize only the export. Both fit paths use a float32 prior.
            if output_dtype == "float32":
                prior_path.rename(initial_output)
            else:
                save_reconstruction(nib.load(prior_path), initial_output, output_dtype)
        if review_cfg["enabled"]:
            from utils.review import write_review

            # Continuous mode can evaluate the fitted atoms directly between nodes.
            review_source = result / (
                "gaussians.npz" if sampling == "continuous" else RECONSTRUCTION_NAME
            )
            method_cache = {}
            for fraction in review_cfg["fractions"]:
                for detail in ([False, True] if review_cfg["detail"] else [False]):
                    suffix = "_detail" if detail else ""
                    write_review(
                        SimpleNamespace(
                            case=case,
                            case_name=source_case.name if source_case else out.name,
                            methods=[f"Registered fit={review_source}"],
                            pose=pose_path,
                            pose_method=["Registered fit"],
                            fraction=fraction,
                            detail=detail,
                            thickness=refinement_cfg["thickness"],
                            profile=refinement_cfg.get("profile", "gaussian"),
                            device=device,
                            out=result / f"review_{fraction}{suffix}.png",
                        ),
                        method_cache=method_cache,
                    )
        result.rename(out)
    print(f"Reconstruction after input preparation: {perf_counter() - started:.1f}s", flush=True)
    print(f"Reconstruction: {out}", flush=True)


if __name__ == "__main__":
    main()
