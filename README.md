# Gaussian MRI stack reconstruction

Reconstruct an isotropic volume from available anisotropic clinical stacks. The pipeline estimates slice poses, fits native intensities and in-plane edges, and exports a signed Gaussian amplitude lattice and a NIfTI volume.

## Read the code

Start with [reconstruct.py](reconstruct.py). It prepares inputs, calls the three reconstruction stages in order, and writes the review.

1. [Registration](src/registration.py) estimates a rigid pose for each native slice from its intersections with the other stacks.
2. [Fusion](src/fusion.py) projects the stacks onto an isotropic grid and combines them into an initial volume. [Slice transport](src/transport.py) interpolates between adjacent acquired planes for this stage.
3. [Refinement](src/refinement.py) fits the volume to the measured intensities and edges using a slice model. [Continuous Gaussian mode](src/continuous_gaussian.py) integrates the Gaussian atoms directly through the slice profile.

[Input preparation](utils/prepare.py) rigidly aligns the stacks without resampling their native pixels, then defines the output grid. [Visual review](utils/review.py) renders thin sections, predicted slabs, and halfway sections.

## Reconstruct a new case

1. Install the dependencies with `python3 -m pip install -r requirements.txt`.
2. Copy `reconstruction.yaml` and set `native_stacks` to the subject's original axial, coronal, and sagittal T2 NIfTIs. List the stack you want to use as the fixed image first.
3. Run `python3 reconstruct.py --config my_case.yaml --out runs/my_case`. Use a fresh output directory. Paths inside the YAML are relative to the YAML file.

To use the supplied defaults directly, give the inputs on the command line.

```bash
python3 reconstruct.py \
  --native-stacks axial.nii.gz coronal.nii.gz sagittal.nii.gz \
  --out runs/my_case \
  --set fusion.mm=1.0 \
  --set refinement.cg_steps=12 \
  --set 'review.fractions=[0.32, 0.5, 0.68]'
```

`--set KEY=VALUE` accepts YAML values and dotted keys such as `review.enabled=false`. When a key is repeated, its last value wins. Named flags such as `--native-stacks`, `--reference-grid`, `--out`, and `--device` take precedence over `--set` for the same setting. CLI paths are relative to the working directory. The resolved settings are saved in `config_used.yaml`.

With `reference_grid: null`, the output is the axis-aligned RAS bounding grid of all three stack extents at `fusion.mm` spacing. When rigid registration is enabled, the first stack is fixed and rigid registration aligns the other two. With `reference_grid: path/to/isotropic.nii.gz`, the output takes the reference's exact shape and affine. Supply a reference with usable intensities if it will serve as the fixed image for rigid registration.

Four stages have independent switches in the YAML.

- `bias_field.enabled: true` estimates a smooth 3D N4 correction independently for each native stack before alignment. The fit uses an automatic foreground mask and applies the field on the native voxel grid. The review uses the corrected intensities when this step is enabled.
- `rigid_registration.enabled: false` uses the supplied stack affines. Use it for stacks already in a common world frame, including the reference frame if you supply a reference.
- `slice_pose.enabled: false` fits the volume using the stack geometry directly. The `registration` section in older configs maps to `slice_pose`.
- `review.enabled: false` skips the review PNGs.

The solver refines the full output grid. Only native pixel centres within the grid contribute to the fit, and the prior and regularization constrain areas with limited coverage. The full-volume fit can use more memory than a brain-cropped run, especially at fine output spacing.

For a native Hydra manifest, use `--case path/to/subject`. For an existing FOV prepared subject with downsampled stacks, add `--raw path/to/original_subject` to transfer the prepared rigid registration to the native data. Review slice-profile settings for acquisitions with a different thickness-to-spacing ratio.

Before reconstruction, verify that the stacks come from the same subject and T2 contrast, their affines agree with the acquisition geometry, and the target anatomy is covered by the different views. Use the original in-plane samples and the acquisition's slice thickness and centre-to-centre spacing when setting the slab profile. Inspect for clipped anatomy, missing slices, motion and ghosting. Use bias correction on stacks with visible smooth shading, and check the corrected images on a matched intensity window. Fusion and refinement already handle intensity matching across stacks.

### NIfTI input checks

Pass `--qc-only` with your usual input arguments and a fresh output directory to inspect the stacks before reconstruction. The report lists voxel spacings, registered stack angles, header warnings and per-slice flags. With slice poses enabled, it adds held-out cross-view errors and the number of contributing samples and lines. The QC thumbnails show a selection of flagged planes when review is enabled.

Set `input_qc.axial.slice_thickness_mm` (and the equivalent coronal or sagittal key) to supply a stack’s slice profile width. The next source is `SliceThickness` in a JSON file beside the NIfTI. If neither is available, the stage-specific profile factors in the config apply. The NIfTI affine supplies centre spacing. A slice deleted before conversion can be invisible in a regular NIfTI grid.

Slice flags are advisory. To exclude a confirmed bad plane, use an override such as `--set 'input_qc.coronal.exclude_slices=[6, 12]'`. These are zero-based indices in the prepared native stack, as printed in `input_qc.json`. Empty and excluded planes supply no pose or refinement measurements. Fusion uses a tapered, linearly interpolated initializer across gaps. `input_qc.enabled: false` skips the report and thumbnails.

On this cluster the tested resource request was six CPU cores and 48 GB RAM. Run from the repository root.

The default initializer uses local Fourier fusion with slice transport. It reuses the transported projections when building the refinement guide. For a faster fit, set `refinement.cg_steps: 12` and review the halfway sections. Set `fusion.reuse_projections: false` to recompute the projections and reduce memory use.

Set `fusion.transport: false` to initialize with Fourier fusion from cubic stack projections, or `fusion.method: mean` to use a registered coverage-weighted mean. The refinement guide uses transport by default. Setting `refinement.guide_transport: false` also switches the guide to cubic projections, which the solver can reuse from fusion. This faster combination showed stronger bands and irregular contours on a clinical case. See the [initialization and runtime benchmark](docs/SUMMARY.md#initialization-and-runtime-benchmark).

The refinement options `profile`, `sampling`, and `coverage_reg` expose acquisition-model and spatial-support experiments. The supplied settings remain the visually selected defaults. `profile: box` tests a rectangular slice profile. `sampling: quadratic` more closely approximates the continuous Gaussian field between lattice nodes, with a larger sparse system. A positive `coverage_reg` increases smoothing where fewer stack footprints overlap. The tests described in [SUMMARY.md](docs/SUMMARY.md) did not establish a visual gain from these alternatives on the examined cases.

Set `refinement.sampling: continuous` and `refinement.profile: gaussian` to fit the continuous Gaussian amplitudes through the analytic slice profile. The slice model integrates through the native pixel centre along its registered slice axis. It uses the configured FWHM and assumes a point sample in plane. Review sheets render the thin sections and predicted slabs from the fitted amplitudes. The solver skips weights beyond 5.5 standard deviations by default to keep the sparse matrices practical. `refinement.gaussian_cutoff` controls this numerical cutoff.

CPU continuous mode uses more RAM and compiles a small C++ kernel. On a cluster image without a compiler, build it on a compatible login host before submitting:

```bash
c++ -O3 -std=c++11 -shared -fPIC src/gaussian_kernel.cpp -o src/.gaussian_kernel.so
```

```bash
GPU=0 CPU=6 MEM=48G bash cluster/submit.sh svr-mycase reconstruct.py \
  --config my_case.yaml --out runs/my_case
```

### Experimental detail preservation

Both options are off by default. Use either one independently or enable both.

```bash
python3 reconstruct.py --config my_case.yaml --out runs/detail --device cuda \
  --set fusion.confidence_transport=true \
  --set refinement.adaptive_guide=true \
  --set refinement.tensor_strength=0.65
```

**[Confidence-aware transport](src/confidence.py)** requires Fourier fusion with transport enabled. A first Fourier volume supplies the intensity calibration and residuals. The algorithm splits each native plane with a 1.2-pixel Gaussian and proposes replacing only the fine band of the blend with either warped endpoint. Flow consistency, signed gradient agreement and the change in projected squared error on the other stacks determine local weights. The score uses the configured fitting projector and its adjoint. A second Fourier pass fuses the corrected stack projections. This second volume is the saved initializer when requested. With a transported refinement guide, low confidence also reduces the weight of unreliable gradient targets. The two passes cost additional time and memory.

**[Adaptive anatomical guidance](src/anatomy.py)** rotates the native in-plane gradients using each slice pose, backprojects them separately by view and accumulates their local 3D structure tensor. The tensor relaxes spatial and guide penalties across supported boundaries. Tangential smoothing remains strongest. The solver includes mixed derivatives and their contribution to the preconditioner. The tensor is fixed throughout the fit and the robust weights update between PCG solves. Set `refinement.tensor_strength` in [0, 1) to control the maximum relaxation. Zero leaves the original weights unchanged.

Both options change the prior and retain the native measurement loss. Inspect the thin midpoints and consecutive slices for stronger bands, grain or displaced edges. More consistent contrast alone cannot establish recovered anatomy. Keep the two options disabled when reproducing the original baseline.

### CUDA acceleration

Set `device: cuda` or pass `--device cuda` with a CUDA-enabled PyTorch installation. CUDA runs residual slice-pose fitting, inter-slice flow and cubic resampling, Fourier or mean fusion, sparse slab construction, the matched forward and adjoint, native-gradient fitting, preconditioned CG, and Gaussian synthesis. Both linear and quadratic lattice sampling and continuous Gaussian integration use the same objective on CPU and CUDA. Large continuous fits can rebuild sparse blocks on the GPU to bound the amount of cached weights.

Reconstruction uses float32 for the signal and sparse weights, with double precision for the reference geometry, interpolation, and analytic Gaussian calculations. TensorFloat32 is disabled. N4 correction, initial stack registration, input checks, file encoding, and figure layout run on the host.

The default `refinement.preconditioner: legacy` uses the original backprojected weights. For linear and quadratic sampling, `--set refinement.preconditioner=jacobi` uses the diagonal of the weighted normal equations, including the native-gradient term. It can reduce CG iterations and adds work when assembling each diagonal. The objective, CG tolerance, and regularisation are the same. Keep the solver budget and compare residuals and native views when evaluating this option.

```bash
GPU=1 CPU=6 MEM=48G bash cluster/submit.sh svr-mycase-cuda reconstruct.py \
  --config my_case.yaml --device cuda --out runs/my_case_cuda
```

## Outputs

- `reconstruction.nii.gz` is the final reconstructed volume. The supplied config uses `output.dtype: int8` for compact storage. NIfTI slope and intercept map the 256 signed codes back to image intensities. Use a scaling-aware reader such as NiBabel’s `get_fdata()`. Set `output.dtype: float32` to retain full intensity precision. Older configs that omit the setting use float32. The solver and Gaussian coefficients retain their original precision.
- `initial_reconstruction.nii.gz` is the fused volume that initializes refinement. Save it with `output.save_initial: true` or `--set output.save_initial=true`. The saved copy follows `output.dtype`. Refinement uses the float32 initializer in either case.
- `gaussians.npz` contains signed amplitudes, the lattice affine and the Gaussian width in millimetres. The fit solves for nodal intensities and converts them to amplitudes of overlapping fixed-width Gaussians. Centers lie at the lattice coordinates given by the affine. The saved NIfTI clips negative synthesized intensities to zero.
- `registration.json` records the output grid and stack-wise transforms for fresh cases. It records identity transforms if rigid registration is disabled.
- `poses.json` contains the residual slice transforms and held-out intersection discrepancy when slice-pose fitting runs.
- `review_*.png` compares source slices with thin sections and predicted slabs when review is enabled. Detail sheets also show a section half a slice interval away.
- `config_used.yaml` records the run settings.

See [SUMMARY.md](docs/SUMMARY.md) for the original FOV cohort and [CALIBRATION.md](docs/CALIBRATION.md) for the meningioma and Nigerian case comparisons and a protocol for assigning settings to another acquisition. Data, patient images and historical experiments are excluded from Git.
