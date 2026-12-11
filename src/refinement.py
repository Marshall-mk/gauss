"""Slab-consistent reconstruction with slice calibration and edge-preserving regularization.

Native samples stay in their own planes. The sparse integration matrix and its
transpose are a matched forward and adjoint pair. Continuous mode fits Gaussian
amplitudes using nodal values as a change of basis.
"""

import itertools
import json
import os
from time import perf_counter
import numpy as np
import nibabel as nib
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.linalg import LinearOperator, cg
from . import continuous_gaussian
from .fusion import RECONSTRUCTION_NAME, project_stack, save_lattice, save_reconstruction
from utils.acquisition import slice_profile_factor, usable_slices


def projector(vox, transform, axis, shape, thickness, profile="gaussian",
              sampling="linear"):
    """Build a sparse map from grid values to measurements in one native slab.

    Each row is one native pixel. Nine samples along the thick axis approximate
    the slice profile. Thickness is the FWHM or box width in native slice intervals.
    """
    centre = nib.affines.apply_affine(transform, vox).astype("f")
    offsets = np.linspace(-1.15, 1.15, 9) * thickness
    if profile == "gaussian":
        weights = np.exp(-0.5 * (offsets * 2.35482 / thickness) ** 2)
    elif profile == "box":
        offsets = np.linspace(-0.5, 0.5, 9) * thickness
        weights = np.ones_like(offsets)
    else:
        raise ValueError(f"Unknown slice profile: {profile}")
    chunks = []
    stride = np.array([shape[1] * shape[2], shape[2], 1], dtype=np.int32)
    for start in range(0, len(vox), 32768):
        p = centre[start : start + 32768]
        cols, vals = [], []
        for off, w in zip(offsets, weights / weights.sum()):
            ijk = p + (off * transform[:3, axis]).astype("f")
            if sampling == "linear":
                base = np.floor(ijk).astype("i")
                frac = ijk - base
                neighbours = (0, 1)
                basis = [1 - frac, frac]
            elif sampling == "quadratic":
                base = np.rint(ijk).astype("i")
                frac = ijk - base
                neighbours = (-1, 0, 1)
                basis = [frac * (frac - 1) / 2,
                         1 - frac * frac,
                         frac * (frac + 1) / 2]
            else:
                raise ValueError(f"Unknown lattice sampling: {sampling}")
            for bit in itertools.product(range(len(neighbours)), repeat=3):
                shift = np.array([neighbours[b] for b in bit])
                addr = (base + shift).clip(0, np.array(shape) - 1)
                cols.append((addr @ stride).astype("i"))
                vals.append(
                    (w * np.prod([basis[b][np.arange(len(p)), d]
                                  for d, b in enumerate(bit)], axis=0)).astype("f")
                )
        ptr = np.arange(len(p) + 1, dtype="i") * len(cols)
        mat = csr_matrix(
            (np.stack(vals, 1).ravel(), np.stack(cols, 1).ravel(), ptr),
            shape=(len(p), np.prod(shape)),
        )
        mat.sum_duplicates()
        mat.eliminate_zeros()
        chunks.append(mat)
    return vstack(chunks, format="csr")


def refine_volume(settings, *, projections=None):
    """Fit the volume to native pixels and edges, then export the result."""
    started = perf_counter()
    prior_img = nib.load(settings.prior)
    init = prior_img.get_fdata(dtype=np.float32)
    manifest = json.loads((settings.case / "manifest.json").read_text())
    shape = init.shape
    aff = prior_img.affine
    outer_face = np.array(shape) - 0.5
    sampling = getattr(settings, "sampling", "linear")
    profile = getattr(settings, "profile", "gaussian")
    exact = sampling == "continuous"
    if exact:
        if profile != "gaussian":
            raise ValueError("Continuous sampling requires a Gaussian slice profile")
        cutoff = float(getattr(settings, "gaussian_cutoff", continuous_gaussian.CUTOFF))
        if not np.isfinite(cutoff) or cutoff < 4:
            raise ValueError("gaussian_cutoff must be finite and at least 4")
        workers = max(1, int(os.environ.get("GAUSS_SVR_THREADS", "4")))
        spacing = nib.affines.voxel_sizes(aff)
        if not np.allclose(aff[:3, :3].T @ aff[:3, :3],
                           np.eye(3) * spacing[0]**2, rtol=1e-5, atol=1e-5):
            raise ValueError("Continuous sampling requires an isotropic, orthogonal lattice")
        sigma_mm = continuous_gaussian.SIGMA_VOX * float(spacing[0])
        to_amplitude = continuous_gaussian.NodalToAmplitude(shape)
        prior_amps = to_amplitude(init)
    matrices, targets, prior_predictions = [], [], []
    pairs = []
    detail_weight = getattr(settings, "detail_weight", 0.0)
    poses = json.loads(settings.pose.read_text())["transforms"] if settings.pose else {}
    for st in manifest["stacks"]:
        img = nib.load(settings.case / st["path"])
        data = img.get_fdata(dtype=np.float32)
        transform = np.linalg.solve(aff, img.affine)
        axis = np.argmax(nib.affines.voxel_sizes(img.affine))
        in_plane = tuple(d for d in range(3) if d != axis)
        present = usable_slices(data, axis, st.get("usable_slices"))
        thickness = slice_profile_factor(st, settings.thickness)
        pixels = np.indices(tuple(data.shape[d] for d in in_plane), dtype=np.int32)
        pixels = pixels.reshape(2, -1).T
        slice_maps = (np.linalg.inv(aff) @ np.asarray(poses[st["path"]]) @ img.affine
                      if poses else np.broadcast_to(transform, (img.shape[axis], 4, 4)))
        rows, selected = [], []
        for k in present:
            m = slice_maps[k]
            vox = np.insert(pixels, axis, k, axis=1)
            points = nib.affines.apply_affine(m, vox)
            # Keep native pixel centres inside the output grid, including its
            # outermost voxels. The projector handles the finite grid boundary.
            keep = ((points >= -0.5) & (points <= outer_face)).all(1)
            if not np.any(keep):
                continue
            vox = vox[keep]
            if exact:
                precision, scale = continuous_gaussian.slab_geometry(
                    aff, aff @ m, axis, thickness, sigma_mm
                )
                block = continuous_gaussian.projector(points[keep], shape, precision, scale, cutoff)
            else:
                block = projector(vox, m, axis, shape, thickness, profile, sampling)
            rows.append(block)
            selected.append(vox)
        if not selected:
            print(f"{st['path']}: no native pixel centres in the output grid", flush=True)
            continue
        vox = np.concatenate(selected)
        values = data[tuple(vox.T)]
        if exact:
            expected = np.concatenate([block @ prior_amps.ravel() for block in rows])
            prior_predictions.append(expected)
            matrices.extend(rows)
            weights_count = sum(block.nnz for block in rows)
        else:
            block = vstack(rows, format="csr") if len(rows) > 1 else rows[0]
            expected = block @ init.ravel()
            matrices.append(block)
            weights_count = block.nnz
        del rows
        valid = (expected > 0.08) & (values > 0)
        if valid.any():
            values *= np.median(expected[valid] / values[valid])
        calibrated = values.copy()
        # Correct long-wavelength receive-field mismatch per acquired slice.
        # Fit native / predicted only where both show signal, using low-pass
        # least squares and shrinking poorly supported estimates to unity.
        for k in np.unique(vox[:, axis]):
            ids = np.where(vox[:, axis] == k)[0]
            xy = np.delete(vox[ids], axis, 1).T
            ij = tuple(xy)
            dims = np.delete(data.shape, axis)
            y = np.zeros(dims, "f")
            x = np.zeros(dims, "f")
            y[ij], x[ij] = values[ids], expected[ids]
            w = (x > 0.06) & (y > 0.03)
            denom = gaussian_filter(y * y * w, 13)
            gain = (gaussian_filter(x * y * w, 13) + 0.003) / (denom + 0.003)
            calibrated[ids] *= gain[ij].clip(0.65, 1.55)
        if detail_weight:
            # Row IDs refer to native pixels. Build links only between acquired
            # neighbours in one slice, including at irregular grid boundaries.
            ids = np.full(data.shape, -1, np.int32)
            ids[tuple(vox.T)] = np.arange(len(vox)) + sum(map(len, targets))
            for d in range(3):
                if d == axis:
                    continue
                left, right = [slice(None)] * 3, [slice(None)] * 3
                left[d], right[d] = slice(None, -1), slice(1, None)
                u, v = ids[tuple(left)], ids[tuple(right)]
                valid_pair = (u >= 0) & (v >= 0)
                pairs.append((u[valid_pair], v[valid_pair]))
        targets.append(calibrated)
        print(st["path"], len(vox), "samples", weights_count, "weights", flush=True)
    if not targets:
        raise ValueError("No usable native measurements in the output grid")
    if exact:
        operator = continuous_gaussian.SlabOperator(matrices, init.size, workers)
        forward_weights, adjoint_weights = operator.forward, operator.adjoint

        def forward(vec):
            delta = to_amplitude(vec.reshape(shape)).ravel()
            return forward_weights(delta)

        def adjoint(values):
            return to_amplitude(adjoint_weights(values).reshape(shape)).ravel()
    else:
        A = vstack(matrices, format="csr")
        AT = A.T.tocsr()
        forward = A.dot
        adjoint = adjoint_weights = AT.dot
    del matrices
    y = np.concatenate(targets)
    # In continuous mode solve for a correction around the full initial field.
    # The change of variables leaves regularization in intensity units.
    measured_delta = y - np.concatenate(prior_predictions) if exact else y
    del prior_predictions
    assembled = perf_counter()
    x = init.copy()
    edges = []
    for axis in range(3):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[axis] = slice(None, -1)
        hi[axis] = slice(1, None)
        edges.append((tuple(lo), tuple(hi)))
    # The guide encourages measured in-plane edges on the shared grid. The
    # pixel and gradient residuals below still compare against native slices.
    guide_weights = [np.zeros_like(x[lo]) for lo, hi in edges]
    guide_rhs = np.zeros_like(x)
    coverage = np.zeros(shape, np.float32)
    guide_transport = getattr(settings, "guide_transport", True)
    can_reuse = (
        projections is not None
        and projections.transport == guide_transport
        and projections.shape == shape
        and np.allclose(projections.affine, aff, rtol=1e-7, atol=5e-5)
        and all(st["path"] in projections.stacks for st in manifest["stacks"])
    )
    if settings.directional > 0 or getattr(settings, "coverage_reg", 0):
        if can_reuse:
            print(f"Refinement guide: reused stack projections (transport={guide_transport})",
                  flush=True)
        for st in manifest["stacks"]:
            img = nib.load(settings.case / st["path"])
            if can_reuse:
                obs, cover = projections.stacks[st["path"]]
            else:
                obs, cover = project_stack(
                    img, shape, aff, transport=guide_transport, poses=poses.get(st["path"]),
                    accepted_slices=st.get("usable_slices"),
                )
            coverage += np.clip(cover, 0, 1)
            if settings.directional <= 0:
                continue
            overlap = (cover > 0.9) & (init > 0.08) & (obs > 0.03)
            if not np.any(overlap):
                continue
            gain = np.median(init[overlap] / obs[overlap])
            obs = obs * gain
            # The through-plane derivative of an interpolated stack is poorly
            # determined. Use derivatives only along nearly in-plane grid axes.
            normal = np.linalg.solve(
                aff[:3, :3], img.affine[:3, np.argmax(st["acquisition_spacing"])]
            )
            normal /= np.linalg.norm(normal)
            for ax, (lo, hi) in enumerate(edges):
                reliability = max(0.0, 1.0 - 4 * abs(normal[ax]))
                w = settings.directional * reliability * np.minimum(cover[lo], cover[hi])
                g = w * (obs[hi] - obs[lo])
                guide_weights[ax] += w
                guide_rhs[hi] += g
                guide_rhs[lo] -= g
    guided = perf_counter()
    # Recompute robust weights from the current fit, then solve the resulting
    # weighted least-squares problem with conjugate gradients.
    for iteration in range(settings.irls_steps):
        offset = init.ravel() if exact else 0.0
        residual = forward(x.ravel() - offset) - measured_delta
        weight = np.minimum(1.0, 0.075 / np.maximum(abs(residual), 1e-6))
        edgeweights = [
            settings.reg / np.sqrt(1 + ((x[hi] - x[lo]) / 0.045) ** 2) for lo, hi in edges
        ]
        coverage_reg = getattr(settings, "coverage_reg", 0)
        if coverage_reg:
            # Suppress unsupported oscillations; relax smoothing where all three
            # independent orientations observe the same tissue.
            strength = 1 + coverage_reg * (2 - coverage)
            edgeweights = [
                w * 0.5 * (strength[lo] + strength[hi])
                for w, (lo, hi) in zip(edgeweights, edges)
            ]
        edgeweights = [w + gw for w, gw in zip(edgeweights, guide_weights)]
        anchor = settings.anchor
        diag = adjoint_weights(weight).reshape(shape) + anchor
        for (lo, hi), w in zip(edges, edgeweights):
            diag[lo] += w
            diag[hi] += w

        # Robust measured gradient fidelity. Backproject with the same slab
        # operator used to predict each native pixel.
        links = [
            (
                u,
                v,
                detail_weight
                * np.minimum(
                    1.0, 0.06 / np.maximum(np.abs(residual[v] - residual[u]), 1e-6)
                ),
            )
            for u, v in pairs
        ]

        def measurement_normal(pred):
            result = weight * pred
            for u, v, w in links:
                d = w * (pred[v] - pred[u])
                result[v] += d
                result[u] -= d
            return result

        def normal(vec):
            arr = vec.reshape(shape)
            out = adjoint(measurement_normal(forward(vec))).reshape(shape) + anchor * arr
            for (lo, hi), w in zip(edges, edgeweights):
                d = w * (arr[hi] - arr[lo])
                out[hi] += d
                out[lo] -= d
            return out.ravel()

        op = LinearOperator((x.size, x.size), matvec=normal, dtype="f")
        pre = LinearOperator(op.shape, matvec=lambda v: v / diag.ravel(), dtype="f")
        rhs = adjoint(measurement_normal(measured_delta))
        if exact:
            for (lo, hi), w in zip(edges, edgeweights):
                d = w * (init[hi] - init[lo])
                rhs.reshape(shape)[hi] -= d
                rhs.reshape(shape)[lo] += d
        else:
            rhs += anchor * init.ravel()
        rhs += guide_rhs.ravel()
        steps = 0

        def count_step(_):
            nonlocal steps
            steps += 1

        solution, info = cg(op, rhs, x0=x.ravel() - offset, M=pre,
                            rtol=0.0001, maxiter=settings.cg_steps, callback=count_step)
        x = solution + offset
        x = x.reshape(shape)
        print(
            "IRLS",
            iteration,
            "relative residual",
            np.linalg.norm(normal(solution) - rhs) / max(np.linalg.norm(rhs), 1e-12),
            "CG steps",
            steps,
            flush=True,
        )
    solved = perf_counter()
    print(f"Refinement stages: operator {assembled - started:.1f}s, "
          f"guide {guided - assembled:.1f}s, solve {solved - guided:.1f}s", flush=True)
    if exact:
        operator.close()
        prior_amps += to_amplitude(x - init)
        settings.out.mkdir(parents=True, exist_ok=True)
        save_reconstruction(
            nib.Nifti1Image(continuous_gaussian.nodal_values(prior_amps).clip(0), prior_img.affine),
            settings.out / RECONSTRUCTION_NAME, getattr(settings, "output_dtype", "float32"),
        )
        np.savez_compressed(
            settings.out / "gaussians.npz", amplitude=prior_amps, affine=prior_img.affine,
            sigma_mm=sigma_mm, normalization=continuous_gaussian.NORMALIZATION,
            gaussian_cutoff=cutoff, field="continuous",
        )
        return
    save_lattice(x, aff, settings.out, getattr(settings, "output_dtype", "float32"))
