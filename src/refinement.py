"""Slab-consistent reconstruction with slice calibration and edge-preserving regularization.

Native samples stay in their own planes. The sparse integration matrix and its
transpose are a matched forward and adjoint pair. Continuous mode fits Gaussian
amplitudes using nodal values as a change of basis.
"""

import itertools
import json
import os
from time import perf_counter
from functools import partial
import numpy as np
import nibabel as nib
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.linalg import LinearOperator, cg
from . import anatomy, continuous_gaussian
from .fusion import RECONSTRUCTION_NAME, project_stack, save_lattice, save_reconstruction
from utils.acquisition import slice_profile_factor, usable_slices


def profile_samples(thickness, profile):
    """Nine samples of the prescribed Gaussian or box profile."""
    offsets = np.linspace(-1.15, 1.15, 9) * thickness
    if profile == "gaussian":
        weights = np.exp(-0.5 * (offsets * 2.35482 / thickness) ** 2)
    elif profile == "box":
        offsets = np.linspace(-0.5, 0.5, 9) * thickness
        weights = np.ones_like(offsets)
    else:
        raise ValueError(f"Unknown slice profile: {profile}")
    return offsets, weights / weights.sum()


def projector(vox, transform, axis, shape, thickness, profile="gaussian",
              sampling="linear"):
    """Build a sparse map from grid values to measurements in one native slab."""
    centre = nib.affines.apply_affine(transform, vox).astype("f")
    offsets, weights = profile_samples(thickness, profile)
    chunks = []
    stride = np.array([shape[1] * shape[2], shape[2], 1], dtype=np.int32)
    for start in range(0, len(vox), 32768):
        p = centre[start : start + 32768]
        cols, vals = [], []
        for off, w in zip(offsets, weights):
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


def refine_volume(settings, *, projections=None, prior_tensor=None, transport_fusion=None):
    """Fit the volume to native pixels and edges, then export the result.

    With transport_fusion, the supplied prior is the pilot. Once the physical
    operator exists, score the detail proposals and replace the temporary prior
    with the second Fourier result before PCG.
    """
    started = perf_counter()
    prior_img = nib.load(settings.prior)
    device = getattr(settings, "device", "cpu")
    cuda = device != "cpu"
    if cuda:
        import torch
        from . import cuda_ops, cuda_projector
        cuda_ops.full_precision()
        xp = torch
        def as_tensor(array):
            return torch.as_tensor(array, device=device)
        init = prior_tensor if prior_tensor is not None else as_tensor(prior_img.get_fdata(dtype=np.float32))
        blur = cuda_ops.gaussian_filter
        def median(values):
            return cuda_ops.percentile(values, 50).to(values.dtype)
        def zeros(shape):
            return torch.zeros(tuple(shape), dtype=torch.float32, device=device)
    else:
        xp = np
        init = prior_img.get_fdata(dtype=np.float32)
        blur = gaussian_filter
        median = np.median
        def zeros(shape):
            return np.zeros(shape, "f")
    manifest = json.loads((settings.case / "manifest.json").read_text())
    shape = init.shape
    aff = prior_img.affine
    outer_face = np.array(shape) - 0.5
    sampling = getattr(settings, "sampling", "linear")
    profile = getattr(settings, "profile", "gaussian")
    exact = sampling == "continuous"
    preconditioner = getattr(settings, "preconditioner", "legacy")
    if preconditioner not in ("legacy", "jacobi") or (exact and preconditioner == "jacobi"):
        raise ValueError("Use legacy or lattice Jacobi preconditioning; continuous fitting uses legacy")
    if cuda:
        operator = cuda_projector.ChunkedSlabs(init.numel(), device, streaming=exact)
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
        if cuda:
            to_amplitude = cuda_projector.NodalToAmplitude(shape, device)
        else:
            to_amplitude = continuous_gaussian.NodalToAmplitude(shape)
        prior_amps = to_amplitude(init)
    matrices, targets, prior_predictions = [], [], []
    adaptive = getattr(settings, "adaptive_guide", False)
    strength = getattr(settings, "tensor_strength", 0.65)
    if adaptive and not 0 <= strength < 1:
        raise ValueError("tensor_strength must be between 0 inclusive and 1 exclusive")
    pairs, gradients, regions = [], [], {}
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
        if cuda:
            axes = [torch.arange(data.shape[d], dtype=torch.int32, device=device) for d in in_plane]
            pixels = torch.stack(torch.meshgrid(*axes, indexing="ij")).reshape(2, -1).T
            data = as_tensor(data)
        else:
            pixels = np.indices(tuple(data.shape[d] for d in in_plane), dtype=np.int32)
            pixels = pixels.reshape(2, -1).T
        slice_maps = (np.linalg.inv(aff) @ np.asarray(poses[st["path"]]) @ img.affine
                      if poses else np.broadcast_to(transform, (img.shape[axis], 4, 4)).copy())
        rows, selected, gpu_predictions = [], [], []
        spans = []
        weights_count = 0
        pending_weights = 0
        if cuda:
            limits = as_tensor(outer_face)
            if not exact:
                positions, profile_weights = profile_samples(thickness, profile)
        for k in present:
            m = slice_maps[k]
            if cuda:
                vox = torch.cat((pixels[:, :axis], torch.full_like(pixels[:, :1], int(k)),
                                 pixels[:, axis:]), dim=1)
                affine_gpu = as_tensor(m)
                points = vox.double() @ affine_gpu[:3,:3].T + affine_gpu[:3,3]
            else:
                vox = np.insert(pixels, axis, k, axis=1)
                points = nib.affines.apply_affine(m, vox)
                limits = outer_face
            # Keep native pixel centres inside the output grid, including its
            # outermost voxels. The projector handles the finite grid boundary.
            keep = ((points >= -0.5) & (points <= limits)).all(1)
            vox = vox[keep]
            if len(vox) == 0:
                continue
            spans.append(len(vox))
            if exact:
                precision, scale = continuous_gaussian.slab_geometry(
                    aff, aff @ m, axis, thickness, sigma_mm
                )
                if cuda:
                    for centre in points[keep].split(16384):
                        build = partial(cuda_projector.continuous_projector, centre, shape,
                                        precision, scale, cutoff)
                        block = build()
                        gpu_predictions.append(block.mv(prior_amps.ravel()))
                        operator.append(block, build)
                        weights_count += block._nnz()
                        del block
                else:
                    rows.append(continuous_gaussian.projector(
                        points[keep], shape, precision, scale, cutoff))
            elif cuda:
                block = cuda_projector.lattice_projector(
                    points[keep], m, axis, shape, positions, profile_weights, sampling)
                if rows and pending_weights + block._nnz() > 24_000_000:
                    operator.append(cuda_projector.stack_rows(rows))
                    rows.clear()
                    pending_weights = 0
                gpu_predictions.append(block.mv(init.ravel()))
                pending_weights += block._nnz()
                weights_count += block._nnz()
                rows.append(block)
            else:
                rows.append(projector(vox, m, axis, shape, thickness, profile, sampling))
            selected.append(vox)
        if not selected:
            print(f"{st['path']}: no native pixel centres in the output grid", flush=True)
            continue
        vox = xp.concatenate(selected)
        values = data[tuple(vox.T)]
        if cuda:
            expected = torch.cat(gpu_predictions)
            if exact:
                prior_predictions.append(expected)
            elif rows:
                operator.append(cuda_projector.stack_rows(rows))
                del block
        elif exact:
            expected = np.concatenate([block @ prior_amps.ravel() for block in rows])
            matrices.extend(rows)
            weights_count = sum(block.nnz for block in rows)
            prior_predictions.append(expected)
        else:
            block = vstack(rows, format="csr") if len(rows) > 1 else rows[0]
            expected = block @ init.ravel()
            matrices.append(block)
            weights_count = block.nnz
        del rows
        valid = (expected > 0.08) & (values > 0)
        if valid.any():
            values *= median(expected[valid] / values[valid])
        calibrated = values.clone() if cuda else values.copy()
        # Correct long-wavelength receive-field mismatch per acquired slice.
        # Fit native / predicted only where both show signal, using low-pass
        # least squares and shrinking poorly supported estimates to unity.
        first = 0
        dims = tuple(data.shape[d] for d in in_plane)
        for count in spans:
            ids = slice(first, first + count)
            first += count
            xy = vox[ids][:, in_plane].T
            ij = tuple(xy)
            y = zeros(dims)
            x = zeros(dims)
            y[ij], x[ij] = values[ids], expected[ids]
            w = (x > 0.06) & (y > 0.03)
            denom = blur(y * y * w, 13)
            gain = (blur(x * y * w, 13) + 0.003) / (denom + 0.003)
            calibrated[ids] *= gain[ij].clip(0.65, 1.55)
        start_row = sum(map(len, targets))
        regions[st["path"]] = slice(start_row, start_row + len(vox))
        if adaptive:
            # For each posed slice M maps pixel steps to lattice displacements.
            # M (M.T M)^-1 lifts the two pixel derivatives to the lattice.
            basis = slice_maps[:, :3, :][:, :, in_plane]
            dual = basis @ np.linalg.inv(basis.transpose(0, 2, 1) @ basis)
            if cuda:
                dual = as_tensor(dual.astype("f"))
            else:
                dual = dual.astype("f")
            directions, local_pairs = [], []
        if detail_weight or adaptive:
            # Row IDs refer to native pixels. Build links only between acquired
            # neighbours in one slice, including at irregular grid boundaries.
            if cuda:
                ids = torch.full(data.shape, -1, dtype=torch.int32, device=device)
                ids[tuple(vox.T)] = torch.arange(len(vox), device=device, dtype=torch.int32) + sum(map(len, targets))
            else:
                ids = np.full(data.shape, -1, np.int32)
                ids[tuple(vox.T)] = np.arange(len(vox)) + sum(map(len, targets))
            for d in range(3):
                if d == axis:
                    continue
                left, right = [slice(None)] * 3, [slice(None)] * 3
                left[d], right[d] = slice(None, -1), slice(1, None)
                u, v = ids[tuple(left)], ids[tuple(right)]
                valid_pair = (u >= 0) & (v >= 0)
                u, v = u[valid_pair], v[valid_pair]
                if detail_weight:
                    pairs.append((u, v))
                if adaptive:
                    local_pairs.append((u - start_row, v - start_row))
                    directions.append(dual[vox[:, axis], :, in_plane.index(d)])
        if adaptive:
            gradients.append(anatomy.native_gradients(calibrated, local_pairs, directions))
            del directions, local_pairs
        targets.append(calibrated)
        print(st["path"], len(vox), "samples", weights_count, "weights", flush=True)
    if not targets:
        raise ValueError("No usable native measurements in the output grid")
    if exact:
        if not cuda:
            operator = continuous_gaussian.SlabOperator(matrices, init.size, workers)
        elif operator.streamed:
            print(f"CUDA streamed Gaussian slabs: {operator.streamed} of {len(operator.blocks)}", flush=True)
        forward_weights, adjoint_weights = operator.forward, operator.adjoint

        def forward(vec):
            delta = to_amplitude(vec.reshape(shape)).ravel()
            return forward_weights(delta)

        def adjoint(values):
            return to_amplitude(adjoint_weights(values).reshape(shape)).ravel()
    elif cuda:
        forward, adjoint = operator.forward, operator.adjoint
        adjoint_weights = adjoint
    else:
        A = vstack(matrices, format="csr")
        AT = A.T.tocsr()
        forward = A.dot
        adjoint = adjoint_weights = AT.dot
    del matrices
    y = xp.concatenate(targets)
    # In continuous mode solve for a correction around the full initial field.
    # The change of variables leaves regularization in intensity units.
    measured_delta = y - xp.concatenate(prior_predictions) if exact else y
    del prior_predictions
    confidence = {}
    if cuda:
        cuda_ops.synchronize(device)
    built = perf_counter()
    if transport_fusion is not None:
        from .confidence import update_transport
        from .fusion import initialize_volume
        # Freeze calibration at the common Fourier pilot for paired comparisons.
        # The correction proposals are tested in the actual measurement space.
        residual = measured_delta if exact else y - forward(init.ravel())
        projections, confidence = update_transport(
            transport_fusion, manifest, poses, projections, init, aff,
            regions, residual, forward, adjoint, blur, median)
        _, init = initialize_volume(transport_fusion, keep_prior=True, source=projections)
        if exact:
            prior_amps = to_amplitude(init)
            measured_delta = y - forward_weights(prior_amps.ravel())
        del residual
    if cuda:
        cuda_ops.synchronize(device)
    assembled = perf_counter()
    if transport_fusion is not None:
        print(f"Confidence transport and second fusion: {assembled - built:.1f}s", flush=True)
    x = init.clone() if cuda else init.copy()
    edges = []
    for axis in range(3):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[axis] = slice(None, -1)
        hi[axis] = slice(1, None)
        edges.append((tuple(lo), tuple(hi)))
    # The guide encourages measured in-plane edges on the shared grid. The
    # pixel and gradient residuals below still compare against native slices.
    tensor = None
    if adaptive:
        fields = [xp.concatenate(axis) for axis in zip(*gradients)]
        tensor = anatomy.measured_tensor(fields, regions.values(), adjoint, blur, shape)
        del fields, gradients
    guide_weights = [xp.zeros_like(x[lo]) for lo, hi in edges]
    guide_rhs = xp.zeros_like(x)
    coverage = zeros(shape)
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
                    img, shape, aff, transport=guide_transport, poses=poses.get(st["path"]), device=device,
                    accepted_slices=st.get("usable_slices"), keep_device=True,
                )
            if cuda and not isinstance(obs, torch.Tensor):
                obs, cover = as_tensor(obs), as_tensor(cover)
            coverage += cover.clip(0, 1)
            if settings.directional <= 0:
                continue
            overlap = (cover > 0.9) & (init > 0.08) & (obs > 0.03)
            if not overlap.any():
                continue
            gain = median(init[overlap] / obs[overlap])
            obs = obs * gain
            # The through-plane derivative of an interpolated stack is poorly
            # determined. Use derivatives only along nearly in-plane grid axes.
            normal = np.linalg.solve(
                aff[:3, :3], img.affine[:3, np.argmax(st["acquisition_spacing"])]
            )
            normal /= np.linalg.norm(normal)
            for ax, (lo, hi) in enumerate(edges):
                reliability = max(0.0, 1.0 - 4 * abs(normal[ax]))
                w = settings.directional * reliability * xp.minimum(cover[lo], cover[hi])
                if adaptive:
                    # Relax the pull to transported edges along measured normals.
                    # Retain tangent constraints and the full flat-region penalty.
                    normal_energy = tensor[ax, ax]
                    w *= 1 - 0.5 * strength * (normal_energy[lo] + normal_energy[hi])
                if guide_transport and st["path"] in confidence:
                    trust = confidence[st["path"]]
                    w *= xp.minimum(trust[lo], trust[hi])
                    del trust
                g = w * (obs[hi] - obs[lo])
                guide_weights[ax] += w
                guide_rhs[hi] += g
                guide_rhs[lo] -= g
    # Only the assembled guide and tensor enter PCG. Drop the per-stack
    # confidence volumes and corrected observations before allocating vectors.
    del confidence, projections
    if cuda:
        cuda_ops.synchronize(device)
    guided = perf_counter()
    # Recompute robust weights from the current fit, then solve the resulting
    # weighted least-squares problem with conjugate gradients.
    for iteration in range(settings.irls_steps):
        offset = init.ravel() if exact else 0.0
        residual = forward(x.ravel() - offset) - measured_delta
        weight = (0.075 / abs(residual).clip(1e-6, None)).clip(None, 1.0)
        edgeweights = [
            settings.reg / xp.sqrt(1 + ((x[hi] - x[lo]) / 0.045) ** 2) for lo, hi in edges
        ]
        coverage_reg = getattr(settings, "coverage_reg", 0)
        if coverage_reg:
            # Suppress unsupported oscillations; relax smoothing where all three
            # independent orientations observe the same tissue.
            coverage_strength = 1 + coverage_reg * (2 - coverage)
            if adaptive and coverage_reg > 1 and (coverage_strength < 0).any():
                raise ValueError("coverage_reg produces negative spatial weights for the tensor")
            edgeweights = [
                w * 0.5 * (coverage_strength[lo] + coverage_strength[hi])
                for w, (lo, hi) in zip(edgeweights, edges)
            ]
        cross = (anatomy.tensor_penalty(edgeweights, tensor, strength, edges, xp.sqrt)
                 if adaptive else [])
        edgeweights = [w + gw for w, gw in zip(edgeweights, guide_weights)]
        anchor = settings.anchor
        # Robust measured gradient fidelity. Backproject with the same slab
        # operator used to predict each native pixel.
        links = [
            (
                u,
                v,
                detail_weight
                * (0.06 / abs(residual[v] - residual[u]).clip(1e-6, None)).clip(None, 1.0),
            )
            for u, v in pairs
        ]

        if preconditioner == "jacobi":
            from .preconditioner import scipy_diagonal
            measurement_diagonal = (operator.diagonal(weight, links, sampling) if cuda
                                    else scipy_diagonal(A, weight, links))
        else:
            measurement_diagonal = adjoint_weights(weight)
        diag = measurement_diagonal.reshape(shape) + anchor
        for (lo, hi), w in zip(edges, edgeweights):
            diag[lo] += w
            diag[hi] += w

        # Each pair of forward differences shares exactly its lower node.
        for origin, _, _, w in cross:
            diag[origin] += 2 * w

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
            anatomy.add_cross_terms(out, arr, cross)
            return out.ravel()

        rhs = adjoint(measurement_normal(measured_delta))
        if exact:
            for (lo, hi), w in zip(edges, edgeweights):
                d = w * (init[hi] - init[lo])
                rhs.reshape(shape)[hi] -= d
                rhs.reshape(shape)[lo] += d
            anatomy.add_cross_terms(rhs.reshape(shape), init, cross, sign=-1)
        else:
            rhs += anchor * init.ravel()
        rhs += guide_rhs.ravel()
        steps = 0

        def count_step(_):
            nonlocal steps
            steps += 1

        if cuda:
            solution, steps = cuda_ops.pcg(normal, rhs, x.ravel() - offset, diag.ravel(),
                                          rtol=0.0001, maxiter=settings.cg_steps)
            norm = torch.linalg.vector_norm
        else:
            op = LinearOperator((x.size, x.size), matvec=normal, dtype="f")
            pre = LinearOperator(op.shape, matvec=lambda v: v / diag.ravel(), dtype="f")
            solution, _ = cg(op, rhs, x0=x.ravel() - offset, M=pre,
                             rtol=0.0001, maxiter=settings.cg_steps, callback=count_step)
            norm = np.linalg.norm
        x = solution + offset
        x = x.reshape(shape)
        print(
            "IRLS",
            iteration,
            "relative residual",
            float(norm(normal(solution) - rhs)) / max(float(norm(rhs)), 1e-12),
            "CG steps",
            steps,
            flush=True,
        )
        # Avoid retaining two consecutive sets of stencil weights.
        del cross, edgeweights, links, measurement_diagonal, diag, rhs, solution
    if cuda:
        cuda_ops.synchronize(device)
    solved = perf_counter()
    print(f"Refinement stages ({device}, {preconditioner}): operator {built - started:.1f}s, "
          f"guide {guided - assembled:.1f}s, solve {solved - guided:.1f}s", flush=True)
    if exact:
        if not cuda:
            operator.close()
        prior_amps += to_amplitude(x - init)
        if cuda:
            reconstructed = cuda_projector.nodal_values(prior_amps).clip(0, None).cpu().numpy()
            prior_amps = prior_amps.cpu().numpy()
        else:
            reconstructed = continuous_gaussian.nodal_values(prior_amps).clip(0)
        settings.out.mkdir(parents=True, exist_ok=True)
        save_reconstruction(
            nib.Nifti1Image(reconstructed, prior_img.affine),
            settings.out / RECONSTRUCTION_NAME, getattr(settings, "output_dtype", "float32"),
        )
        np.savez_compressed(
            settings.out / "gaussians.npz", amplitude=prior_amps, affine=prior_img.affine,
            sigma_mm=sigma_mm, normalization=continuous_gaussian.NORMALIZATION,
            gaussian_cutoff=cutoff, field="continuous",
        )
        return
    save_lattice(x, aff, settings.out, getattr(settings, "output_dtype", "float32"))
