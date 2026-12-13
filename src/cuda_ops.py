"""Numerical primitives shared by the CUDA reconstruction stages."""

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import spline_filter1d


def full_precision():
    """Keep FP32 CUDA operations in IEEE precision, including convolutions."""
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
    else:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False


def percentile(values, q):
    """Linear-interpolated percentile without torch.quantile's input-size cap."""
    rank = (values.numel() - 1) * (q / 100)
    lo, hi = int(rank), int(np.ceil(rank))
    values = values.reshape(-1)
    a = values.kthvalue(lo + 1).values.double()
    if lo == hi:
        return a
    b = values.kthvalue(hi + 1).values.double()
    fraction = rank - lo
    # Match NumPy's choice of endpoint when interpolating.
    return a + (b - a) * fraction if fraction < .5 else b - (b - a) * (1 - fraction)


def gaussian_filter(data, sigmas, *, mode="reflect", radius=None):
    """Separable ndimage Gaussian filter with the same radius and boundaries."""
    if np.isscalar(sigmas):
        sigmas = (sigmas,) * data.ndim
    for axis, sigma in enumerate(sigmas):
        if sigma <= 1e-15:
            continue
        width = int(4 * sigma + .5) if radius is None else radius
        if width == 0:
            continue
        positions = np.arange(-width, width + 1, dtype=np.float64)
        kernel = np.exp(-.5 / float(sigma)**2 * positions**2)
        kernel /= kernel.sum()
        kernel = torch.as_tensor(kernel, device=data.device).reshape(1, 1, -1)
        lines = data.movedim(axis, -1)
        n = lines.shape[-1]
        shape = lines.shape
        lines = lines.reshape(-1, n)
        address = torch.arange(-width, n + width, device=data.device)
        if mode == "reflect":
            address = address % (2 * n)
            address = torch.minimum(address, 2 * n - 1 - address)
        elif mode == "wrap":
            address %= n
        elif mode != "constant":
            raise ValueError(f"Unknown Gaussian boundary mode {mode}")
        result = torch.empty_like(lines)
        for start in range(0, len(lines), 8192):
            section = slice(start, start + 8192)
            values = lines[section].double()
            if mode == "constant":
                values = F.pad(values, (width, width))
            else:
                values = values[:, address]
            result[section] = F.conv1d(values[:, None], kernel)[:, 0]
        data = result.reshape(shape).movedim(-1, axis)
    return data


@lru_cache(maxsize=24)
def spline_basis(size, device, mode):
    # Precompute the boundary-conditioned 1D linear map. Applying it to signal
    # columns on the GPU uses the same cubic coefficient transform as ndimage.
    basis = spline_filter1d(np.eye(size), axis=0, order=3, mode=mode)
    return torch.as_tensor(basis, device=device)


def spline_coefficients(data, dtype, mode="nearest"):
    """Apply the separable ndimage cubic prefilter, rounding after each axis."""
    for axis, size in enumerate(data.shape):
        leading = data.movedim(axis, -1)
        lines = leading.reshape(-1, size)
        basis = spline_basis(size, data.device, mode)
        out = torch.empty(lines.shape, device=data.device, dtype=dtype)
        for start in range(0, len(lines), 16384):
            sel = slice(start, start + 16384)
            out[sel] = lines[sel].double() @ basis.T
        data = out.reshape(leading.shape).movedim(-1, axis)
    return data.contiguous()


def linear_samples(image, points):
    """Bilinear nearest-extension sampling in pixel coordinates."""
    shape = points.shape[1:]
    dtype = image.dtype
    image = image.double()
    points = points.double()
    grid = [p * (2 / (n - 1)) - 1 if n > 1 else p * 0
            for p, n in zip(points, image.shape)]
    grid = torch.stack(grid[::-1], dim=-1).reshape(1, *shape, 2)
    return F.grid_sample(image[None, None], grid, mode="bilinear",
                         padding_mode="border", align_corners=True)[0, 0].to(dtype)


def resize_linear(data, shape):
    """Match ndimage.zoom(grid_mode=False) at the requested output size."""
    resized = F.interpolate(data.double().reshape(1, -1, *data.shape[-2:]), size=shape,
                            mode="bilinear", align_corners=True)
    return resized.reshape(*data.shape[:-2], *shape).to(data.dtype)


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def pcg(matvec, rhs, initial, diagonal, *, rtol, maxiter):
    """Preconditioned conjugate gradients with SciPy's relative stopping rule."""
    solution = initial.clone()
    threshold = rtol * torch.linalg.vector_norm(rhs)
    if threshold == 0:
        return torch.zeros_like(rhs), 0
    residual = rhs - matvec(solution)
    direction = None
    for iteration in range(maxiter):
        if torch.linalg.vector_norm(residual) < threshold:
            return solution, iteration
        z = residual / diagonal
        rho = torch.dot(residual, z)
        if direction is None:
            direction = z
        else:
            direction = z + (rho / previous) * direction
        applied = matvec(direction)
        alpha = rho / torch.dot(direction, applied)
        solution = solution + alpha * direction
        residual = residual - alpha * applied
        previous = rho
    if not torch.isfinite(solution).all():
        raise RuntimeError("CUDA conjugate gradients produced a non-finite solution")
    return solution, maxiter


def cubic_samples(data, coordinates, *, dtype, mode="nearest"):
    """Evaluate the same tensor-product cubic B-spline as ndimage."""
    shape = coordinates.shape[1:]
    result = torch.empty(int(np.prod(shape)), device=data.device, dtype=dtype)
    offsets = torch.arange(-1, 3, device=data.device)
    coordinates = coordinates.reshape(3, -1)
    # Bound temporary storage for the 4 x 4 x 4 coefficient gather.
    for start in range(0, result.numel(), 65536):
        section = slice(start, start+65536)
        points = coordinates[:, section].double()
        floor = points.floor()
        f = points - floor
        weights = torch.stack(((1-f)**3, 4-6*f*f+3*f**3,
                               4-6*(1-f)**2+3*(1-f)**3, f**3), dim=-1) / 6
        neighbours = []
        for axis, n in enumerate(data.shape):
            address = floor[axis].long()[:, None] + offsets
            if mode == "constant" and n > 1:
                address %= 2*(n-1)
                address = torch.minimum(address, 2*(n-1)-address)
            else:
                address = address.clamp(0, n-1)
            neighbours.append(address)
        x, y, z = neighbours
        gather = data[x[:, :, None, None], y[:, None, :, None], z[:, None, None, :]].double()
        yz = (gather * weights[2, :, None, None, :]).sum(dim=-1)
        along_x = (yz * weights[1, :, None, :]).sum(dim=-1)
        values = (along_x * weights[0]).sum(dim=-1)
        if mode == "constant":
            for coord, n in zip(points, data.shape):
                values.masked_fill_((coord < 0) | (coord > n-1), 0)
        result[section] = values
    return result.reshape(shape)
