"""Continuous Gaussian lattice with analytic Gaussian slice integration."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.ndimage import convolve1d
from scipy.sparse import csr_matrix

# Fixed atom width in units of the isotropic output spacing.
SIGMA_VOX = 0.65
CUTOFF = 5.5
FWHM = np.sqrt(8 * np.log(2))
_OFFSETS = np.arange(-8, 9)
_NODAL_KERNEL = np.exp(-0.5 * (_OFFSETS / SIGMA_VOX) ** 2)
NORMALIZATION = float(_NODAL_KERNEL.sum() ** 3)
_NODAL_KERNEL /= _NODAL_KERNEL.sum()


@lru_cache(maxsize=1)
def load_kernel():
    """Load the Gaussian projector, building it locally when needed."""
    source = Path(__file__).with_name("gaussian_kernel.cpp")
    prebuilt = source.with_name(".gaussian_kernel.so")
    if prebuilt.is_file() and prebuilt.stat().st_mtime >= source.stat().st_mtime:
        lib = ctypes.CDLL(str(prebuilt))
    else:
        with tempfile.TemporaryDirectory(prefix="gaussian-projector-") as directory:
            library = Path(directory) / "kernel.so"
            compiler = shlex.split(os.environ.get("CXX", "c++"))
            try:
                subprocess.run(
                    [*compiler, "-O3", "-std=c++11", "-shared", "-fPIC",
                     str(source), "-o", str(library)],
                    check=True, capture_output=True, text=True,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(
                    "Continuous Gaussian mode needs a C++ compiler or a prebuilt "
                    "src/.gaussian_kernel.so. See README.md."
                ) from exc
            lib = ctypes.CDLL(str(library))
    ptr = ctypes.c_void_p
    lib.gaussian_rows.argtypes = [ptr, ctypes.c_int, ptr, ptr, ctypes.c_double,
                                  ctypes.c_double, ptr, ptr, ptr]
    lib.gaussian_rows.restype = None
    lib.gaussian_adjoint.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_int, ptr]
    lib.gaussian_adjoint.restype = None
    return lib


def slab_geometry(affine, native_affine, axis, thickness, sigma_mm,
                  normalization=NORMALIZATION):
    """Return the precision in lattice index coordinates and atom prefactor.

    A pixel measures a line through its centre, weighted by the normalized
    Gaussian slice PSF. The resulting kernel is Gaussian with covariance
    sigma_mm**2 I + psf_sigma**2 n n.T in world coordinates.
    """
    step = native_affine[:3, axis]
    length = np.linalg.norm(step)
    normal = step / length
    width = np.hypot(sigma_mm, length * thickness / FWHM)
    precision = (np.eye(3) / sigma_mm**2
                 + (1 / width**2 - 1 / sigma_mm**2) * np.outer(normal, normal))
    basis = affine[:3, :3]
    return basis.T @ precision @ basis, sigma_mm / width / normalization


def projector(points, shape, precision, scale, cutoff=CUTOFF):
    """Build a sparse map from lattice amplitudes to integrated pixel values.

    Each point is a native pixel centre expressed in output voxel coordinates.
    Each column indexes one Gaussian centre in the flattened output grid.
    """
    points = np.ascontiguousarray(points, dtype=np.float64)
    shape_array = np.asarray(shape, dtype=np.int32)
    # Eliminate z first, so the remaining x and y bounds are exact projections
    # of the ellipsoid rather than a box of unused candidate lattice points.
    factor = np.ascontiguousarray(
        np.linalg.cholesky(precision[::-1, ::-1]).T[::-1, ::-1]
    )
    kernel = load_kernel().gaussian_rows
    offsets = np.zeros(len(points) + 1, dtype=np.int32)
    args = (points.ctypes.data, len(points), shape_array.ctypes.data,
            factor.ctypes.data, cutoff, scale)
    kernel(*args, offsets.ctypes.data, None, None)
    nnz = offsets.sum(dtype=np.int64)
    if nnz > np.iinfo(np.int32).max:
        raise ValueError("Gaussian projector block exceeds the CSR size limit")
    np.cumsum(offsets, out=offsets)
    columns = np.empty(nnz, dtype=np.int32)
    weights = np.empty(nnz, dtype=np.float32)
    kernel(*args, offsets.ctypes.data, columns.ctypes.data, weights.ctypes.data)
    return csr_matrix((weights, columns, offsets), shape=(len(points), np.prod(shape)))


def render(amplitude, points, precision, scale, cutoff=CUTOFF):
    """Render a plane in bounded chunks to avoid retaining its whole matrix."""
    output = np.empty(len(points), np.float32)
    for start in range(0, len(points), 4096):
        chunk = slice(start, start + 4096)
        output[chunk] = projector(points[chunk], amplitude.shape, precision, scale,
                                  cutoff) @ amplitude.ravel()
    return output


def nodal_values(amplitude):
    """Sample the finite lattice field at its own grid nodes."""
    result = amplitude
    for axis in range(3):
        result = convolve1d(result, _NODAL_KERNEL, axis=axis, mode="constant")
    return result


class NodalToAmplitude:
    """Symmetric inverse of the field's nodal sampling, used as a change of basis."""

    def __init__(self, shape):
        self.factors = []
        for size in shape:
            radius = min(size - 1, int(_OFFSETS[-1]))
            bands = np.zeros((radius + 1, size), dtype=np.float32)
            for d in range(radius + 1):
                bands[d, :size - d] = _NODAL_KERNEL[_OFFSETS[-1] + d]
            self.factors.append(cholesky_banded(bands, lower=True))

    def __call__(self, volume):
        result = volume
        for axis, factor in enumerate(self.factors):
            leading = np.moveaxis(result, axis, 0)
            rhs = np.array(leading.reshape(leading.shape[0], -1), order="F", copy=True)
            solved = cho_solve_banded((factor, True), rhs, overwrite_b=True,
                                      check_finite=False)
            result = np.moveaxis(solved.reshape(leading.shape), 0, axis)
        return np.ascontiguousarray(result)


class SlabOperator:
    """Reuse per-slice sparse weights without assembling a second transpose."""

    def __init__(self, blocks, cols, workers):
        self.blocks = blocks
        self.cols = cols
        self.offsets = np.cumsum([0, *(block.shape[0] for block in blocks)])
        count = min(workers, len(blocks))
        self.pool = ThreadPoolExecutor(count)
        self.groups = [range(i, len(blocks), count) for i in range(count)]

    def _rows(self, i):
        return slice(self.offsets[i], self.offsets[i + 1])

    def forward(self, amplitude):
        output = np.empty(self.offsets[-1], np.float32)

        def project(group):
            for i in group:
                output[self._rows(i)] = self.blocks[i] @ amplitude

        list(self.pool.map(project, self.groups))
        return output

    def adjoint(self, values):
        values = np.ascontiguousarray(values, dtype=np.float32)
        backproject = load_kernel().gaussian_adjoint

        def scatter(group):
            result = np.zeros(self.cols, dtype=np.float32)
            for i in group:
                block = self.blocks[i]
                weights = values[self._rows(i)]
                backproject(block.indptr.ctypes.data, block.indices.ctypes.data,
                            block.data.ctypes.data, weights.ctypes.data,
                            len(weights), result.ctypes.data)
            return result

        partial = iter(self.pool.map(scatter, self.groups))
        result = next(partial)
        for other in partial:
            result += other
        return result

    def close(self):
        self.pool.shutdown()
