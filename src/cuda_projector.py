"""GPU construction and application of the existing matched slab projectors."""

from itertools import product

import numpy as np
import torch

from . import continuous_gaussian as gaussian


def csr(rows, columns, values, shape):
    return torch.sparse_csr_tensor(rows, columns, values, size=shape, check_invariants=False)


def stack_rows(blocks):
    """Concatenate device CSR rows without expanding the column indices."""
    if len(blocks) == 1:
        return blocks[0]
    row_counts = torch.cat([b.crow_indices().diff() for b in blocks])
    columns = torch.cat([b.col_indices() for b in blocks])
    values = torch.cat([b.values() for b in blocks])
    rows = torch.zeros(row_counts.numel()+1, dtype=torch.int32, device=columns.device)
    torch.cumsum(row_counts, 0, dtype=torch.int32, out=rows[1:])
    return csr(rows, columns, values, (len(row_counts), blocks[0].shape[1]))


def from_rows(valid, columns, values, size, dtype):
    """Compress an ordered planar stencil into device CSR."""
    counts = valid.sum(dim=1, dtype=torch.int32)
    rows = torch.zeros(len(valid)+1, dtype=torch.int32, device=columns.device)
    torch.cumsum(counts, 0, dtype=torch.int32, out=rows[1:])
    return csr(rows, columns[valid].to(torch.int32),
               values[valid].to(dtype).contiguous(), (len(valid), size))


def lattice_projector(centres, transform, axis, shape, profile_offsets, weights, sampling):
    """Build the same clamped 9-point linear or quadratic stencil as the CPU."""
    offsets = torch.as_tensor(profile_offsets[:, None] * transform[:3, axis],
                              dtype=torch.float32, device=centres.device)
    weights = torch.as_tensor(weights, device=centres.device, dtype=torch.float64)
    neighbours = (0, 1) if sampling == "linear" else (-1, 0, 1)
    shifts = torch.as_tensor(list(product(neighbours, repeat=3)), device=centres.device)
    indices = shifts - neighbours[0]
    shape_tensor = torch.as_tensor(shape, device=centres.device, dtype=torch.int32)
    strides = torch.as_tensor([shape[1]*shape[2], shape[2], 1], device=centres.device,
                              dtype=torch.int32)
    blocks = []
    for points in centres.split(8192):
        at = points.float()[:, None, :] + offsets
        base = (at.floor() if sampling == "linear" else at.round()).to(torch.int32)
        frac = at.double() - base
        if sampling == "linear":
            basis = torch.stack((1-frac, frac))
        else:
            basis = torch.stack((frac*(frac-1)/2, 1-frac*frac, frac*(frac+1)/2))
        address = (base[:, :, None] + shifts.to(torch.int32)).clamp_min(0)
        address = torch.minimum(address, shape_tensor - 1)
        cols = (address * strides).sum(-1, dtype=torch.int32).flatten(1)
        raw = basis[indices[:, 0], :, :, 0].permute(1, 2, 0)
        raw = raw * basis[indices[:, 1], :, :, 1].permute(1, 2, 0)
        raw = raw * basis[indices[:, 2], :, :, 2].permute(1, 2, 0)
        raw = (raw * weights[None, :, None]).float().flatten(1)
        cols, order = cols.sort(dim=1, stable=True)
        vals = raw.gather(1, order)
        different = cols[:, 1:] != cols[:, :-1]
        left = torch.ones_like(cols, dtype=torch.bool)
        right = torch.ones_like(cols, dtype=torch.bool)
        left[:, 1:] = different
        right[:, :-1] = different
        # Sum duplicate clamped addresses without float32 prefix cancellation.
        pos = torch.arange(cols.shape[1], device=cols.device)
        before = torch.where(left, pos, 0).cummax(dim=1).values
        partial = torch.nn.functional.pad(vals.cumsum(dim=1, dtype=torch.float64), (1, 0))
        vals = (partial[:, 1:] - partial.gather(1, before)).float()
        blocks.append(from_rows(right & (vals != 0), cols, vals, int(np.prod(shape)), torch.float32))
    return stack_rows(blocks)


def continuous_projector(centres, shape, precision, scale, cutoff):
    """Integrate the fixed Gaussian lattice over the same truncated ellipsoid."""
    device = centres.device
    factor = np.linalg.cholesky(precision[::-1, ::-1]).T[::-1, ::-1]
    radii = cutoff * np.sqrt(np.diag(np.linalg.inv(precision)))
    # These bounds enclose the rotated ellipsoid. Membership and weights
    # below use the same triangular factor as the CPU enumerator.
    radius = np.ceil(radii).astype(int)
    axes = [torch.arange(-r, r+2, dtype=torch.int32, device=device) for r in radius]
    shifts = torch.cartesian_prod(*axes)
    shape_gpu = torch.as_tensor(shape, dtype=torch.int32, device=device)
    radius2 = cutoff * cutoff
    blocks = []
    size = int(np.prod(shape))
    batch = max(1, min(4096, 2_500_000 // len(shifts)))
    for points in centres.split(batch):
        address = points.floor().to(torch.int32)[:, None] + shifts
        dx, dy, dz = (address - points[:, None]).unbind(-1)
        u = factor[0,0] * dx
        v = factor[1,0] * dx + factor[1,1] * dy
        w = factor[2,0] * dx + factor[2,1] * dy + factor[2,2] * dz
        transverse = u.square() + v.square()
        distance = transverse + w.square()
        valid = (distance <= radius2) & ((address >= 0) & (address < shape_gpu)).all(dim=-1)
        x, y, z = address.unbind(-1)
        columns = (x * shape[1] + y) * shape[2] + z
        blocks.append(from_rows(valid, columns, scale * (-.5 * distance).exp(),
                                size, torch.float32))
    return stack_rows(blocks)


class Slabs:
    """A CUDA slab block and a precomputed CSR transpose on its occupied columns."""

    def __init__(self, matrix):
        columns, address = torch.unique(matrix.col_indices(), sorted=True, return_inverse=True)
        self.columns = columns
        self.size = matrix.shape[1]
        self.matrix = csr(matrix.crow_indices(), address.to(torch.int32), matrix.values(),
                          (matrix.shape[0], len(columns)))
        self.transpose = self.matrix.to_sparse_csc().transpose(0, 1)

    def forward(self, vector):
        return self.matrix.mv(vector[self.columns])

    def accumulate(self, vector, result):
        # columns are unique in this block, so this is a gather and assignment.
        result[self.columns] += self.transpose.mv(vector)

    def adjoint(self, vector):
        result = vector.new_zeros(self.size)
        self.accumulate(vector, result)
        return result


class ChunkedSlabs:
    """Fit on CUDA with bounded temporary storage for the sparse transpose."""

    def __init__(self, cols, device, *, streaming=False):
        self.cols = cols
        self.blocks = []
        self.streaming = streaming
        free, _ = torch.cuda.mem_get_info(device)
        # Keep room for PCG vectors, nodal transforms and one streamed block.
        self.remaining = int(.40 * free)
        self.streamed = 0

    def append(self, matrix, build=None):
        used = 16 * matrix._nnz() + 4 * (matrix.shape[0] + 1)
        if self.streaming and used > self.remaining:
            stored = build
            self.streamed += 1
        else:
            stored = Slabs(matrix)
            self.remaining -= used + 8 * stored.columns.numel()
        self.blocks.append((matrix.shape[0], stored))

    def forward(self, vector):
        return torch.cat([(Slabs(block()) if callable(block) else block).forward(vector)
                          for _, block in self.blocks])

    def adjoint(self, vector):
        result = vector.new_zeros(self.cols)
        start = 0
        for count, block in self.blocks:
            slab = Slabs(block()) if callable(block) else block
            slab.accumulate(vector[start : start+count], result)
            start += count
        return result

    def diagonal(self, weights, links, sampling):
        """Use the exact Jacobi diagonal for the lattice's local stencils."""
        from .preconditioner import cuda_diagonal

        result = weights.new_zeros(self.cols)
        start = 0
        for count, block in self.blocks:
            end = start + count
            local_links = []
            for u, v, weight in links:
                inside = (u >= start) & (u < end)
                if inside.any():
                    local_links.append((u[inside]-start, v[inside]-start, weight[inside]))
            result[block.columns] += cuda_diagonal(block.matrix, weights[start:end],
                                                   local_links, sampling)
            start = end
        return result


class NodalToAmplitude:
    """The existing symmetric banded change of basis, solved on CUDA."""

    def __init__(self, shape, device):
        self.factors = []
        for size in shape:
            offsets = np.subtract.outer(np.arange(size), np.arange(size))
            radius = gaussian._OFFSETS[-1]
            kernel = gaussian._NODAL_KERNEL[np.clip(offsets+radius, 0, 2*radius)]
            kernel[abs(offsets) > radius] = 0
            matrix = torch.as_tensor(kernel, device=device, dtype=torch.float32)
            self.factors.append(torch.linalg.cholesky(matrix))

    def __call__(self, volume):
        for axis, factor in enumerate(self.factors):
            lines = volume.movedim(axis, 0)
            rhs = lines.reshape(len(factor), -1)
            out = torch.empty_like(rhs)
            for start in range(0, rhs.shape[1], 65536):
                section = slice(start, start+65536)
                forward = torch.linalg.solve_triangular(factor, rhs[:, section], upper=False)
                out[:, section] = torch.linalg.solve_triangular(factor.T, forward, upper=True)
            volume = out.reshape(lines.shape).movedim(0, axis)
        return volume.contiguous()


def nodal_values(amplitude):
    """Evaluate the finite coefficient lattice at its nodes."""
    from .cuda_ops import gaussian_filter

    return gaussian_filter(amplitude, gaussian.SIGMA_VOX, radius=int(gaussian._OFFSETS[-1]),
                           mode="constant")
