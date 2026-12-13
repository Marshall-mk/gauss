"""Anatomical priors estimated from the acquired in-plane differences.

All intensities are in the solver's normalized units. Work on NumPy arrays or
device tensors, using the exact same slab operator as the intensity fit.
"""


def native_gradients(values, links, directions):
    """Average forward and backward pixel differences, then rotate to lattice axes.

    directions[pair] is the dual in-plane basis vector per measurement, accounting
    for the slice pose and native pixel size. Missing neighbours contribute nothing.
    """
    components = [values * 0 for _ in range(3)]
    for (u, v), basis in zip(links, directions, strict=True):
        count = values * 0
        delta = values * 0
        # Within one pixel direction the left and right index lists are unique.
        diff = values[v] - values[u]
        delta[u] += diff
        delta[v] += diff
        count[u] += 1
        count[v] += 1
        delta /= count.clip(1, None)
        for d in range(3):
            components[d] += delta * basis[:, d]
    return components


def measured_tensor(gradients, regions, adjoint, blur, shape):
    """Sum local outer products of normalized backprojected gradients per view.

    Form the outer product *after* lifting each view. This keeps the tensor
    positive semidefinite even for bases whose adjoint has negative lobes.
    """
    tensor = {}
    rows = gradients[0] * 0
    for region in regions:
        rows[region] = 1
        mass = adjoint(rows).reshape(shape)
        rows[region] = 0
        # Bound noise amplification in gaps. A very small response should
        # carry little information about the local boundary direction.
        scale = 1 / mass.clip(0.08, None)
        lifted = []
        for component in gradients:
            rows[region] = component[region]
            lifted.append(adjoint(rows).reshape(shape) * scale)
        rows[region] = 0
        for i in range(3):
            for j in range(i, 3):
                key = i, j
                if key in tensor:
                    tensor[key] += lifted[i] * lifted[j]
                else:
                    tensor[key] = lifted[i] * lifted[j]
        del lifted, scale, mass
    for key in tensor:
        tensor[key] = blur(tensor[key], 1.)
    trace = sum(tensor[i, i] for i in range(3))
    for key in tensor:
        tensor[key] /= trace + 0.045**2
    return tensor


def tensor_penalty(weights, tensor, strength, edges, sqrt):
    """Compute W^1/2 (I - strength * normalized J) W^1/2 for forward differences.

    Store only active edges. At a corner the off-diagonal entry couples
    differences that share their lower voxel. There are no periodic edges.
    """
    cross = []
    for i in range(3):
        for j in range(i+1, 3):
            origin = tuple(slice(None, -1) if d in (i, j) else slice(None) for d in range(3))
            end_i = tuple(slice(1, None) if d == i else origin[d] for d in range(3))
            end_j = tuple(slice(1, None) if d == j else origin[d] for d in range(3))
            wi = weights[i][tuple(slice(None, -1) if d == j else slice(None) for d in range(3))]
            wj = weights[j][tuple(slice(None, -1) if d == i else slice(None) for d in range(3))]
            cross.append((origin, end_i, end_j,
                          -strength * tensor[i, j][origin] * sqrt(wi * wj)))
    for i, (lo, _) in enumerate(edges):
        weights[i] *= 1 - strength * tensor[i, i][lo]
    return cross


def add_cross_terms(out, image, cross, sign=1):
    """Accumulate the two transpose-paired mixed terms of G.T D G."""
    for origin, i, j, w in cross:
        di = sign * w * (image[i] - image[origin])
        dj = sign * w * (image[j] - image[origin])
        out[i] += dj
        out[j] += di
        out[origin] -= di + dj
