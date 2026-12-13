"""Jacobi diagonal of the intensity and native in-plane gradient terms."""


def scipy_diagonal(matrix, weights, links):
    """Compute diag(A.T W A + (D A).T V (D A)) by sparse row blocks."""
    diagonal = matrix.power(2).T @ weights
    for start, end, weight in links:
        for section in range(0, len(start), 32768):
            rows = slice(section, section + 32768)
            difference = matrix[end[rows]] - matrix[start[rows]]
            diagonal += difference.power(2).T @ weight[rows]
    return diagonal


def cuda_diagonal(matrix, weights, links, sampling):
    """Use row degrees and the exact overlap of adjacent CSR stencils."""
    import torch
    from .cuda_projector import csr

    ptr, cols, values = matrix.crow_indices(), matrix.col_indices(), matrix.values()
    degrees = weights.double()
    for u, v, weight in links:
        degrees[u] += weight
        degrees[v] += weight
    squared = csr(ptr, cols, values.double().square(), matrix.shape)
    diagonal = squared.transpose(0, 1).mv(degrees)
    del squared
    if not links:
        return diagonal.float()

    # Sorted, coalesced CSR rows have no more entries than the 9-point stencil.
    width = 9 * (8 if sampling == "linear" else 27)
    slots = torch.arange(width, dtype=torch.int32, device=values.device)
    sentinel = matrix.shape[1]

    def gather(row):
        address = ptr[row, None] + slots
        valid = address < ptr[row+1, None]
        address = address.clamp_max(values.numel()-1)
        return torch.where(valid, cols[address], sentinel), values[address].double()

    # Every shared entry contributes the cross term of (a_u - a_v)^2.
    for start, end, weight in links:
        for section in range(0, len(start), 32768):
            rows = slice(section, section+32768)
            ca, va = gather(start[rows])
            cb, vb = gather(end[rows])
            j = torch.searchsorted(cb, ca).clamp_max(width-1)
            match = (ca != sentinel) & (ca == cb.gather(1, j))
            overlap = (-2 * va * vb.gather(1, j) * weight[rows, None])[match]
            diagonal.index_add_(0, ca[match], overlap)
    return diagonal.clamp_min(0).float()
