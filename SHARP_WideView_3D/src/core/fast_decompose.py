"""GPU replacement for sharp.utils.gaussians.decompose_covariance_matrices.

The original moves ~1.2M 3x3 covariance matrices to the CPU and runs fp64 SVD there,
which costs ~2 s per image (the network forward itself is ~0.45 s in fp16 on a 5070 Ti).
Here the decomposition stays on the GPU.

Usage (monkeypatch before calling predict):
    import fast_decompose; fast_decompose.install("jacobi64")

Modes: 'cpu64' (original), 'eigh64' / 'eigh32' (cuSOLVER, chunked), 'jacobi64' / 'jacobi32'.
"""

from __future__ import annotations

import torch

import sharp.utils.gaussians as sg

_ORIGINAL = sg.decompose_covariance_matrices
_EIGH_CHUNK = 16384  # cuSOLVER batched syev rejects batches >= 32768


def jacobi_eigh(a: torch.Tensor, sweeps: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched cyclic Jacobi eigendecomposition for symmetric 3x3 matrices.

    Returns (eigenvalues, eigenvectors) with a = V diag(w) V^T. Robust to repeated
    eigenvalues (no closed-form root/cross-product tricks), fully vectorized.
    """
    a = a.clone()
    n = a.shape[:-2]
    v = torch.eye(3, dtype=a.dtype, device=a.device).expand(*n, 3, 3).clone()
    for _ in range(sweeps):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = a[..., p, q]
            theta = 0.5 * torch.atan2(2 * apq, a[..., q, q] - a[..., p, p])
            c, s = torch.cos(theta), torch.sin(theta)
            # a <- J^T a J, v <- v J with J = rotation in the (p, q) plane.
            ap, aq = a[..., :, p].clone(), a[..., :, q].clone()
            a[..., :, p], a[..., :, q] = c[..., None] * ap - s[..., None] * aq, s[..., None] * ap + c[..., None] * aq
            ap, aq = a[..., p, :].clone(), a[..., q, :].clone()
            a[..., p, :], a[..., q, :] = c[..., None] * ap - s[..., None] * aq, s[..., None] * ap + c[..., None] * aq
            vp, vq = v[..., :, p].clone(), v[..., :, q].clone()
            v[..., :, p], v[..., :, q] = c[..., None] * vp - s[..., None] * vq, s[..., None] * vp + c[..., None] * vq
    return torch.diagonal(a, dim1=-2, dim2=-1), v


def quaternions_from_rotations_gpu(m: torch.Tensor) -> torch.Tensor:
    """Vectorized Shepperd's method; returns (w, x, y, z) like sharp.utils.linalg (sign arbitrary)."""
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    tr = m00 + m11 + m22
    # Four candidate quaternions (each scaled by 4*its dominant component); pick the
    # numerically safest one per matrix.
    cands = torch.stack(
        [
            torch.stack([1 + tr, m21 - m12, m02 - m20, m10 - m01], -1),
            torch.stack([m21 - m12, 1 + m00 - m11 - m22, m01 + m10, m02 + m20], -1),
            torch.stack([m02 - m20, m01 + m10, 1 - m00 + m11 - m22, m12 + m21], -1),
            torch.stack([m10 - m01, m02 + m20, m12 + m21, 1 - m00 - m11 + m22], -1),
        ],
        -2,
    )
    best = torch.stack([tr, m00, m11, m22], -1).argmax(-1)
    q = cands.gather(-2, best[..., None, None].expand(*best.shape, 1, 4)).squeeze(-2)
    return q / q.norm(dim=-1, keepdim=True)


def decompose_gpu(covariance_matrices: torch.Tensor, method: str = "jacobi", fp64: bool = True):
    device, dtype = covariance_matrices.device, covariance_matrices.dtype
    c = covariance_matrices.detach().to(torch.float64 if fp64 else torch.float32)
    c = 0.5 * (c + c.transpose(-1, -2))
    flat = c.reshape(-1, 3, 3)
    if method == "eigh":
        parts = [torch.linalg.eigh(x) for x in flat.split(_EIGH_CHUNK)]
        s2 = torch.cat([p.eigenvalues for p in parts])
        rotations = torch.cat([p.eigenvectors for p in parts])
    elif method == "jacobi":
        s2, rotations = jacobi_eigh(flat)
    else:
        raise ValueError(method)
    # Sort descending to match the SVD convention of the original implementation.
    order = s2.argsort(dim=-1, descending=True)
    s2 = s2.gather(-1, order).clamp_min(0)
    rotations = rotations.gather(-1, order[:, None, :].expand(-1, 3, 3))
    # Make every basis a proper rotation (det = +1).
    det = torch.linalg.det(rotations)
    rotations[..., :, -1] *= torch.where(det < 0, -1.0, 1.0).to(rotations.dtype)[..., None]
    quaternions = quaternions_from_rotations_gpu(rotations)
    shape = covariance_matrices.shape[:-2]
    return (
        quaternions.reshape(*shape, 4).to(dtype=dtype, device=device),
        s2.sqrt().reshape(*shape, 3).to(dtype=dtype, device=device),
    )


def install(mode: str = "jacobi64") -> None:
    if mode == "cpu64":
        sg.decompose_covariance_matrices = _ORIGINAL
        return
    method, bits = mode[:-2], mode[-2:]
    sg.decompose_covariance_matrices = lambda c: decompose_gpu(c, method, bits == "64")
