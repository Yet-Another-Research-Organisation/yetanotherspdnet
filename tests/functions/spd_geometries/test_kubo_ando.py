"""Kubo-Ando mean: minimizer of the parametric symmetrized KL divergence D_t."""

import pytest
import torch
from scipy.optimize import minimize

from yetanotherspdnet.functions.spd_geometries.affine_invariant import (
    AffineInvariantGeodesic,
)
from yetanotherspdnet.functions.spd_geometries.kullback_leibler_symmetrized import (
    KuboAndoGeometricArithmeticHarmonicMean,
    KuboAndoMean,
)


def batch(n=6, p=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, p, p, generator=g, dtype=torch.float64)
    return x @ x.mT / p + 0.2 * torch.eye(p, dtype=torch.float64)


def means(x):
    return torch.linalg.inv(torch.linalg.inv(x).mean(0)), x.mean(0)


def divergence(phi, x, t):
    """Average over the batch of t KL(X || Phi) + (1 - t) KL(Phi || X)."""
    p = x.shape[-1]

    def kl(a, b):
        s = torch.linalg.solve(b, a)
        return 0.5 * (s.diagonal(dim1=-2, dim2=-1).sum(-1) - torch.logdet(s) - p)

    return (t * kl(x, phi) + (1 - t) * kl(phi, x)).mean()


def from_cholesky(values, p=3):
    tri = torch.tril_indices(p, p)
    lower = torch.zeros(p, p, dtype=torch.float64)
    lower[tri[0], tri[1]] = torch.as_tensor(values, dtype=torch.float64)
    return lower @ lower.T


@pytest.mark.parametrize("t", [0.1, 0.3, 0.7, 0.9])
def test_kubo_ando_is_the_frechet_mean_of_d_t(t):
    x = batch()
    h, a = means(x)
    phi = KuboAndoMean.apply(h, a, torch.tensor(t, dtype=torch.float64))
    tri = torch.tril_indices(3, 3)
    start = torch.linalg.cholesky(phi)[tri[0], tri[1]].numpy()
    best = minimize(
        lambda v: float(divergence(from_cholesky(v), x, t)),
        start + 0.05,
        method="BFGS",
        options={"gtol": 1e-12},
    )
    assert torch.allclose(from_cholesky(best.x), phi, atol=1e-5)
    # the geodesic point H #_t A is a different, worse point for these t
    geodesic = AffineInvariantGeodesic.apply(h, a, t)
    assert (geodesic - phi).norm() > 1e-3
    assert divergence(phi, x, t) < divergence(geodesic, x, t)


def test_half_is_the_geometric_mean_and_ends_are_h_and_a():
    h, a = means(batch())
    half = KuboAndoMean.apply(h, a, torch.tensor(0.5, dtype=torch.float64))
    assert torch.allclose(half, AffineInvariantGeodesic.apply(a, h, 0.5), atol=1e-10)
    low = KuboAndoMean.apply(h, a, torch.tensor(1e-9, dtype=torch.float64))
    high = KuboAndoMean.apply(h, a, torch.tensor(1 - 1e-9, dtype=torch.float64))
    assert torch.allclose(low, h, atol=1e-6)
    assert torch.allclose(high, a, atol=1e-6)


def test_batch_mean_matches_the_two_point_mean():
    x = batch()
    h, a = means(x)
    t = torch.tensor(0.3, dtype=torch.float64)
    assert torch.allclose(
        KuboAndoGeometricArithmeticHarmonicMean(x, t),
        KuboAndoMean.apply(h, a, t),
        atol=1e-10,
    )


@pytest.mark.parametrize("t", [0.25, 0.5, 0.8])
def test_gradcheck(t):
    h, a = means(batch())
    h, a = h.clone().requires_grad_(), a.clone().requires_grad_()
    tt = torch.tensor(t, dtype=torch.float64, requires_grad=True)

    def sym(m):
        return (m + m.mT) / 2

    assert torch.autograd.gradcheck(
        lambda u, v, w: KuboAndoMean.apply(sym(u), sym(v), w),
        (h, a, tt),
        eps=1e-6,
        atol=1e-5,
    )


def test_batchnorm_frechet_option_learns_t():
    from yetanotherspdnet.nn.batchnorm import BatchNormSPDMean

    layer = BatchNormSPDMean(
        3,
        mean_type="adaptive_geometric_arithmetic_harmonic",
        mean_options={"frechet": True},
    )
    out = layer(batch(8))
    out.sum().backward()
    assert torch.linalg.eigvalsh(out).min() > 0
    assert layer.parametrizations.t_gah.original.grad is not None
