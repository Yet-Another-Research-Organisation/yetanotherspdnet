"""Pairwise Jeffreys / parametric KL divergences and weighted KL-type means."""

import pytest
import torch
from torch.testing import assert_close

import yetanotherspdnet.functions.spd_geometries.kullback_leibler_symmetrized as kls
from utils import is_spd
from yetanotherspdnet.functions.spd_geometries.affine_invariant import (
    affine_invariant_distance_squared,
    affine_invariant_geodesic,
)
from yetanotherspdnet.functions.spd_geometries.euclidean import arithmetic_mean
from yetanotherspdnet.functions.spd_geometries.kullback_leibler import harmonic_mean
from yetanotherspdnet.random.spd import random_SPD


def random_weights(shape, device, dtype, generator):
    weights = torch.rand(*shape, device=device, dtype=dtype, generator=generator)
    return weights / weights.sum(dim=-1, keepdim=True)


def kl(a, b):
    """D_KL(A, B) = (tr(B^-1 A) - p - log det(B^-1 A)) / 2."""
    s = torch.linalg.solve(b, a)
    return 0.5 * (s.diagonal(dim1=-2, dim2=-1).sum(-1) - torch.logdet(s) - a.shape[-1])


class TestPairwiseDivergences:
    def test_jeffreys_matches_definition(self, device, dtype, generator):
        first = random_SPD(
            4, 3, cond=50, device=device, dtype=dtype, generator=generator
        )
        second = random_SPD(
            4, 5, cond=50, device=device, dtype=dtype, generator=generator
        )
        divergence = kls.jeffreys_divergence_pairwise(first, second)
        assert divergence.shape == (3, 5)
        reference = kl(first[:, None], second[None]) + kl(second[None], first[:, None])
        assert_close(divergence, reference)

    def test_jeffreys_invariances(self, device, dtype, generator):
        data = random_SPD(
            4, 4, cond=50, device=device, dtype=dtype, generator=generator
        )
        divergence = kls.jeffreys_divergence_pairwise(data, data)
        assert_close(divergence, divergence.T)
        assert_close(
            torch.diagonal(divergence), torch.zeros(4, device=device, dtype=dtype)
        )
        matrix = torch.randn(4, 4, device=device, dtype=dtype, generator=generator)
        transformed = matrix @ data @ matrix.T
        assert_close(
            kls.jeffreys_divergence_pairwise(transformed, transformed), divergence
        )
        inverse = torch.linalg.inv(data)
        assert_close(kls.jeffreys_divergence_pairwise(inverse, inverse), divergence)

    def test_jeffreys_second_order(self, device, dtype, generator):
        point = random_SPD(
            4, 1, cond=10, device=device, dtype=dtype, generator=generator
        )
        direction = torch.randn(4, 4, device=device, dtype=dtype, generator=generator)
        cholesky = torch.linalg.cholesky(point)
        close = (
            cholesky
            @ torch.linalg.matrix_exp(1e-3 * (direction + direction.T))
            @ cholesky.T
        )
        assert_close(
            kls.jeffreys_divergence_pairwise(point[None], close[None])[0, 0],
            affine_invariant_distance_squared(point, close) / 2,
            rtol=1e-3,
            atol=0,
        )

    @pytest.mark.parametrize("t", [0.0, 0.3, 0.5, 1.0])
    def test_parametric_kl_matches_definition(self, t, device, dtype, generator):
        first = random_SPD(
            3, 2, cond=50, device=device, dtype=dtype, generator=generator
        )
        second = random_SPD(
            3, 4, cond=50, device=device, dtype=dtype, generator=generator
        )
        divergence = kls.parametric_kl_pairwise(first, second, t)
        phi, x = first[:, None], second[None]
        assert_close(divergence, t * kl(x, phi) + (1 - t) * kl(phi, x))
        if t == 0.5:
            assert_close(
                divergence, kls.jeffreys_divergence_pairwise(first, second) / 2
            )


class TestWeightedMeans:
    def test_uniform_weights(self, device, dtype, generator):
        data = random_SPD(
            4, 6, cond=50, device=device, dtype=dtype, generator=generator
        )
        weights = torch.full((1, 6), 1 / 6, device=device, dtype=dtype)
        assert_close(
            kls.arithmetic_weighted_mean(data, weights)[0], arithmetic_mean(data)
        )
        assert_close(kls.harmonic_weighted_mean(data, weights)[0], harmonic_mean(data))
        assert_close(
            kls.geometric_arithmetic_harmonic_weighted_mean(data, weights)[0],
            kls.geometric_arithmetic_harmonic_mean(data),
        )

    def test_one_hot_weights(self, device, dtype, generator):
        data = random_SPD(
            4, 5, cond=50, device=device, dtype=dtype, generator=generator
        )
        weights = torch.eye(5, device=device, dtype=dtype)
        for mean in (
            kls.arithmetic_weighted_mean,
            kls.harmonic_weighted_mean,
            kls.geometric_arithmetic_harmonic_weighted_mean,
        ):
            assert_close(mean(data, weights), data)
        assert_close(kls.armagnac_weighted_mean(data, weights, 0.3), data)

    def test_armagnac_is_the_geodesic_point(self, device, dtype, generator):
        data = random_SPD(
            4, 2 * 6, cond=50, device=device, dtype=dtype, generator=generator
        )
        data = data.reshape(2, 6, 4, 4)
        weights = random_weights((2, 3, 6), device, dtype, generator)
        mean = kls.armagnac_weighted_mean(data, weights, 0.3)
        assert mean.shape == (2, 3, 4, 4)
        assert is_spd(mean)
        harmonic = kls.harmonic_weighted_mean(data, weights)
        arithmetic = kls.arithmetic_weighted_mean(data, weights)
        assert_close(mean, affine_invariant_geodesic(harmonic, arithmetic, 0.3))
        assert_close(kls.armagnac_weighted_mean(data, weights, 0.0), harmonic)
        assert_close(kls.armagnac_weighted_mean(data, weights, 1.0), arithmetic)
        assert_close(
            kls.armagnac_weighted_mean(data, weights, 0.5),
            kls.geometric_arithmetic_harmonic_weighted_mean(data, weights),
        )

    def test_gah_minimizes_weighted_jeffreys(self, device, dtype, generator):
        data = random_SPD(
            3, 5, cond=20, device=device, dtype=dtype, generator=generator
        )
        weights = random_weights((1, 5), device, dtype, generator)
        mean = kls.geometric_arithmetic_harmonic_weighted_mean(data, weights)

        def cost(point):
            return (weights * kls.jeffreys_divergence_pairwise(point, data)).sum()

        for _ in range(5):
            direction = torch.randn(
                3, 3, device=device, dtype=dtype, generator=generator
            )
            perturbed = mean + 1e-2 * (direction + direction.T)
            assert cost(perturbed) > cost(mean)

    def test_gradcheck(self, device, dtype, generator):
        data = random_SPD(
            3, 4, cond=10, device=device, dtype=dtype, generator=generator
        )
        weights = random_weights((2, 4), device, dtype, generator)
        data = data.clone().requires_grad_(True)
        weights = weights.clone().requires_grad_(True)
        t = torch.tensor(0.3, device=device, dtype=dtype, requires_grad=True)

        def sym(m):
            return (m + m.mT) / 2

        assert torch.autograd.gradcheck(
            lambda d, w: kls.geometric_arithmetic_harmonic_weighted_mean(sym(d), w),
            (data, weights),
        )
        assert torch.autograd.gradcheck(
            lambda d, w, s: kls.armagnac_weighted_mean(sym(d), w, s),
            (data, weights, t),
        )
        assert torch.autograd.gradcheck(
            lambda a, b, s: kls.parametric_kl_pairwise(sym(a), sym(b), s),
            (data[:2], data[2:], t),
        )
