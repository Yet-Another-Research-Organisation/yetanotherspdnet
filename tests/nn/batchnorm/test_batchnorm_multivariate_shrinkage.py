"""
Shrinkage of the full normalization toward the scalar one (tensor_shrinkage): "sqrt" mode with realignment (SQRTS),
and the scalar variance of dispersion dim for the mean "geometric_arithmetic_harmonic"
"""

import pytest
import torch
from torch.testing import assert_close

from yetanotherspdnet.nn import batchnorm_statistics as statistics
from yetanotherspdnet.nn.batchnorm import BatchNormSPDMeanMultivariateVariance


AI, SKL = "affine_invariant", "geometric_arithmetic_harmonic"
N = 3


def random_spd(n_samples, seed):
    generator = torch.Generator().manual_seed(seed)
    A = torch.randn(n_samples, N, 3 * N, dtype=torch.float64, generator=generator)
    return A @ A.mT / (3 * N)


def make_layer(mean_type=AI, **options):
    return BatchNormSPDMeanMultivariateVariance(
        N,
        mean_type,
        momentum=0.2,
        norm_and_bias_mode="parallel_transport",
        dtype=torch.float64,
        **options,
    )


FULL = {"tensor_format": "full"}
SQRTS = FULL | {"tensor_full_mode": "sqrt", "tensor_realign_every": 2}
ADAS = FULL | {"tensor_full_mode": "adaptive_running"}


def train(layer, n_batches):
    layer.train()
    for k in range(n_batches):
        layer(random_spd(12, k))
    layer.eval()
    return layer


@pytest.mark.parametrize("mean_type", [AI, SKL])
@pytest.mark.parametrize("theta", [0.3, 1.0])
def test_sqrt_matches_adaptive_running_after_realignment(theta, mean_type):
    """Right after a realignment, "sqrt" with shrinkage normalizes as "adaptive_running" with the same shrinkage"""
    sqrt = train(make_layer(mean_type, tensor_shrinkage=theta, **SQRTS), 4)
    adaptive = train(make_layer(mean_type, tensor_shrinkage=theta, **ADAS), 4)
    X = random_spd(20, 99)
    assert_close(sqrt(X), adaptive(X), rtol=1e-7, atol=1e-7)


def test_sqrt_full_shrinkage_is_the_scalar_normalization():
    """theta = 1: the scalar tensor format (trace), in training and in inference"""
    sqrt = make_layer(tensor_shrinkage=1.0, **SQRTS)
    scalar = make_layer(tensor_format="scalar", tensor_scalar_mode="trace")
    for k in range(4):
        X = random_spd(12, k)
        assert_close(sqrt(X), scalar(X))
    sqrt.eval(), scalar.eval()
    X = random_spd(20, 99)
    assert_close(sqrt(X), scalar(X))


@pytest.mark.parametrize("options", [ADAS, SQRTS])
def test_skl_full_shrinkage_is_the_scalar_normalization_of_dispersion_dim(options):
    """For the mean "geometric_arithmetic_harmonic", theta = 1 is the scalar tensor format of dispersion dim"""
    shrunk = make_layer(SKL, tensor_shrinkage=1.0, **options)
    scalar = make_layer(SKL, tensor_format="scalar", tensor_scalar_mode="dim")
    for k in range(4):
        X = random_spd(12, k)
        assert_close(shrunk(X), scalar(X))
    shrunk.eval(), scalar.eval()
    X = random_spd(20, 99)
    assert_close(shrunk(X), scalar(X))


@pytest.mark.parametrize(
    "mean_type, options, expected",
    [(AI, ADAS, False), (SKL, ADAS, True), (AI, SQRTS, True), (SKL, SQRTS, True)],
)
def test_running_scalar_variance_only_when_needed(mean_type, options, expected):
    """running_shrinkVar is a buffer only when the scalar variance is not the trace of the running covariance:
    the state of the other layers does not change, and it is saved and reloaded"""
    layer = train(make_layer(mean_type, tensor_shrinkage=0.5, **options), 3)
    assert ("running_shrinkVar" in layer.state_dict()) == expected
    other = make_layer(mean_type, tensor_shrinkage=0.5, **options)
    other.load_state_dict(layer.state_dict())
    other.eval()
    X = random_spd(20, 99)
    assert_close(other(X), layer(X))


@pytest.mark.parametrize("mean_type", [AI, SKL])
def test_reestimate_sets_the_scalar_variance(mean_type):
    layer = train(make_layer(mean_type, tensor_shrinkage=0.5, **SQRTS), 3)
    X = random_spd(400, 7)
    statistics.reestimate_layer(layer, list(X.split(50)), "all")
    expected = layer._shrink_variance(layer.fisher_vec_fun(X, layer.running_mean))
    assert_close(layer.running_shrinkVar, expected)


def test_sqrt_shrinkage_needs_realignment():
    with pytest.raises(AssertionError, match="tensor_realign_every"):
        make_layer(tensor_shrinkage=0.5, **FULL, tensor_full_mode="sqrt")
