import pytest
import torch
from torch.testing import assert_close

import yetanotherspdnet.functions.spd_geometries.affine_invariant as affine_invariant
import yetanotherspdnet.functions.spd_geometries.log_euclidean as log_euclidean
import yetanotherspdnet.functions.spd_linalg as spd_linalg
from utils import is_spd
from yetanotherspdnet.random.spd import random_SPD


@pytest.fixture(scope="module")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def dtype():
    return torch.float64


@pytest.fixture(scope="function")
def generator(device):
    generator = torch.Generator(device=device)
    generator.manual_seed(777)
    return generator


def random_symmetric(shape, n_features, device, dtype, generator):
    data = torch.randn(
        *shape, n_features, n_features, device=device, dtype=dtype, generator=generator
    )
    return spd_linalg.symmetrize(data)


def random_weights(shape, device, dtype, generator):
    weights = torch.rand(*shape, device=device, dtype=dtype, generator=generator)
    return weights / weights.sum(dim=-1, keepdim=True)


class TestSymCoordinates:
    """
    Test suite for orthonormal coordinates of symmetric matrices
    """

    @pytest.mark.parametrize("n_features", [1, 2, 7])
    def test_round_trip(self, n_features, device, dtype, generator):
        data = random_symmetric((4, 3), n_features, device, dtype, generator)
        coordinates = spd_linalg.sym_matrix_to_coordinates(data)
        assert coordinates.shape == (4, 3, n_features * (n_features + 1) // 2)
        assert_close(
            spd_linalg.sym_coordinates_to_matrix(coordinates, n_features), data
        )

    @pytest.mark.parametrize("n_features", [2, 7])
    def test_isometry(self, n_features, device, dtype, generator):
        """
        <coords(A), coords(B)> = tr(AB)
        """
        data1 = random_symmetric((5,), n_features, device, dtype, generator)
        data2 = random_symmetric((5,), n_features, device, dtype, generator)
        inner = torch.sum(
            spd_linalg.sym_matrix_to_coordinates(data1)
            * spd_linalg.sym_matrix_to_coordinates(data2),
            dim=-1,
        )
        assert_close(inner, torch.einsum("bij,bji->b", data1, data2))

    def test_gradcheck(self, device, dtype, generator):
        coordinates = torch.randn(
            2, 6, device=device, dtype=dtype, generator=generator, requires_grad=True
        )
        assert torch.autograd.gradcheck(
            lambda x: spd_linalg.sym_coordinates_to_matrix(x, 3), (coordinates,)
        )
        data = random_symmetric((2,), 3, device, dtype, generator).requires_grad_(True)
        assert torch.autograd.gradcheck(spd_linalg.sym_matrix_to_coordinates, (data,))
        assert torch.autograd.gradcheck(
            lambda x: spd_linalg.SymMatrixToCoordinates.apply(spd_linalg.symmetrize(x)),
            (data,),
        )

    @pytest.mark.parametrize("shape", [(), (5,), (4, 3)])
    @pytest.mark.parametrize("n_features", [1, 2, 7])
    def test_manual_matches_autograd(
        self, shape, n_features, device, dtype, generator, capsys
    ):
        """
        Same output and gradient, g_ij / sqrt(2) at (i, j) and (j, i)
        """
        data = random_symmetric(shape, n_features, device, dtype, generator)
        data_manual = data.clone().requires_grad_(True)
        data_auto = data.clone().requires_grad_(True)
        manual = spd_linalg.SymMatrixToCoordinates.apply(data_manual)
        auto = spd_linalg.sym_matrix_to_coordinates(data_auto)
        assert_close(manual, auto)
        grad = torch.randn(auto.shape, device=device, dtype=dtype, generator=generator)
        manual.backward(grad)
        auto.backward(grad)
        assert_close(data_manual.grad, data_auto.grad)
        assert_close(data_manual.grad, data_manual.grad.mT)
        assert capsys.readouterr().out == ""

    def test_float32_matches_float64(self, device, dtype, generator):
        data = random_symmetric((5,), 7, device, torch.float32, generator)
        grad = torch.randn(5, 28, device=device, generator=generator)
        results = []
        for precision in (torch.float32, dtype):
            x = data.detach().to(precision).requires_grad_(True)
            output = spd_linalg.SymMatrixToCoordinates.apply(x)
            output.backward(grad.to(precision))
            assert output.dtype == x.grad.dtype == precision
            results.append((output.detach().double(), x.grad.double()))
        for value32, value64 in zip(*results, strict=True):
            assert_close(value32, value64, rtol=1e-6, atol=1e-6)


class TestAffineInvariantCoordinates:
    """
    Test suite for the affine-invariant logarithm and exponential in coordinates
    """

    @pytest.mark.parametrize("n_features, cond", [(2, 10), (8, 100)])
    def test_round_trip(self, n_features, cond, device, dtype, generator):
        reference = random_SPD(
            n_features, cond=cond, device=device, dtype=dtype, generator=generator
        )
        data = random_SPD(
            n_features, 10, cond=cond, device=device, dtype=dtype, generator=generator
        )
        coordinates = affine_invariant.affine_invariant_log_coordinates(data, reference)
        assert coordinates.shape == (10, n_features * (n_features + 1) // 2)
        back = affine_invariant.affine_invariant_exp_coordinates(coordinates, reference)
        assert is_spd(back)
        assert_close(back, data)

    def test_identity_reference(self, device, dtype, generator):
        data = random_SPD(
            5, 10, cond=100, device=device, dtype=dtype, generator=generator
        )
        identity = torch.eye(5, device=device, dtype=dtype)
        assert_close(
            affine_invariant.affine_invariant_log_coordinates(data, identity),
            spd_linalg.sym_matrix_to_coordinates(spd_linalg.logm_SPD(data)[0]),
        )

    def test_riemannian_inner_product(self, device, dtype, generator):
        """
        <coords_G(A), coords_G(B)> = tr(G^-1 Log_G(A) G^-1 Log_G(B))
        """
        reference = random_SPD(
            4, cond=50, device=device, dtype=dtype, generator=generator
        )
        data1 = random_SPD(
            4, 6, cond=50, device=device, dtype=dtype, generator=generator
        )
        data2 = random_SPD(
            4, 6, cond=50, device=device, dtype=dtype, generator=generator
        )
        inner = torch.sum(
            affine_invariant.affine_invariant_log_coordinates(data1, reference)
            * affine_invariant.affine_invariant_log_coordinates(data2, reference),
            dim=-1,
        )
        reference_inv = torch.linalg.inv(reference)
        log1 = affine_invariant.affine_invariant_log(reference, data1)
        log2 = affine_invariant.affine_invariant_log(reference, data2)
        expected = torch.einsum(
            "ij,bjk,kl,bli->b", reference_inv, log1, reference_inv, log2
        )
        assert_close(inner, expected)

    def test_batched_reference(self, device, dtype, generator):
        """
        One reference point per matrix gives the same result as a loop
        """
        references = random_SPD(
            4, 6, cond=50, device=device, dtype=dtype, generator=generator
        )
        data = random_SPD(
            4, 6, cond=50, device=device, dtype=dtype, generator=generator
        )
        batched = affine_invariant.affine_invariant_log_coordinates(data, references)
        looped = torch.stack(
            [
                affine_invariant.affine_invariant_log_coordinates(
                    data[i], references[i]
                )
                for i in range(6)
            ]
        )
        assert_close(batched, looped)
        assert_close(
            affine_invariant.affine_invariant_exp_coordinates(batched, references), data
        )


def test_log_coordinates_finite_gradient_identity(device, dtype):
    """
    Identity data and reference have repeated eigenvalues: the gradient must stay finite
    """
    data = torch.eye(3, device=device, dtype=dtype).repeat(4, 1, 1).requires_grad_(True)
    reference = torch.eye(3, device=device, dtype=dtype).requires_grad_(True)
    coordinates = affine_invariant.affine_invariant_log_coordinates(data, reference)
    (coordinates**2).sum().backward()
    assert torch.isfinite(data.grad).all()
    assert torch.isfinite(reference.grad).all()


class TestAffineInvariantDistance:
    """
    Test suite for the affine-invariant distance
    """

    def test_pairwise_shape_and_symmetry(self, device, dtype, generator):
        data = random_SPD(
            4, 7, cond=100, device=device, dtype=dtype, generator=generator
        )
        distances = affine_invariant.affine_invariant_distance(
            data[:, None], data[None, :]
        )
        assert distances.shape == (7, 7)
        assert_close(distances, distances.T)
        assert_close(
            torch.diagonal(distances), torch.zeros(7, device=device, dtype=dtype)
        )

    def test_matches_log_coordinates_norm(self, device, dtype, generator):
        data = random_SPD(
            5, 2, cond=100, device=device, dtype=dtype, generator=generator
        )
        distance = affine_invariant.affine_invariant_distance(data[0], data[1])
        coordinates = affine_invariant.affine_invariant_log_coordinates(
            data[1], data[0]
        )
        assert_close(distance, torch.linalg.norm(coordinates))

    def test_congruence_invariance(self, device, dtype, generator):
        data = random_SPD(
            5, 2, cond=100, device=device, dtype=dtype, generator=generator
        )
        matrix = torch.randn(5, 5, device=device, dtype=dtype, generator=generator)
        transformed = matrix @ data @ matrix.T
        assert_close(
            affine_invariant.affine_invariant_distance(data[0], data[1]),
            affine_invariant.affine_invariant_distance(transformed[0], transformed[1]),
        )

    def test_gradcheck(self, device, dtype, generator):
        data = random_SPD(
            3, 2, cond=10, device=device, dtype=dtype, generator=generator
        )
        point1 = data[0].clone().requires_grad_(True)
        point2 = data[1].clone().requires_grad_(True)
        # inputs are symmetrized: gradcheck perturbs entries one by one
        assert torch.autograd.gradcheck(
            lambda a, b: affine_invariant.affine_invariant_distance_squared(
                spd_linalg.symmetrize(a), spd_linalg.symmetrize(b)
            ),
            (point1, point2),
        )


class TestLogEuclideanWeightedMean:
    """
    Test suite for weighted log-Euclidean means
    """

    def test_uniform_weights(self, device, dtype, generator):
        data = random_SPD(
            4, 6, cond=100, device=device, dtype=dtype, generator=generator
        )
        weights = torch.full((1, 6), 1 / 6, device=device, dtype=dtype)
        assert_close(
            log_euclidean.log_euclidean_weighted_mean(data, weights)[0],
            log_euclidean.log_euclidean_mean(data),
        )

    def test_one_hot_weights(self, device, dtype, generator):
        data = random_SPD(
            4, 6, cond=100, device=device, dtype=dtype, generator=generator
        )
        weights = torch.eye(6, device=device, dtype=dtype)
        assert_close(log_euclidean.log_euclidean_weighted_mean(data, weights), data)


class TestAffineInvariantWeightedMean:
    """
    Test suite for weighted affine-invariant (Karcher) means
    """

    def test_shape_and_spd(self, device, dtype, generator):
        data = random_SPD(
            4, 2 * 6, cond=100, device=device, dtype=dtype, generator=generator
        )
        data = data.reshape(2, 6, 4, 4)
        weights = random_weights((2, 3, 6), device, dtype, generator)
        mean = affine_invariant.affine_invariant_weighted_mean(data, weights)
        assert mean.shape == (2, 3, 4, 4)
        assert is_spd(mean)

    def test_one_hot_weights(self, device, dtype, generator):
        data = random_SPD(
            4, 6, cond=100, device=device, dtype=dtype, generator=generator
        )
        weights = torch.eye(6, device=device, dtype=dtype)
        assert_close(
            affine_invariant.affine_invariant_weighted_mean(data, weights), data
        )

    def test_uniform_weights(self, device, dtype, generator):
        data = random_SPD(
            4, 6, cond=20, device=device, dtype=dtype, generator=generator
        )
        weights = torch.full((1, 6), 1 / 6, device=device, dtype=dtype)
        assert_close(
            affine_invariant.affine_invariant_weighted_mean(data, weights, 20)[0],
            affine_invariant.affine_invariant_mean(data, 50),
        )

    def test_optimality(self, device, dtype, generator):
        """
        At the weighted Karcher mean M, sum_t w_t Log_M(P_t) = 0
        """
        data = random_SPD(
            4, 6, cond=20, device=device, dtype=dtype, generator=generator
        )
        weights = random_weights((3, 6), device, dtype, generator)
        mean = affine_invariant.affine_invariant_weighted_mean(data, weights, 20)
        gradient = torch.einsum(
            "st,stk->sk",
            weights,
            affine_invariant.affine_invariant_log_coordinates(
                data[None], mean[:, None]
            ),
        )
        assert_close(gradient, torch.zeros_like(gradient))

    @pytest.mark.parametrize("cond", [1e3, 1e5])
    def test_convergence_ill_conditioned(self, cond, device, dtype, generator):
        """
        Spread, ill-conditioned data: a fixed full step oscillates, the adaptive one converges
        """
        data = random_SPD(
            6, 24, cond=cond, device=device, dtype=dtype, generator=generator
        )
        weights = torch.softmax(
            3 * torch.randn(24, 24, device=device, dtype=dtype, generator=generator),
            dim=-1,
        )
        mean = affine_invariant.affine_invariant_weighted_mean(data, weights, 40)
        gradient = torch.einsum(
            "st,stk->sk",
            weights,
            affine_invariant.affine_invariant_log_coordinates(
                data[None], mean[:, None]
            ),
        )
        assert gradient.norm(dim=-1).max() < 1e-3

    def test_congruence_equivariance(self, device, dtype, generator):
        data = random_SPD(
            4, 6, cond=20, device=device, dtype=dtype, generator=generator
        )
        weights = random_weights((3, 6), device, dtype, generator)
        matrix = torch.randn(4, 4, device=device, dtype=dtype, generator=generator)
        mean = affine_invariant.affine_invariant_weighted_mean(data, weights, 20)
        mean_transformed = affine_invariant.affine_invariant_weighted_mean(
            matrix @ data @ matrix.T, weights, 20
        )
        assert_close(mean_transformed, matrix @ mean @ matrix.T)

    def test_gradcheck(self, device, dtype, generator):
        data = random_SPD(3, 4, cond=5, device=device, dtype=dtype, generator=generator)
        data.requires_grad_(True)
        weights = random_weights((2, 4), device, dtype, generator).requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda x, w: affine_invariant.affine_invariant_weighted_mean(
                spd_linalg.symmetrize(x), w, 3
            ),
            (data, weights),
        )

    def test_finite_gradient_repeated_eigenvalues(self, device, dtype):
        """
        Identity tokens (e.g. padding) have repeated eigenvalues: the gradient must stay finite
        """
        data = (
            torch.eye(3, device=device, dtype=dtype)
            .repeat(5, 1, 1)
            .requires_grad_(True)
        )
        weights = torch.full(
            (5, 5), 0.2, device=device, dtype=dtype, requires_grad=True
        )
        affine_invariant.affine_invariant_weighted_mean(data, weights).sum().backward()
        assert torch.isfinite(data.grad).all()
        assert torch.isfinite(weights.grad).all()
