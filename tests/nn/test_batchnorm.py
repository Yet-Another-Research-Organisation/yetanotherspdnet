import pytest
import torch
from torch.testing import assert_close

import yetanotherspdnet.nn.batchnorm as batchnorm
from utils import is_spd, is_symmetric
from yetanotherspdnet.functions.spd_geometries.affine_invariant import (
    affine_invariant_mean,
    affine_invariant_std_scalar,
)
from yetanotherspdnet.functions.spd_geometries.affine_invariant_gevd import (
    affine_invariant_mean_gevd,
)
from yetanotherspdnet.functions.spd_geometries.euclidean import arithmetic_mean
from yetanotherspdnet.functions.spd_geometries.kullback_leibler import harmonic_mean
from yetanotherspdnet.functions.spd_geometries.kullback_leibler_symmetrized import (
    geometric_arithmetic_harmonic_mean,
)
from yetanotherspdnet.functions.spd_geometries.log_euclidean import log_euclidean_mean
from yetanotherspdnet.random.spd import random_SPD


def _skip_unsupported_transport(norm_and_bias_mode, mean_type, use_autograd=True):
    """Parallel transport + autograd is rejected for the AI and log-Euclidean
    means (NaN autograd gradients at the identity bias), see
    TestParallelTransportAutograd."""
    if (
        norm_and_bias_mode == "parallel_transport"
        and use_autograd
        and mean_type in ("affine_invariant", "log_euclidean")
    ):
        pytest.skip("parallel transport with autograd unsupported for this mean")


class TestBatchNormSPDMean:
    """
    Test suite for BatchNormSPDMean module
    """

    @pytest.mark.parametrize("n_features", [100])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    @pytest.mark.parametrize("use_autograd", [False, True])
    def test_initialization(
        self,
        n_features,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        use_autograd,
        device,
        dtype,
    ):
        """
        Test that initialization goes as expected
        """
        _skip_unsupported_transport(norm_and_bias_mode, mean_type, use_autograd)
        momentum = 0.1
        layer = batchnorm.BatchNormSPDMean(
            n_features,
            mean_type,
            mean_options,
            momentum=momentum,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=momentum,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )

        assert layer.n_features == n_features
        assert layer.mean_type == mean_type
        assert layer.mean_options == mean_options
        assert layer.momentum == momentum
        assert layer.norm_strategy == norm_strategy
        assert layer.minibatch_momentum == momentum
        assert layer.use_autograd == use_autograd
        assert layer.device.type == device.type
        assert layer.dtype == dtype
        # check that we have one and only one parameter
        assert len(list(layer.parameters())) == 1
        assert is_spd(layer.Covbias)
        assert_close(layer.Covbias, torch.eye(n_features, device=device, dtype=dtype))

        # TODO: add check that the correct inner functions are selected

    @pytest.mark.parametrize("n_matrices", [10])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 30}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_forward_pass(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        use_autograd,
        device,
        dtype,
        generator,
    ):
        """
        Test that forward pass returns correct shape, etc.
        and that the output is actually normalized and biased as expected
        """
        _skip_unsupported_transport(norm_and_bias_mode, mean_type, use_autograd)
        momentum = 0.1
        layer = batchnorm.BatchNormSPDMean(
            n_features,
            mean_type,
            mean_options,
            momentum=momentum,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=momentum,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        output = layer(X)

        assert is_spd(layer.Covbias)
        assert_close(layer.Covbias, torch.eye(n_features, device=device, dtype=dtype))

        assert output.shape == X.shape
        assert output.dtype == X.dtype
        assert output.device == X.device
        assert is_spd(output)

        # check output normalization and bias
        if norm_strategy == "minibatch":
            return  # if minibatch, no checking mean output
        # TODO: would be better to perform this test with layer.Covbias not equal to identity
        if mean_type == "affine_invariant" and mean_options is not None:
            # for affine-invariant mean, we can do this check only if good quality estimation, i.e.,
            # a sufficient number of iterations
            G_output = affine_invariant_mean(output, n_iterations=30)
            if norm_and_bias_mode == "whitening":
                assert_close(G_output, layer.Covbias @ layer.Covbias)
            elif norm_and_bias_mode == "parallel_transport":
                assert_close(G_output, layer.Covbias)
        if mean_type == "affine_invariant_gevd" and mean_options is not None:
            # for affine-invariant mean, we can do this check only if good quality estimation, i.e.,
            # a sufficient number of iterations
            G_output = affine_invariant_mean_gevd(output, n_iterations=30)
            if norm_and_bias_mode == "whitening":
                assert_close(
                    G_output, layer.Covbias @ layer.Covbias, atol=1e-3, rtol=1e-3
                )
            elif norm_and_bias_mode == "parallel_transport":
                assert_close(G_output, layer.Covbias, atol=1e-3, rtol=1e-3)
        elif mean_type == "log_euclidean":
            # This work only when norm_and_bias_mode is "parallel_transport"
            if norm_and_bias_mode == "parallel_transport":
                G_output = log_euclidean_mean(output)
                assert_close(G_output, layer.Covbias)
        elif mean_type == "arithmetic":
            G_output = arithmetic_mean(output)
            if norm_and_bias_mode == "whitening":
                assert_close(G_output, layer.Covbias @ layer.Covbias)
            elif norm_and_bias_mode == "parallel_transport":
                assert_close(G_output, layer.Covbias)
        elif mean_type == "harmonic":
            G_output = harmonic_mean(output)
            if norm_and_bias_mode == "whitening":
                assert_close(G_output, layer.Covbias @ layer.Covbias)
            elif norm_and_bias_mode == "parallel_transport":
                assert_close(G_output, layer.Covbias)
        elif mean_type == "geometric_arithmetic_harmonic":
            G_output = geometric_arithmetic_harmonic_mean(output)
            if norm_and_bias_mode == "whitening":
                assert_close(G_output, layer.Covbias @ layer.Covbias)
            elif norm_and_bias_mode == "parallel_transport":
                assert_close(G_output, layer.Covbias)

    @pytest.mark.parametrize("n_matrices", [10])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    def test_both_modes_give_same_result(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        device,
        dtype,
        generator,
    ):
        """
        Test that both autograd and manual gradient yield same output
        """
        _skip_unsupported_transport(norm_and_bias_mode, mean_type)
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        layer_manual = batchnorm.BatchNormSPDMean(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=False,
            device=device,
            dtype=dtype,
        )

        layer_auto = batchnorm.BatchNormSPDMean(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=True,
            device=device,
            dtype=dtype,
        )

        output_manual = layer_manual(X)
        output_auto = layer_auto(X)

        assert_close(output_manual, output_auto)

    @pytest.mark.parametrize("n_matrices", [10])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_backward_pass(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        use_autograd,
        device,
        dtype,
        generator,
    ):
        """
        Test that backward pass works and updates gradients
        """
        _skip_unsupported_transport(norm_and_bias_mode, mean_type, use_autograd)
        layer = batchnorm.BatchNormSPDMean(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        X.requires_grad = True

        output = layer(X)
        loss = torch.norm(output)
        loss.backward()

        # check input gradient
        assert X.grad is not None
        assert X.grad.shape == X.shape
        assert not torch.isnan(X.grad).any()
        assert not torch.isinf(X.grad).any()
        assert is_symmetric(X.grad)
        # check Covbias gradient
        original_bias = layer.parametrizations.Covbias.original
        assert original_bias.grad is not None
        assert original_bias.grad.shape == layer.Covbias.shape
        assert not torch.isnan(original_bias.grad).any()
        assert not torch.isinf(original_bias.grad).any()
        assert is_symmetric(original_bias.grad)

    @pytest.mark.parametrize("n_matrices", [10])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_parameter_update(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        use_autograd,
        device,
        dtype,
        generator,
    ):
        """
        Test that parameters can be updated via optimization
        """
        _skip_unsupported_transport(norm_and_bias_mode, mean_type, use_autograd)
        layer = batchnorm.BatchNormSPDMean(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        # store initial Covbias
        initial_Covbias = layer.Covbias.clone().detach()

        # Forward + backward + update
        output = layer(X)
        loss = output.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Check that Covbias changed
        assert not torch.allclose(layer.Covbias, initial_Covbias)

    @pytest.mark.parametrize("n_matrices", [10])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    def test_both_modes_give_same_gradient(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        device,
        dtype,
        generator,
    ):
        """
        Test that both autograd and manual modes yield same gradient
        """
        _skip_unsupported_transport(norm_and_bias_mode, mean_type)
        layer_manual = batchnorm.BatchNormSPDMean(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=False,
            device=device,
            dtype=dtype,
        )

        layer_auto = batchnorm.BatchNormSPDMean(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=True,
            device=device,
            dtype=dtype,
        )
        X1 = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        X2 = X1.clone()
        X1.requires_grad = True
        X2.requires_grad = True

        # Forward + backward + update
        output_manual = layer_manual(X1)
        loss_manual = output_manual.sum()
        loss_manual.backward()

        output_auto = layer_auto(X2)
        loss_auto = output_auto.sum()
        loss_auto.backward()

        # check input gradients
        assert_close(X1.grad, X2.grad, rtol=1e-6, atol=1e-6)
        # check Covbias gradient
        # due to parametrization, gradient not directly on layer.weight
        original_bias1 = layer_manual.parametrizations.Covbias.original
        original_bias2 = layer_auto.parametrizations.Covbias.original
        assert_close(original_bias1.grad, original_bias2.grad)

    @pytest.mark.parametrize("n_features", [100])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_dynamic_parametrization_initialization(
        self,
        n_features,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        norm_strategy,
        minibatch_mode,
        parametrization,
        use_autograd,
        device,
        dtype,
    ):
        """
        Test that dynamic parametrization is initialized as expected, i.e.,
        that initial tangent vector is zero
        """
        _skip_unsupported_transport(norm_and_bias_mode, mean_type, use_autograd)
        layer = batchnorm.BatchNormSPDMean(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode="dynamic",
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        Covbias_tangent = layer.parametrizations.Covbias.original
        assert_close(
            Covbias_tangent,
            torch.zeros((n_features, n_features), device=device, dtype=dtype),
        )
        assert_close(layer.Covbias, layer.spd_parametrization.reference_point)

    @pytest.mark.parametrize("n_matrices", [10])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_dynamic_parametrization_ref_update(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        norm_strategy,
        minibatch_mode,
        parametrization,
        use_autograd,
        device,
        dtype,
        generator,
    ):
        """
        Test that reference point is updated as expected
        """
        _skip_unsupported_transport(norm_and_bias_mode, mean_type, use_autograd)
        layer = batchnorm.BatchNormSPDMean(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode="dynamic",
            n_steps_ref_update=2,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        layer.train()
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
        layer.register_optimizer_hook(optimizer)

        initial_ref = layer.spd_parametrization.reference_point.clone().detach()

        # first time going through the layer
        X1 = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        # Forward + backward + update
        optimizer.zero_grad()
        output = layer(X1)
        # check current_ref_step is correct
        assert layer.current_ref_step == 1
        loss = output.sum()
        loss.backward()
        optimizer.step()

        assert_close(layer.spd_parametrization.reference_point, initial_ref)

        # second time going through the layer
        X2 = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        # Forward + backward + update
        optimizer.zero_grad()
        output = layer(X2)
        # check current_ref_step is correct
        assert layer.current_ref_step == 2
        loss = output.sum()
        loss.backward()
        optimizer.step()

        # Check that reference_point changed, tangent vector and current_ref_step re-initialized
        assert not torch.allclose(
            layer.spd_parametrization.reference_point, initial_ref
        )
        assert_close(
            layer.parametrizations.Covbias.original,
            torch.zeros((n_features, n_features), dtype=dtype, device=device),
        )
        assert layer.current_ref_step == 0

    @pytest.mark.parametrize("n_features", [100])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_repr_and_str(
        self,
        n_features,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        use_autograd,
        device,
        dtype,
    ):
        """
        Test string representations
        """
        _skip_unsupported_transport(norm_and_bias_mode, mean_type, use_autograd)
        layer = batchnorm.BatchNormSPDMean(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )

        repr_str = repr(layer)
        str_str = str(layer)

        assert f"n_features={n_features}" in repr_str
        assert f"mean_type={mean_type}" in repr_str
        assert f"mean_options={mean_options}" in repr_str
        assert f"momentum={0.1}" in repr_str
        assert f"norm_and_bias_mode={norm_and_bias_mode}" in repr_str
        assert f"norm_strategy={norm_strategy}" in repr_str
        assert f"minibatch_mode={minibatch_mode}" in repr_str
        assert f"minibatch_momentum={0.1}" in repr_str
        assert f"device={device}" in repr_str
        assert f"dtype={dtype}" in repr_str
        assert f"use_autograd={use_autograd}" in repr_str
        assert repr_str == str_str

    @pytest.mark.parametrize("n_features", [100])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_module_mode(
        self,
        n_features,
        mean_type,
        mean_options,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        use_autograd,
        device,
        dtype,
    ):
        """
        Test that module respects train/eval mode
        """
        layer = batchnorm.BatchNormSPDMean(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )

        # Should work in both modes
        layer.train()
        assert layer.training is True

        layer.eval()
        assert layer.training is False


class TestBatchNormSPDMeanScalarVariance:
    """
    Test suite for BatchNormSPDMeanScalarVariance module
    """

    @pytest.mark.parametrize("n_features", [100])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
            ("affine_invariant_gevd", None),
            ("adaptive_geometric_arithmetic_harmonic", None),
        ],
    )
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    @pytest.mark.parametrize("use_autograd", [False, True])
    def test_initialization(
        self,
        n_features,
        mean_type,
        mean_options,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        use_autograd,
        device,
        dtype,
    ):
        """
        Test that initialization goes as expected
        """
        momentum = 0.1
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=momentum,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=momentum,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )

        assert layer.n_features == n_features
        assert layer.mean_type == mean_type
        assert layer.mean_options == mean_options
        assert layer.momentum == momentum
        assert layer.norm_strategy == norm_strategy
        assert layer.minibatch_momentum == momentum
        assert layer.use_autograd == use_autograd
        assert layer.device == device
        assert layer.dtype == dtype
        # Covbias and stdScalarbias (+ the learnable t of the adaptive GAH mean)
        n_parameters = 3 if mean_type == "adaptive_geometric_arithmetic_harmonic" else 2
        assert len(list(layer.parameters())) == n_parameters
        assert is_spd(layer.Covbias)
        assert_close(layer.Covbias, torch.eye(n_features, device=device, dtype=dtype))
        assert layer.stdScalarbias > 0
        assert_close(layer.stdScalarbias, torch.tensor(1.0, device=device, dtype=dtype))

        # TODO: add check that the correct inner functions are selected

    @pytest.mark.parametrize("n_matrices", [10])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 30}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
            ("affine_invariant_gevd", None),
            ("adaptive_geometric_arithmetic_harmonic", None),
        ],
    )
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_forward_pass(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        use_autograd,
        device,
        dtype,
        generator,
    ):
        """
        Test that forward pass returns correct shape, etc.
        and that the output is actually normalized and biased as expected
        """
        momentum = 0.1
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=momentum,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=momentum,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        output = layer(X)

        assert is_spd(layer.Covbias)
        assert_close(layer.Covbias, torch.eye(n_features, device=device, dtype=dtype))

        assert output.shape == X.shape
        assert output.dtype == X.dtype
        assert output.device == X.device
        assert is_spd(output)

        # check output normalization and bias
        if norm_strategy == "minibatch":
            return  # if minibatch, no checking mean output
        # TODO: would be better to perform this test with layer.Covbias not equal to identity
        if mean_type == "affine_invariant" and mean_options is not None:
            # for affine-invariant mean, we can do this check only if good quality estimation, i.e.,
            # a sufficient number of iterations
            G_output = affine_invariant_mean(output, n_iterations=30)
            std_output = affine_invariant_std_scalar(output, G_output)
            assert_close(G_output, layer.Covbias @ layer.Covbias)
            assert_close(std_output, torch.tensor(1.0, device=device, dtype=dtype))
        # As is, this test only makes sens for affine-invariant geometry
        # it is approximate for others
        elif mean_type == "log_euclidean":
            # G_output = log_euclidean_mean(output)
            # assert_close(G_output, layer.Covbias @ layer.Covbias)
            pass
        elif mean_type == "arithmetic":
            # G_output = arithmetic_mean(output)
            # assert_close(G_output, layer.Covbias @ layer.Covbias)
            pass
        elif mean_type == "harmonic":
            # G_output = harmonic_mean(output)
            # assert_close(G_output, layer.Covbias @ layer.Covbias)
            pass
        elif mean_type == "geometric_arithmetic_harmonic":
            # G_output = geometric_arithmetic_harmonic_mean(output)
            # assert_close(G_output, layer.Covbias @ layer.Covbias)
            pass

    @pytest.mark.parametrize("n_matrices", [10])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
            ("affine_invariant_gevd", None),
            ("adaptive_geometric_arithmetic_harmonic", None),
        ],
    )
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    def test_both_modes_give_same_result(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        device,
        dtype,
        generator,
    ):
        """
        Test that both autograd and manual modes have same forward output
        """
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        layer_manual = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=False,
            device=device,
            dtype=dtype,
        )

        layer_auto = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            use_autograd=True,
            device=device,
            dtype=dtype,
        )

        output_manual = layer_manual(X)
        output_auto = layer_auto(X)

        assert_close(output_manual, output_auto)

    @pytest.mark.parametrize("n_matrices", [10])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
            ("affine_invariant_gevd", None),
            ("adaptive_geometric_arithmetic_harmonic", None),
        ],
    )
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_backward_pass(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        use_autograd,
        device,
        dtype,
        generator,
    ):
        """
        Test that backward pass works and updates gradients
        """
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        X.requires_grad = True

        output = layer(X)
        loss = torch.norm(output)
        loss.backward()

        # check input gradient
        assert X.grad is not None
        assert X.grad.shape == X.shape
        assert not torch.isnan(X.grad).any()
        assert not torch.isinf(X.grad).any()
        assert is_symmetric(X.grad)
        # check Covbias gradient
        original_Covbias = layer.parametrizations.Covbias.original
        assert original_Covbias.grad is not None
        assert original_Covbias.grad.shape == layer.Covbias.shape
        assert not torch.isnan(original_Covbias.grad).any()
        assert not torch.isinf(original_Covbias.grad).any()
        assert is_symmetric(original_Covbias.grad)
        # check stdScalarbias gradient
        original_stdScalarbias = layer.parametrizations.stdScalarbias.original
        assert original_stdScalarbias.grad is not None
        assert original_stdScalarbias.grad.shape == layer.stdScalarbias.shape
        assert not torch.isnan(original_stdScalarbias.grad)
        assert not torch.isinf(original_stdScalarbias.grad)

    @pytest.mark.parametrize("n_matrices", [10])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
            ("affine_invariant_gevd", None),
            ("adaptive_geometric_arithmetic_harmonic", None),
        ],
    )
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_parameter_update(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        use_autograd,
        device,
        dtype,
        generator,
    ):
        """
        Test that parameters can be updated via optimization
        """
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        # store initial Covbias and stdScalarbias
        initial_Covbias = layer.Covbias.clone().detach()
        initial_stdScalarbias = layer.stdScalarbias.clone().detach()

        # Forward + backward + update
        output = layer(X)
        loss = output.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Check that Covbias and stdScalarbias changed
        assert not torch.allclose(layer.Covbias, initial_Covbias)
        assert not torch.allclose(layer.stdScalarbias, initial_stdScalarbias)

    @pytest.mark.parametrize("n_matrices", [10])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
            ("affine_invariant_gevd", None),
            ("adaptive_geometric_arithmetic_harmonic", None),
        ],
    )
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    def test_both_modes_give_same_gradient(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        device,
        dtype,
        generator,
    ):
        """
        Test that both autograd and manual modes yield same gradient
        """
        layer_manual = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=False,
            device=device,
            dtype=dtype,
        )

        layer_auto = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=True,
            device=device,
            dtype=dtype,
        )
        X1 = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        X2 = X1.clone()
        X1.requires_grad = True
        X2.requires_grad = True

        # Forward + backward + update
        output_manual = layer_manual(X1)
        loss_manual = output_manual.sum()
        loss_manual.backward()

        output_auto = layer_auto(X2)
        loss_auto = output_auto.sum()
        loss_auto.backward()

        # check input gradients
        assert_close(X1.grad, X2.grad, rtol=1e-6, atol=1e-6)
        # check Covbias gradient
        # due to parametrization, gradient not directly on layer.weight
        original_Covbias1 = layer_manual.parametrizations.Covbias.original
        original_Covbias2 = layer_auto.parametrizations.Covbias.original
        assert_close(original_Covbias1.grad, original_Covbias2.grad)
        # check stdScalarbias gradient
        original_stdbias1 = layer_manual.parametrizations.stdScalarbias.original
        original_stdbias2 = layer_auto.parametrizations.stdScalarbias.original
        assert_close(original_stdbias1, original_stdbias2)

    @pytest.mark.parametrize("n_features", [100])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
            ("affine_invariant_gevd", None),
            ("adaptive_geometric_arithmetic_harmonic", None),
        ],
    )
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_dynamic_parametrization_initialization(
        self,
        n_features,
        mean_type,
        mean_options,
        norm_strategy,
        minibatch_mode,
        parametrization,
        use_autograd,
        device,
        dtype,
    ):
        """
        Test that dynamic parametrization is initialized as expected, i.e.,
        that initial tangent vector is zero
        """
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode="dynamic",
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        Covbias_tangent = layer.parametrizations.Covbias.original
        assert_close(
            Covbias_tangent,
            torch.zeros((n_features, n_features), device=device, dtype=dtype),
        )
        assert_close(layer.Covbias, layer.spd_parametrization.reference_point)

    @pytest.mark.parametrize("n_matrices", [10])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
            ("affine_invariant_gevd", None),
            ("adaptive_geometric_arithmetic_harmonic", None),
        ],
    )
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_dynamic_parametrization_ref_update(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_strategy,
        minibatch_mode,
        parametrization,
        use_autograd,
        device,
        dtype,
        generator,
    ):
        """
        Test that reference point is updated as expected
        """
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode="dynamic",
            n_steps_ref_update=2,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        layer.train()
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
        layer.register_optimizer_hook(optimizer)

        initial_ref = layer.spd_parametrization.reference_point.clone().detach()

        # first time going through the layer
        X1 = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        # Forward + backward + update
        optimizer.zero_grad()
        output = layer(X1)
        # check current_ref_step is correct
        assert layer.current_ref_step == 1
        loss = output.sum()
        loss.backward()
        optimizer.step()

        assert_close(layer.spd_parametrization.reference_point, initial_ref)

        # second time going through the layer
        X2 = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        # Forward + backward + update
        optimizer.zero_grad()
        output = layer(X2)
        # check current_ref_step is correct
        assert layer.current_ref_step == 2
        loss = output.sum()
        loss.backward()
        optimizer.step()

        # Check that reference_point changed, tangent vector and current_ref_step re-initialized
        assert not torch.allclose(
            layer.spd_parametrization.reference_point, initial_ref
        )
        assert_close(
            layer.parametrizations.Covbias.original,
            torch.zeros((n_features, n_features), dtype=dtype, device=device),
        )
        assert layer.current_ref_step == 0

    @pytest.mark.parametrize("n_features", [100])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
            ("affine_invariant_gevd", None),
            ("adaptive_geometric_arithmetic_harmonic", None),
        ],
    )
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_repr_and_str(
        self,
        n_features,
        mean_type,
        mean_options,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        use_autograd,
        device,
        dtype,
    ):
        """
        Test string representations
        """
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )

        repr_str = repr(layer)
        str_str = str(layer)

        assert f"n_features={n_features}" in repr_str
        assert f"mean_type={mean_type}" in repr_str
        assert f"mean_options={mean_options}" in repr_str
        assert f"momentum={0.1}" in repr_str
        assert f"norm_strategy={norm_strategy}" in repr_str
        assert f"minibatch_mode={minibatch_mode}" in repr_str
        assert f"minibatch_momentum={0.1}" in repr_str
        assert f"device={device}" in repr_str
        assert f"dtype={dtype}" in repr_str
        assert f"use_autograd={use_autograd}" in repr_str
        assert repr_str == str_str

    @pytest.mark.parametrize("n_features", [100])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
            ("affine_invariant_gevd", None),
            ("adaptive_geometric_arithmetic_harmonic", None),
        ],
    )
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
            ("minibatch", "decay"),
            ("minibatch", "growth"),
        ],
    )
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("parametrization_mode", ["static", "dynamic"])
    @pytest.mark.parametrize("use_autograd", [True, False])
    def test_module_mode(
        self,
        n_features,
        mean_type,
        mean_options,
        norm_strategy,
        minibatch_mode,
        parametrization,
        parametrization_mode,
        use_autograd,
        device,
        dtype,
    ):
        """
        Test that module respects train/eval mode
        """
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=0.1,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )

        # Should work in both modes
        layer.train()
        assert layer.training is True

        layer.eval()
        assert layer.training is False


class TestBatchNormBuresWasserstein:
    """Tests specific to Bures-Wasserstein batch normalization (GBWBN)."""

    @pytest.mark.parametrize("n_features", [10])
    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    @pytest.mark.parametrize("parametrization", ["softplus", "exp"])
    @pytest.mark.parametrize("use_autograd", [False, True])
    def test_initialization(
        self, n_features, bw_theta, parametrization, use_autograd, device, dtype
    ):
        """Test that BW batchnorm initializes correctly with extra parameters."""
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type="bures_wasserstein",
            bw_theta=bw_theta,
            parametrization=parametrization,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        assert layer.mean_type == "bures_wasserstein"
        assert layer.bw_theta == bw_theta
        assert layer.bw_M.shape == (n_features, n_features)
        assert layer.bw_G.shape == (n_features, n_features)
        eye = torch.eye(n_features, device=device, dtype=dtype)
        assert_close(layer.bw_M, eye)
        assert_close(layer.bw_G, eye)

    @pytest.mark.parametrize("n_matrices", [5])
    @pytest.mark.parametrize("n_features, cond", [(10, 100)])
    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    @pytest.mark.parametrize(
        "norm_strategy, minibatch_mode",
        [
            ("classical", ""),
            ("minibatch", "constant"),
        ],
    )
    @pytest.mark.parametrize("use_autograd", [True])
    def test_forward_pass(
        self,
        n_matrices,
        n_features,
        cond,
        bw_theta,
        norm_strategy,
        minibatch_mode,
        use_autograd,
        device,
        dtype,
        generator,
    ):
        """Test that BW batchnorm forward returns SPD matrices of correct shape."""
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type="bures_wasserstein",
            bw_theta=bw_theta,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        layer.train()
        output = layer(X)
        assert output.shape == X.shape
        assert output.dtype == X.dtype
        assert output.device == X.device
        assert is_spd(output)

    @pytest.mark.parametrize("n_matrices", [5])
    @pytest.mark.parametrize("n_features, cond", [(10, 100)])
    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    @pytest.mark.parametrize("use_autograd", [True])
    def test_eval_mode(
        self,
        n_matrices,
        n_features,
        cond,
        bw_theta,
        use_autograd,
        device,
        dtype,
        generator,
    ):
        """Test train then eval mode works correctly."""
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type="bures_wasserstein",
            bw_theta=bw_theta,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        layer.train()
        for _ in range(3):
            layer(X)

        layer.eval()
        output = layer(X)
        assert output.shape == X.shape
        assert is_spd(output)

    @pytest.mark.parametrize("n_matrices", [5])
    @pytest.mark.parametrize("n_features, cond", [(10, 100)])
    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    @pytest.mark.parametrize("use_autograd", [True])
    def test_backward_pass(
        self,
        n_matrices,
        n_features,
        cond,
        bw_theta,
        use_autograd,
        device,
        dtype,
        generator,
    ):
        """Test that gradients flow through BW batchnorm."""
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type="bures_wasserstein",
            bw_theta=bw_theta,
            use_autograd=use_autograd,
            device=device,
            dtype=dtype,
        )
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        X.requires_grad_(True)

        layer.train()
        output = layer(X)
        loss = output.sum()
        loss.backward()

        assert X.grad is not None
        assert not torch.any(torch.isnan(X.grad))

    @pytest.mark.parametrize("n_features", [10])
    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    def test_repr(self, n_features, bw_theta, device, dtype):
        """Test that repr includes bw_theta."""
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type="bures_wasserstein",
            bw_theta=bw_theta,
            device=device,
            dtype=dtype,
        )
        r = repr(layer)
        assert "bures_wasserstein" in r
        assert f"bw_theta={bw_theta}" in r

    @pytest.mark.parametrize("n_features", [10])
    def test_n_iterations_option(self, n_features, device, dtype):
        """Test that mean_options n_iterations works for BW."""
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type="bures_wasserstein",
            mean_options={"n_iterations": 3},
            device=device,
            dtype=dtype,
        )
        assert layer.mean_type == "bures_wasserstein"


class TestSingleMatrixBatch:
    """
    A batch holding a single SPD matrix has no batch statistics (the mean is the
    matrix itself, the dispersion is zero). Training-mode forward must fall back
    to the running statistics, leave them untouched, and warn.
    """

    @pytest.mark.parametrize(
        "layer_class, mean_type",
        [
            (batchnorm.BatchNormSPDMean, "affine_invariant"),
            (batchnorm.BatchNormSPDMean, "log_euclidean"),
            (batchnorm.BatchNormSPDMeanScalarVariance, "affine_invariant"),
            (batchnorm.BatchNormSPDMeanScalarVariance, "bures_wasserstein"),
        ],
    )
    @pytest.mark.parametrize("unbatched", [True, False])
    def test_single_matrix_uses_running_statistics(
        self, layer_class, mean_type, unbatched, device, dtype, generator
    ):
        n_features = 5
        layer = layer_class(n_features, mean_type=mean_type, device=device, dtype=dtype)
        data = random_SPD(
            n_features, 1, device=device, dtype=dtype, generator=generator
        )
        if not unbatched:
            data = data.unsqueeze(0)
        state_before = {k: v.clone() for k, v in layer.state_dict().items()}
        step_before = layer.training_step

        layer.train()
        with pytest.warns(UserWarning, match="single matrix"):
            out_train = layer(data)
        layer.eval()
        out_eval = layer(data)

        assert_close(out_train, out_eval)
        assert layer.training_step == step_before
        for key, value in layer.state_dict().items():
            assert_close(value, state_before[key])
        # the output is not collapsed to the identity
        eye = torch.eye(n_features, device=device, dtype=dtype)
        assert not torch.allclose(out_train.reshape(n_features, n_features), eye)
        assert is_spd(out_train)


class TestBuresWassersteinGradients:
    """
    GBWBN parameters bw_M and bw_G start at the identity; their gradients
    must be finite and correct there (they were NaN through autograd eigh).
    """

    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    def test_parameters_train(self, bw_theta, device, dtype, generator):
        n_features = 5
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type="bures_wasserstein",
            bw_theta=bw_theta,
            device=device,
            dtype=dtype,
        )
        data = random_SPD(
            n_features, 8, cond=10, device=device, dtype=dtype, generator=generator
        )
        optimizer = torch.optim.SGD(layer.parameters(), lr=1e-2)
        for _ in range(3):
            optimizer.zero_grad()
            layer(data).square().sum().backward()
            for name, param in layer.named_parameters():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all(), name
            optimizer.step()
        assert is_spd(layer.bw_M) and is_spd(layer.bw_G)

    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    def test_parameters_gradcheck_at_init(self, bw_theta, device, dtype, generator):
        from torch.func import functional_call

        n_features = 4
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type="bures_wasserstein",
            bw_theta=bw_theta,
            device=device,
            dtype=dtype,
        )
        data = random_SPD(
            n_features, 6, cond=10, device=device, dtype=dtype, generator=generator
        )
        params = dict(layer.named_parameters())
        names = (
            "parametrizations.bw_M.original",
            "parametrizations.bw_G.original",
        )

        def fun(m_original, g_original):
            overrides = dict(params)
            overrides[names[0]] = 0.5 * (m_original + m_original.T)
            overrides[names[1]] = 0.5 * (g_original + g_original.T)
            return functional_call(layer, overrides, (data,))

        inputs = tuple(params[n].detach().clone().requires_grad_() for n in names)
        assert torch.autograd.gradcheck(fun, inputs, atol=1e-6)


def _spectral(matrix: torch.Tensor, fun) -> torch.Tensor:
    eigvals, eigvecs = torch.linalg.eigh(matrix)
    return (eigvecs * fun(eigvals).unsqueeze(-2)) @ eigvecs.mT


def _gbwbn_paper_formula(data, M, G, theta, shift, eps=1e-5):
    """Algorithm 1 of the GBWBN paper (Wang et al., 2025), written independently
    of the library with eigendecompositions and the paper's formulas. The step
    names (pal1, scale1, pal2, ExpG) follow the reference code (jjscc/GBWBN),
    but this is the paper's formula, not the reference code: the variance is
    measured to the batch mean (the reference code measures it to the identity)
    and the batch mean is one fixed-point iteration from the arithmetic mean.
    The variance is the Frechet variance of the theta-deformed metric."""
    eye = torch.eye(data.shape[-1], dtype=data.dtype, device=data.device)
    M_isqrt = _spectral(M, lambda s: s.rsqrt())
    M_sqrt = _spectral(M, torch.sqrt)
    X = M_isqrt @ _spectral(data, lambda s: s**theta) @ M_isqrt
    G_hat = M_isqrt @ _spectral(G, lambda s: s**theta) @ M_isqrt
    # mean: one fixed-point iteration
    G0 = X.mean(0)
    G0_sqrt, G0_isqrt = _spectral(G0, torch.sqrt), _spectral(G0, lambda s: s.rsqrt())
    T = _spectral(G0_sqrt @ X @ G0_sqrt, torch.sqrt).mean(0)
    B = G0_isqrt @ T @ T @ G0_isqrt
    B_sqrt, B_isqrt = _spectral(B, torch.sqrt), _spectral(B, lambda s: s.rsqrt())
    # variance of the deformed metric: d_BW^2(B, X_i) / theta^2
    cross = _spectral(B_sqrt @ X @ B_sqrt, torch.sqrt)
    tr = lambda A: torch.diagonal(A, dim1=-2, dim2=-1).sum(-1)
    var = (tr(B) + tr(X) - 2 * tr(cross)).mean() / theta**2
    # centering: Log_B, transport B -> I, Exp_I   (LogG, pal1)
    C = B_sqrt @ cross @ B_isqrt
    V = C + C.mT - 2 * B
    b, U = torch.linalg.eigh(B)
    V = U @ (torch.sqrt(2 / (b[:, None] + b[None, :])) * (U.mT @ V @ U)) @ U.mT
    X = eye + V + V @ V / 4
    # scaling at I   (scale1)
    V = shift / torch.sqrt(var + eps) * (2 * _spectral(X, torch.sqrt) - 2 * eye)
    X = eye + V + V @ V / 4
    # bias: transport I -> G_hat, Exp_{G_hat}   (pal2, ExpG)
    V = 2 * _spectral(X, torch.sqrt) - 2 * eye
    a, P = torch.linalg.eigh(G_hat)
    V = P @ (torch.sqrt((a[:, None] + a[None, :]) / 2) * (P.mT @ V @ P)) @ P.mT
    Z = P @ ((P.mT @ V @ P) / (a[:, None] + a[None, :])) @ P.mT
    X = G_hat + V + Z @ G_hat @ Z
    return _spectral(M_sqrt @ X @ M_sqrt, lambda s: s ** (1 / theta))


class TestGBWBNConformity:
    """GBWBN against the paper's Algorithm 1 (Wang et al., 2025): the paper's
    formula, not the reference code (see _gbwbn_paper_formula)."""

    @pytest.mark.parametrize("bw_theta", [1.0, 0.75, 0.5, 0.25])
    @pytest.mark.parametrize("use_autograd", [False, True])
    def test_matches_paper_algorithm_1(self, bw_theta, use_autograd, generator):
        n_features, dtype = 5, torch.float64
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type="bures_wasserstein",
            bw_theta=bw_theta,
            use_autograd=use_autograd,
            dtype=dtype,
        )
        M = random_SPD(n_features, 1, cond=5, dtype=dtype, generator=generator)
        G = random_SPD(n_features, 1, cond=5, dtype=dtype, generator=generator)
        with torch.no_grad():
            layer.bw_M = M
            layer.bw_G = G
            layer.stdScalarbias = torch.tensor(1.7, dtype=dtype)
        data = random_SPD(n_features, 8, cond=20, dtype=dtype, generator=generator)
        expected = _gbwbn_paper_formula(data, M, G, bw_theta, shift=1.7)
        assert_close(layer(data), expected, rtol=1e-8, atol=1e-10)

    def test_default_theta_is_paper_best(self):
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            4, mean_type="bures_wasserstein"
        )
        assert layer.bw_theta == 0.5 and layer.bw_batch_stats_grad is True

    @pytest.mark.parametrize("bw_batch_stats_grad", [True, False])
    def test_batch_statistics_gradient_switch(self, bw_batch_stats_grad, generator):
        """With bw_batch_stats_grad=False (reference code), the batch mean and
        variance are constants: the output depends on each input only through
        its own normalization, so the Jacobian of output i w.r.t. input j != i
        vanishes."""
        n_features, dtype = 4, torch.float64
        layer = batchnorm.BatchNormSPDMeanScalarVariance(
            n_features,
            mean_type="bures_wasserstein",
            bw_batch_stats_grad=bw_batch_stats_grad,
            dtype=dtype,
        )
        data = random_SPD(n_features, 6, cond=10, dtype=dtype, generator=generator)
        data.requires_grad_(True)
        layer(data)[0].sum().backward()
        cross = data.grad[1:].abs().max()
        if bw_batch_stats_grad:
            assert cross > 1e-6
        else:
            assert cross == 0

    def test_same_output_for_both_gradient_modes(self, generator):
        dtype = torch.float64
        data = random_SPD(4, 6, cond=10, dtype=dtype, generator=generator)
        outputs = [
            batchnorm.BatchNormSPDMeanScalarVariance(
                4, mean_type="bures_wasserstein", bw_batch_stats_grad=flag, dtype=dtype
            )(data)
            for flag in (True, False)
        ]
        assert_close(outputs[0], outputs[1])

    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    def test_models_forward_bw_options(self, bw_theta):
        from yetanotherspdnet.model import GBWBNRResNet, RResNet, SPDnet

        options = {"bw_theta": bw_theta, "bw_batch_stats_grad": False}
        common = {
            "batchnorm": True,
            "batchnorm_type": "mean_var_scalar",
            "batchnorm_mean_type": "bures_wasserstein",
            "batchnorm_bw_options": options,
        }
        models = [
            SPDnet(8, [6, 4], 3, **common),
            GBWBNRResNet(8, 6, 3, **common),
            RResNet(8, [6, 4], [1, 1], 3, **common),
        ]
        for model in models:
            layers = [
                m
                for m in model.modules()
                if isinstance(m, batchnorm.BatchNormSPDMeanScalarVariance)
            ]
            assert layers
            assert all(
                m.bw_theta == bw_theta and m.bw_batch_stats_grad is False
                for m in layers
            )


class TestAdaptiveGAHInit:
    """``mean_options={'t_init': t}`` sets the initial learnable t of the
    adaptive GAH mean (sigmoid-parametrized); the default stays 0.5."""

    @pytest.mark.parametrize("t_init", [None, 0.2, 0.9])
    def test_t_init(self, t_init, device, dtype, generator):
        options = None if t_init is None else {"t_init": t_init}
        layer = batchnorm.BatchNormSPDMean(
            5,
            mean_type="adaptive_geometric_arithmetic_harmonic",
            mean_options=options,
            device=device,
            dtype=dtype,
        )
        expected = 0.5 if t_init is None else t_init
        assert_close(layer.t_gah, torch.tensor(expected, device=device, dtype=dtype))
        data = random_SPD(5, 8, device=device, dtype=dtype, generator=generator)
        layer(data).sum().backward()
        original = layer.parametrizations.t_gah.original
        assert original.grad is not None and torch.isfinite(original.grad)

    def test_t_init_out_of_range(self, device, dtype):
        with pytest.raises(ValueError, match="t_init"):
            batchnorm.BatchNormSPDMean(
                5,
                mean_type="adaptive_geometric_arithmetic_harmonic",
                mean_options={"t_init": 1.5},
                device=device,
                dtype=dtype,
            )


class TestParallelTransportAutograd:
    """Parallel transport with autograd is rejected where it cannot work; the
    hand-written backward gives finite gradients at the identity bias."""

    @pytest.mark.parametrize("mean_type", ["affine_invariant", "log_euclidean"])
    def test_autograd_rejected(self, mean_type, device, dtype):
        with pytest.raises(ValueError, match="parallel_transport"):
            batchnorm.BatchNormSPDMean(
                5,
                mean_type=mean_type,
                norm_and_bias_mode="parallel_transport",
                use_autograd=True,
                device=device,
                dtype=dtype,
            )

    @pytest.mark.parametrize("mean_type", ["affine_invariant", "log_euclidean"])
    def test_manual_backward_finite_at_identity_bias(
        self, mean_type, device, dtype, generator
    ):
        layer = batchnorm.BatchNormSPDMean(
            5,
            mean_type=mean_type,
            norm_and_bias_mode="parallel_transport",
            device=device,
            dtype=dtype,
        )
        data = random_SPD(5, 8, device=device, dtype=dtype, generator=generator)
        layer(data).sum().backward()
        grad = layer.parametrizations.Covbias.original.grad
        assert grad is not None and torch.isfinite(grad).all()


class TestGBWBNTheta:
    """bw_theta must be finite and nonzero; a negative theta divides the std by |theta|."""

    @pytest.mark.parametrize("theta", [0, 0.0, float("nan"), float("inf"), "a", None])
    def test_invalid_theta_raises(self, theta):
        with pytest.raises(ValueError, match="bw_theta"):
            batchnorm.BatchNormSPDMeanScalarVariance(
                4, mean_type="bures_wasserstein", bw_theta=theta
            )

    def test_negative_theta(self, generator):
        dtype = torch.float64
        data = random_SPD(4, 8, cond=10, dtype=dtype, generator=generator)
        layers = {
            theta: batchnorm.BatchNormSPDMeanScalarVariance(
                4, mean_type="bures_wasserstein", bw_theta=theta, dtype=dtype
            )
            for theta in (0.5, -0.5)
        }
        for layer in layers.values():
            out = layer(data)
            assert torch.isfinite(out).all() and is_spd(out)
        # X^-theta = (X^theta)^-1 and the BW distance between inverses differs,
        # but the std is positive in both cases
        assert layers[-0.5].running_std_scalar > 0


def _gbwbn(n_features=4, **kwargs):
    return batchnorm.BatchNormSPDMeanScalarVariance(
        n_features, mean_type="bures_wasserstein", dtype=torch.float64, **kwargs
    )


class TestGBWBNDynamicParametrization:
    """parametrization_mode="dynamic" applies to the GBWBN parameters M and G."""

    def test_adaptive_parametrizations(self):
        from yetanotherspdnet.nn.parametrizations import SPDAdaptiveParametrization

        layer = _gbwbn(parametrization_mode="dynamic")
        for name in ("bw_M", "bw_G"):
            parametrization = layer.parametrizations[name][0]
            assert isinstance(parametrization, SPDAdaptiveParametrization)
            assert_close(getattr(layer, name), torch.eye(4, dtype=torch.float64))

    def test_reference_update_is_continuous(self, generator):
        """With a real optimizer.step(), M and G after the reference update equal
        the values given by the step itself, and the tangent vectors are reset."""
        import copy

        from yetanotherspdnet.nn.parametrizations import _parametrization_of

        layer = _gbwbn(parametrization_mode="dynamic", n_steps_ref_update=2)
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.05)
        layer.register_optimizer_hook(optimizer)
        names = ("bw_M", "bw_G")
        for step in range(4):
            data = random_SPD(4, 8, cond=10, dtype=torch.float64, generator=generator)
            optimizer.zero_grad()
            layer(data).diagonal(dim1=-2, dim2=-1).pow(2).sum().backward()
            # expected values: the SGD step applied to a copy without the hook
            twin = copy.deepcopy(layer)
            with torch.no_grad():
                for name in names:
                    original = _parametrization_of(twin, name).original
                    original -= 0.05 * _parametrization_of(layer, name).original.grad
            expected = {name: getattr(twin, name).detach() for name in names}
            optimizer.step()
            updated = step % 2 == 1
            assert layer.current_ref_step == (0 if updated else 1)
            for name in names:
                assert_close(
                    getattr(layer, name), expected[name], rtol=1e-12, atol=1e-12
                )
                original = _parametrization_of(layer, name).original
                if updated:
                    assert original.abs().max() == 0
                    assert_close(
                        layer.parametrizations[name][0].reference_point, expected[name]
                    )
            assert not torch.equal(layer.bw_M, torch.eye(4, dtype=torch.float64))

    def test_static_hook_is_noop(self, generator):
        layer = _gbwbn()
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.05)
        layer.register_optimizer_hook(optimizer)
        data = random_SPD(4, 8, cond=10, dtype=torch.float64, generator=generator)
        layer(data).sum().backward()
        optimizer.step()
        assert layer.training_step == 1


class TestGBWBNRunningStatistics:
    """The GBWBN running mean is stored in the input space."""

    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    def test_running_mean_follows_scaled_metric(self, bw_theta, generator):
        """The BW mean is 1-homogeneous, so after M -> cM the running mean mapped
        with the new M, M^{-1/2} B_r^theta M^{-1/2}, is exactly the batch mean in
        the new transformed space; the transformed-space storage of version 1
        was off by the factor c. (The running std, a distance of the deformed
        metric, scales by 1/sqrt(c) and is not adjusted.)"""
        from yetanotherspdnet.functions.spd_geometries.bures_wasserstein import (
            bures_wasserstein_mean,
        )
        from yetanotherspdnet.functions.spd_linalg import powm_SPD

        dtype = torch.float64
        layer = _gbwbn(bw_theta=bw_theta, momentum=1.0)
        data = random_SPD(4, 8, cond=10, dtype=dtype, generator=generator)
        layer(data)  # running statistics with M = I
        c = 3.0
        data_pow = powm_SPD(data, bw_theta)[0]
        running_pow = powm_SPD(layer.running_mean, bw_theta)[0]
        # running mean seen with M = cI vs batch mean of the data seen with M = cI
        assert_close(running_pow / c, bures_wasserstein_mean(data_pow / c))
        # version 1 kept the transformed mean of M = I, c times too large
        assert not torch.allclose(running_pow, bures_wasserstein_mean(data_pow / c))
        # through the layer: with the std rescaled by hand, the evaluation output
        # with M = cI equals the training output with M = cI
        with torch.no_grad():
            layer.bw_M = c * torch.eye(4, dtype=dtype)
            layer.running_std_scalar /= c**0.5
        layer.eval()
        eval_output = layer(data)
        layer.train()
        assert_close(eval_output, layer(data), rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    def test_round_trip_same_metric(self, bw_theta, generator):
        """momentum = 1: the running statistics are the batch statistics, and
        the input-space storage round trip gives the training output back."""
        dtype = torch.float64
        layer = _gbwbn(bw_theta=bw_theta, momentum=1.0)
        with torch.no_grad():
            layer.bw_M = random_SPD(4, 1, cond=5, dtype=dtype, generator=generator)
        data = random_SPD(4, 8, cond=10, dtype=dtype, generator=generator)
        train_output = layer(data)
        layer.eval()
        assert_close(layer(data), train_output, rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize("mode", ["static", "dynamic"])
    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    def test_version_1_checkpoint(self, mode, bw_theta, generator):
        """A version-1 state dict (running mean in the transformed space of its
        M, static charts) loads and gives the same evaluation outputs."""
        from yetanotherspdnet.functions.spd_linalg import powm_SPD, sqrtm_SPD

        dtype = torch.float64
        layer = _gbwbn(bw_theta=bw_theta, momentum=0.5)
        with torch.no_grad():
            layer.bw_M = random_SPD(4, 1, cond=5, dtype=dtype, generator=generator)
        for _ in range(3):
            layer(random_SPD(4, 8, cond=10, dtype=dtype, generator=generator))
        layer.eval()
        data = random_SPD(4, 8, cond=10, dtype=dtype, generator=generator)
        expected = layer(data)
        # the version-1 state dict of the same layer
        state = layer.state_dict()
        M_isqrt = torch.linalg.inv(sqrtm_SPD(layer.bw_M.detach())[0])
        running = state["running_mean"]
        if bw_theta != 1.0:
            running = powm_SPD(running, bw_theta)[0]
        state["running_mean"] = M_isqrt @ running @ M_isqrt
        del state["bw_state_version"]
        if mode == "dynamic":
            state = {
                k: v
                for k, v in state.items()
                if "reference" not in k and "last" not in k
            }
        loaded = _gbwbn(bw_theta=bw_theta, parametrization_mode=mode)
        loaded.load_state_dict(state, strict=True)
        loaded.eval()
        assert_close(loaded(data), expected, rtol=1e-9, atol=1e-11)
        assert_close(loaded.bw_M, layer.bw_M)

    @pytest.mark.parametrize("plain_dict", [False, True])
    def test_version_2_checkpoint_not_converted(self, plain_dict, generator):
        """Also when copied into a plain dict (no _metadata), as after
        stripping a DDP prefix."""
        dtype = torch.float64
        layer = _gbwbn(momentum=0.5)
        with torch.no_grad():
            layer.bw_M = random_SPD(4, 1, cond=5, dtype=dtype, generator=generator)
        for _ in range(3):
            layer(random_SPD(4, 8, cond=10, dtype=dtype, generator=generator))
        layer.eval()
        data = random_SPD(4, 8, cond=10, dtype=dtype, generator=generator)
        state = layer.state_dict()
        if plain_dict:
            state = {k: v.clone() for k, v in state.items()}
        loaded = _gbwbn()
        loaded.load_state_dict(state, strict=True)
        loaded.eval()
        assert_close(loaded.running_mean, layer.running_mean)
        assert_close(loaded(data), layer(data))


class TestGBWBNInitMetric:
    """bw_init_metric="trace_scale" absorbs the data scale into M and G."""

    def test_invalid_option(self):
        with pytest.raises(ValueError, match="bw_init_metric"):
            _gbwbn(bw_init_metric="bad")

    def test_default_state_dict_unchanged(self):
        assert "bw_metric_initialized" not in _gbwbn().state_dict()
        assert "bw_state_version" in _gbwbn().state_dict()
        assert "bw_init_metric" not in repr(_gbwbn())
        assert "bw_init_metric=trace_scale" in repr(
            _gbwbn(bw_init_metric="trace_scale")
        )

    @pytest.mark.parametrize("mode", ["static", "dynamic"])
    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    def test_trace_scale_initialization(self, mode, bw_theta, generator):
        from yetanotherspdnet.functions.spd_geometries.bures_wasserstein import (
            bures_wasserstein_mean,
        )
        from yetanotherspdnet.functions.spd_linalg import powm_SPD

        dtype = torch.float64
        layer = _gbwbn(
            bw_theta=bw_theta, bw_init_metric="trace_scale", parametrization_mode=mode
        )
        data = 100.0 * random_SPD(4, 8, cond=100, dtype=dtype, generator=generator)
        out = layer(data)
        assert torch.isfinite(out).all()
        c = torch.trace(bures_wasserstein_mean(powm_SPD(data, bw_theta)[0])) / 4
        eye = torch.eye(4, dtype=dtype)
        assert_close(layer.bw_M, c * eye)
        assert_close(layer.bw_G, c ** (1 / bw_theta) * eye)
        assert bool(layer.bw_metric_initialized)
        # not initialized again by later batches, nor after a reload
        layer(2.0 * data)
        assert_close(layer.bw_M, c * eye)
        reloaded = _gbwbn(
            bw_theta=bw_theta, bw_init_metric="trace_scale", parametrization_mode=mode
        )
        reloaded.load_state_dict(layer.state_dict())
        reloaded(3.0 * data)
        assert_close(reloaded.bw_M, c * eye)

    def test_trace_scale_is_scale_equivariant(self, generator):
        """With the metric fitted to the first batch, the layer commutes with a
        rescaling of the data at initialization: f(sX) = s f(X) (theta = 1)."""
        dtype = torch.float64
        data = random_SPD(4, 8, cond=100, dtype=dtype, generator=generator)
        outputs = [
            _gbwbn(bw_theta=1.0, bw_init_metric="trace_scale")(scale * data) / scale
            for scale in (1.0, 100.0)
        ]
        assert_close(outputs[0], outputs[1])

    def test_no_folding_on_scaled_data(self, generator):
        """Data of scale 1e2 with theta = 1: with M = G = I, the centring step
        folds (lambda_min(I + V/2) <= 0) for almost every matrix; with
        trace_scale none folds."""
        from yetanotherspdnet.functions.spd_geometries import bures_wasserstein as bw

        dtype = torch.float64
        eye = torch.eye(4, dtype=dtype)
        data = 100.0 * random_SPD(4, 16, cond=100, dtype=dtype, generator=generator)
        folded = {}
        for init in ("identity", "trace_scale"):
            layer = _gbwbn(bw_theta=1.0, bw_init_metric=init)
            layer(data)
            data_hat = data / layer.bw_M[0, 0]
            mean = bw.bures_wasserstein_mean(data_hat)
            tangent = bw.bures_wasserstein_parallel_transport_to_identity(
                bw.bures_wasserstein_log(data_hat, mean), mean
            )
            folded[init] = (torch.linalg.eigvalsh(eye + tangent / 2)[..., 0] <= 0).sum()
        assert folded["identity"] >= 12
        assert folded["trace_scale"] == 0


class TestGBWBNNumerics:
    """GBWBN on degenerate and ill-conditioned batches (float64, default options)."""

    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    def test_scalar_batch_finite(self, bw_theta):
        """A batch of scalar matrices c_i I: every eigenvalue and singular value
        is repeated, the parameters start at I."""
        dtype = torch.float64
        eye = torch.eye(4, dtype=dtype)
        data = torch.stack([c * eye for c in (0.5, 1.0, 2.0, 4.0)]).requires_grad_()
        layer = _gbwbn(bw_theta=bw_theta)
        out = layer(data)
        out.square().sum().backward()
        assert torch.isfinite(out).all() and torch.isfinite(data.grad).all()
        for name in ("bw_M", "bw_G"):
            grad = layer.parametrizations[name].original.grad
            assert torch.isfinite(grad).all()

    @pytest.mark.parametrize("kappa", [1e6, 1e9])
    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    def test_ill_conditioned_batch(self, kappa, bw_theta, generator):
        dtype = torch.float64
        data = random_SPD(4, 8, cond=kappa, dtype=dtype, generator=generator)
        data.requires_grad_()
        layer = _gbwbn(bw_theta=bw_theta)
        out = layer(data)
        out.square().sum().backward()
        assert torch.isfinite(out).all() and torch.isfinite(data.grad).all()
        layer.eval()
        assert torch.isfinite(layer(data)).all()


class TestMeanNormOnly:
    """mean_norm_only=True fixes the SPD mean bias (a buffer, not a parameter)."""

    @staticmethod
    def _train(layer, generator, steps=3, scale=1.0):
        """A few SGD steps (forward passes only when nothing is learned)."""
        parameters = list(layer.parameters())
        optimizer = torch.optim.SGD(parameters, lr=0.01) if parameters else None
        if optimizer is not None:
            layer.register_optimizer_hook(optimizer)
        for _ in range(steps):
            data = scale * random_SPD(
                4, 8, cond=10, dtype=torch.float64, generator=generator
            )
            out = layer(data)
            if optimizer is not None:
                optimizer.zero_grad()
                (out / scale).diagonal(dim1=-2, dim2=-1).pow(2).sum().backward()
                optimizer.step()

    @pytest.mark.parametrize(
        "cls, options",
        [
            (batchnorm.BatchNormSPDMean, {"norm_and_bias_mode": "whitening"}),
            (
                batchnorm.BatchNormSPDMean,
                {"norm_and_bias_mode": "parallel_transport", "use_autograd": False},
            ),
            (batchnorm.BatchNormSPDMeanScalarVariance, {}),
        ],
    )
    @pytest.mark.parametrize("mode", ["static", "dynamic"])
    def test_covbias_fixed(self, cls, options, mode, generator):
        eye = torch.eye(4, dtype=torch.float64)
        layer = cls(4, mean_norm_only=True, parametrization_mode=mode, **options)
        names = dict(layer.named_parameters())
        assert not any("Covbias" in name for name in names)
        assert ("parametrizations.stdScalarbias.original" in names) == (
            cls is batchnorm.BatchNormSPDMeanScalarVariance
        )
        assert "Covbias" in layer.state_dict()
        assert not layer.is_dynamic
        # same output as the learnable bias at its initial value I
        reference = cls(4, **options)
        data = random_SPD(4, 8, cond=10, dtype=torch.float64, generator=generator)
        assert_close(layer(data), reference(data))
        self._train(layer, generator)
        assert_close(layer.Covbias, eye)
        assert "mean_norm_only=True" in repr(layer)

    def test_whitening_centres_on_identity(self, generator):
        layer = batchnorm.BatchNormSPDMean(4, mean_norm_only=True)
        data = random_SPD(4, 16, cond=10, dtype=torch.float64, generator=generator)
        out = layer(data)
        # up to the accuracy of the iterative affine-invariant mean
        assert_close(
            affine_invariant_mean(out),
            torch.eye(4, dtype=torch.float64),
            atol=1e-6,
            rtol=0,
        )

    @pytest.mark.parametrize("mode", ["static", "dynamic"])
    def test_gbwbn_bias_fixed_metric_learned(self, mode, generator):
        eye = torch.eye(4, dtype=torch.float64)
        layer = _gbwbn(
            mean_norm_only=True, parametrization_mode=mode, n_steps_ref_update=1
        )
        names = dict(layer.named_parameters())
        assert not any("bw_G" in name for name in names)
        assert "parametrizations.bw_M.original" in names
        assert "bw_G" in layer.state_dict()
        assert layer.is_dynamic == (mode == "dynamic")
        assert list(layer.bw_parametrizations) == ["bw_M"]
        reference = _gbwbn(parametrization_mode=mode)
        data = random_SPD(4, 8, cond=10, dtype=torch.float64, generator=generator)
        assert_close(layer(data), reference(data))
        self._train(layer, generator)
        assert_close(layer.bw_G, eye)
        assert not torch.allclose(layer.bw_M, eye)

    @pytest.mark.parametrize("bw_theta", [1.0, 0.5])
    def test_gbwbn_trace_scale_sets_fixed_bias_once(self, bw_theta, generator):
        from yetanotherspdnet.functions.spd_geometries.bures_wasserstein import (
            bures_wasserstein_mean,
        )
        from yetanotherspdnet.functions.spd_linalg import powm_SPD

        layer = _gbwbn(
            mean_norm_only=True, bw_theta=bw_theta, bw_init_metric="trace_scale"
        )
        data = 100.0 * random_SPD(
            4, 8, cond=100, dtype=torch.float64, generator=generator
        )
        layer(data)
        c = torch.trace(bures_wasserstein_mean(powm_SPD(data, bw_theta)[0])) / 4
        G = c ** (1 / bw_theta) * torch.eye(4, dtype=torch.float64)
        assert_close(layer.bw_G, G)
        self._train(layer, generator, scale=100.0)
        assert_close(layer.bw_G, G)
        reloaded = _gbwbn(
            mean_norm_only=True, bw_theta=bw_theta, bw_init_metric="trace_scale"
        )
        reloaded.load_state_dict(layer.state_dict())
        assert_close(reloaded.bw_G, G)
