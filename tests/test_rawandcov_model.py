import pytest
import torch
from torch.testing import assert_close

from yetanotherspdnet.functions.spd_linalg import sym_matrix_to_coordinates
from yetanotherspdnet.nn.rawandcov_base import (
    BiMapTwoStream,
    LogEigTwoStream,
    LogEigWhitenedTwoStream,
    MixingTwoStream,
    ReEigTwoStream,
    VecTwoStream,
)
from yetanotherspdnet.rawandcov_model import KronHead, VecLogOnly, rawandcov_SPDnet


@pytest.fixture(scope="module")
def device():
    return torch.device("cpu")


@pytest.fixture(scope="module")
def dtype():
    return torch.float64


@pytest.fixture(scope="function")
def generator():
    gen = torch.Generator()
    gen.manual_seed(777)
    return gen


def random_raw(batch_size, n_features, n_samples, dtype, generator):
    return torch.randn(
        (batch_size, n_features, n_samples), dtype=dtype, generator=generator
    )


def make_model(device, dtype, generator, **kwargs):
    options = {
        "input_dim": 8,
        "hidden_layers_size": [6, 4],
        "output_dim": 3,
        "n_samples": 20,
        "device": device,
        "dtype": dtype,
        "generator": generator,
    }
    options.update(kwargs)
    return rawandcov_SPDnet(**options)


class TestRawAndCovSPDnet:
    """Test suite for the rawandcov_SPDnet model"""

    @pytest.mark.parametrize(
        "input_dim, hidden_layers, output_dim, n_samples",
        [(10, [5], 3, 15), (20, [15, 10], 5, 30), (12, [10, 8, 6], 4, 25)],
    )
    @pytest.mark.parametrize("logeig_type", ["raw", "whitened"])
    def test_forward_shape(
        self,
        input_dim,
        hidden_layers,
        output_dim,
        n_samples,
        logeig_type,
        device,
        dtype,
        generator,
    ):
        """Output has shape (batch_size, output_dim)"""
        model = make_model(
            device,
            dtype,
            generator,
            input_dim=input_dim,
            hidden_layers_size=hidden_layers,
            output_dim=output_dim,
            n_samples=n_samples,
            logeig_type=logeig_type,
        )
        X = random_raw(7, input_dim, n_samples, dtype, generator)
        out = model(X)
        assert out.shape == (7, output_dim)
        assert torch.isfinite(out).all()
        n_last = hidden_layers[-1]
        assert model.linear.in_features == n_last * (n_last + 1) // 2 + (
            n_last * n_samples
        )

    @pytest.mark.parametrize(
        "mixing, logeig_type, expected",
        [
            ("none", "raw", [BiMapTwoStream, ReEigTwoStream] * 2 + [LogEigTwoStream]),
            (
                "hidden",
                "raw",
                [BiMapTwoStream, ReEigTwoStream, MixingTwoStream]
                + [BiMapTwoStream, ReEigTwoStream, LogEigTwoStream],
            ),
            (
                "before_logeig",
                "raw",
                [BiMapTwoStream, ReEigTwoStream]
                + [BiMapTwoStream, ReEigTwoStream, MixingTwoStream, LogEigTwoStream],
            ),
            (
                "all",
                "whitened",
                [BiMapTwoStream, ReEigTwoStream, MixingTwoStream] * 2
                + [LogEigWhitenedTwoStream],
            ),
        ],
    )
    def test_layer_order(
        self,
        mixing,
        logeig_type,
        expected,
        device,
        dtype,
        generator,
    ):
        """Layers are stacked in the expected order"""
        model = make_model(
            device,
            dtype,
            generator,
            mixing=mixing,
            logeig_type=logeig_type,
        )
        # the orthogonal parametrization subclasses BiMapTwoStream: use isinstance
        assert len(model.rawandcov_spdnet_layers) == len(expected)
        for layer, layer_type in zip(
            model.rawandcov_spdnet_layers, expected, strict=True
        ):
            assert isinstance(layer, layer_type)
        assert isinstance(model.vectorization, VecTwoStream)

    @pytest.mark.parametrize(
        "mixing, n_mixing",
        [("none", 0), ("hidden", 0), ("before_logeig", 1), ("all", 1)],
    )
    def test_mixing_single_block(self, mixing, n_mixing, device, dtype, generator):
        """With a single block, "hidden" adds no Mixing layer"""
        model = make_model(
            device, dtype, generator, hidden_layers_size=[4], mixing=mixing
        )
        count = sum(
            isinstance(m, MixingTwoStream) for m in model.rawandcov_spdnet_layers
        )
        assert count == n_mixing

    @pytest.mark.parametrize("logeig_type", ["raw", "whitened"])
    @pytest.mark.parametrize(
        "mixing, n_mixing",
        [("hidden", 1), ("before_logeig", 1), ("all", 2)],
    )
    def test_mixing_alpha_everywhere_but_v3(
        self, logeig_type, mixing, n_mixing, device, dtype, generator
    ):
        """Without the "mixing" LogEig, every Mixing layer uses mixing_alpha,
        even the one before LogEig"""
        model = make_model(
            device,
            dtype,
            generator,
            mixing=mixing,
            logeig_type=logeig_type,
            mixing_alpha=0.7,
            logeig_mixing_alpha=0.5,
        )
        alphas = [
            m.alpha
            for m in model.rawandcov_spdnet_layers
            if isinstance(m, MixingTwoStream)
        ]
        assert alphas == [0.7] * n_mixing

    def test_logeig_mixing_alpha_defaults_to_mixing_alpha(
        self, device, dtype, generator
    ):
        """Without logeig_mixing_alpha, the "mixing" LogEig uses mixing_alpha"""
        model = make_model(
            device,
            dtype,
            generator,
            mixing="hidden",
            logeig_type="mixing",
            mixing_alpha=0.3,
        )
        assert model.logeig_mixing_alpha == 0.3
        assert all(
            m.alpha == 0.3
            for m in model.rawandcov_spdnet_layers
            if isinstance(m, MixingTwoStream)
        )

    def test_logeig_mixing_alpha_changes_the_output(self, device, dtype, generator):
        """logeig_mixing_alpha is the weight used for log M"""
        X = random_raw(5, 8, 20, dtype, generator)
        outputs = []
        for alpha in (0.5, 0.9):
            g = torch.Generator().manual_seed(0)
            model = make_model(
                device,
                dtype,
                g,
                hidden_layers_size=[4],
                logeig_type="mixing",
                logeig_mixing_alpha=alpha,
            )
            outputs.append(model(X))
        assert not torch.allclose(outputs[0], outputs[1])

    @pytest.mark.parametrize(
        "mixing, expected_alphas",
        [
            ("none", [0.5]),
            ("before_logeig", [0.5]),
            ("hidden", [0.7, 0.5]),
            ("all", [0.7, 0.5]),
        ],
    )
    def test_logeig_mixing_layers(
        self, mixing, expected_alphas, device, dtype, generator
    ):
        """The "mixing" LogEig always has one Mixing (logeig_mixing_alpha) just
        before LogEig; `mixing` only controls the hidden ones"""
        model = make_model(
            device,
            dtype,
            generator,
            mixing=mixing,
            logeig_type="mixing",
            mixing_alpha=0.7,
            logeig_mixing_alpha=0.5,
        )
        layers = list(model.rawandcov_spdnet_layers)
        assert isinstance(layers[-2], MixingTwoStream)
        assert isinstance(layers[-1], LogEigTwoStream)
        alphas = [m.alpha for m in layers if isinstance(m, MixingTwoStream)]
        assert alphas == expected_alphas
        assert isinstance(model.vectorization, VecLogOnly)

    @pytest.mark.parametrize("hidden_layers", [[5], [6, 4]])
    def test_logeig_mixing_output(self, hidden_layers, device, dtype, generator):
        """The classifier only sees coord(log M), with
        M = alpha Sigma + (1 - alpha) Xc Xc^T / (n - 1), Xc = X recentered"""
        model = make_model(
            device,
            dtype,
            generator,
            hidden_layers_size=hidden_layers,
            logeig_type="mixing",
            logeig_mixing_alpha=0.3,
        )
        n_last = hidden_layers[-1]
        assert model.linear.in_features == n_last * (n_last + 1) // 2
        X = random_raw(5, 8, 20, dtype, generator)
        out = model(X)
        assert out.shape == (5, 3)
        assert torch.isfinite(out).all()
        # coord(log M) is what the linear layer receives
        sigma, raw = X @ X.transpose(-1, -2) / 20, X
        for layer in list(model.rawandcov_spdnet_layers)[:-2]:
            sigma, raw = layer(sigma, raw)
        raw_c = raw - raw.mean(dim=-1, keepdim=True)
        M = 0.3 * sigma + 0.7 * raw_c @ raw_c.transpose(-1, -2) / 19
        eigvals, eigvecs = torch.linalg.eigh(M)
        log_m = eigvecs @ torch.diag_embed(torch.log(eigvals)) @ eigvecs.mT
        assert_close(
            out, model.linear(sym_matrix_to_coordinates(log_m)), rtol=1e-6, atol=1e-8
        )

    def test_logeig_mixing_backward(self, device, dtype, generator):
        """With the "mixing" LogEig, gradients still reach the BiMap and X"""
        model = make_model(device, dtype, generator, logeig_type="mixing")
        X = random_raw(6, 8, 20, dtype, generator).requires_grad_(True)
        target = torch.randint(0, 3, (6,), generator=generator)
        torch.nn.functional.cross_entropy(model(X), target).backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name
        assert torch.isfinite(X.grad).all() and X.grad.abs().sum() > 0

    def test_data_cov_default_is_sample_covariance(self, device, dtype, generator):
        """forward(X) is forward(X, (1/n) X X^T)"""
        model = make_model(device, dtype, generator)
        X = random_raw(5, 8, 20, dtype, generator)
        assert_close(model(X), model(X, X @ X.transpose(-1, -2) / 20))

    def test_data_cov_is_used(self, device, dtype, generator):
        """A given data_cov changes the output"""
        model = make_model(device, dtype, generator)
        X = random_raw(5, 8, 20, dtype, generator)
        sigma = torch.eye(8, dtype=dtype).expand(5, 8, 8)
        assert not torch.allclose(model(X), model(X, sigma))

    @pytest.mark.parametrize(
        "reeig_mode", ["projection", "whitening_Q", "whitening_Sigma"]
    )
    @pytest.mark.parametrize("logeig_type", ["raw", "whitened"])
    @pytest.mark.parametrize("mixing", ["none", "hidden", "all"])
    def test_backward_pass(
        self, reeig_mode, logeig_type, mixing, device, dtype, generator
    ):
        """All parameters and both inputs receive finite gradients"""
        model = make_model(
            device,
            dtype,
            generator,
            reeig_mode=reeig_mode,
            logeig_type=logeig_type,
            mixing=mixing,
        )
        X = random_raw(6, 8, 20, dtype, generator).requires_grad_(True)
        sigma = (X @ X.transpose(-1, -2) / 20).detach().requires_grad_(True)
        target = torch.randint(0, 3, (6,), generator=generator)
        loss = torch.nn.functional.cross_entropy(model(X, sigma), target)
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name
            assert param.grad.abs().sum() > 0, name
        assert torch.isfinite(X.grad).all() and X.grad.abs().sum() > 0
        assert torch.isfinite(sigma.grad).all() and sigma.grad.abs().sum() > 0

    def test_training_step_decreases_loss(self, device, dtype, generator):
        """A few Adam steps decrease the loss on a fixed batch"""
        model = make_model(device, dtype, generator)
        X = random_raw(16, 8, 20, dtype, generator)
        target = torch.randint(0, 3, (16,), generator=generator)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        model.register_optimizer_hook(optimizer)
        losses = []
        for _ in range(30):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(X), target)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        assert losses[-1] < losses[0]

    def test_bimap_weights_on_stiefel(self, device, dtype, generator):
        """BiMap weights satisfy W^T W = I"""
        model = make_model(device, dtype, generator)
        for layer in model.rawandcov_spdnet_layers:
            if isinstance(layer, BiMapTwoStream):
                W = layer.weight
                assert_close(W.T @ W, torch.eye(W.shape[1], dtype=dtype))

    def test_softmax(self, device, dtype, generator):
        """With softmax, outputs sum to one"""
        model = make_model(device, dtype, generator, softmax=True)
        out = model(random_raw(4, 8, 20, dtype, generator))
        assert_close(out.sum(-1), torch.ones(4, dtype=dtype))

    def test_get_last_tensor(self, device, dtype, generator):
        """get_last_tensor returns (log Sigma, X) of the last layer sizes"""
        model = make_model(device, dtype, generator)
        log_sigma, raw = model.get_last_tensor(random_raw(3, 8, 20, dtype, generator))
        assert log_sigma.shape == (3, 4, 4)
        assert raw.shape == (3, 4, 20)
        assert_close(log_sigma, log_sigma.transpose(-1, -2))

    def test_reproducibility_with_generator(self, device, dtype):
        """Same generator gives the same BiMap weights"""
        models = [
            make_model(device, dtype, torch.Generator().manual_seed(0))
            for _ in range(2)
        ]
        for layer1, layer2 in zip(
            models[0].rawandcov_spdnet_layers,
            models[1].rawandcov_spdnet_layers,
            strict=True,
        ):
            if isinstance(layer1, BiMapTwoStream):
                assert_close(layer1.weight, layer2.weight)

    def test_repr_hash_and_layers_str(self, device, dtype, generator):
        """String representations and hash"""
        model = make_model(device, dtype, generator)
        assert str(model) == repr(model)
        assert "rawandcov_SPDnet(" in repr(model)
        layers = model.layers_str()
        assert "rawandcov_SPDnet Layers:" in layers
        assert "\r" not in layers
        assert "VecTwoStream()" in layers
        assert len(model.get_model_hash()) == 8
        other = make_model(device, dtype, generator, mixing="all")
        assert model.get_model_hash() != other.get_model_hash()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"logeig_type": "blabla"},
            {"reeig_mode": "blabla"},
            {"mixing_alpha": 0.0},
            {"logeig_mixing_alpha": 0.0},
            {"logeig_mixing_alpha": 1.5},
            {"mixing": True},
            {"mixing": "blabla"},
            {"hidden_layers_size": []},
        ],
    )
    def test_invalid_options(self, kwargs, device, dtype, generator):
        """Invalid options raise an AssertionError"""
        with pytest.raises(AssertionError):
            make_model(device, dtype, generator, **kwargs)


@pytest.mark.parametrize("estimator", ["scm", "ledoit_wolf"])
def test_mixing_estimator(estimator, device, dtype, generator):
    """mixing_estimator reaches every Mixing layer, and the model trains."""
    model = rawandcov_SPDnet(
        input_dim=10,
        hidden_layers_size=[8, 6],
        output_dim=3,
        n_samples=20,
        mixing="all",
        logeig_type="mixing",
        mixing_estimator=estimator,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    mixings = [
        layer
        for layer in model.rawandcov_spdnet_layers
        if isinstance(layer, MixingTwoStream)
    ]
    assert len(mixings) == 2
    assert all(layer.estimator == estimator for layer in mixings)
    assert all(layer.assume_centered is False for layer in mixings)
    assert f"mixing_estimator='{estimator}'" in repr(model)
    X = torch.randn(4, 10, 20, device=device, dtype=dtype, generator=generator)
    out = model(X)
    assert out.shape == (4, 3)
    out.sum().backward()


def test_invalid_mixing_estimator():
    with pytest.raises(AssertionError):
        rawandcov_SPDnet(
            input_dim=10,
            hidden_layers_size=[8],
            output_dim=3,
            n_samples=20,
            mixing_estimator="oas",
        )


def test_mixing_assume_centered_reaches_every_layer(device, dtype, generator):
    model = rawandcov_SPDnet(
        input_dim=10,
        hidden_layers_size=[8, 6],
        output_dim=3,
        n_samples=20,
        mixing="all",
        mixing_assume_centered=True,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    mixings = [
        layer
        for layer in model.rawandcov_spdnet_layers
        if isinstance(layer, MixingTwoStream)
    ]
    assert mixings and all(layer.assume_centered is True for layer in mixings)


class TestKronHead:
    """Kronecker head on the raw stream (kron_head=True)"""

    def test_kron_head_alone(self, dtype, generator):
        """logit_c = u_c^T W b_c + bias_c, u_c = A^T mix_c, i.e. a linear layer
        on vec(W) with weights B^T kron A, mixed per class"""
        head = KronHead(5, 12, 3, k1=2, dtype=dtype, generator=generator)
        W = random_raw(4, 5, 12, dtype, generator)
        out = head(W)
        assert out.shape == (4, 3)
        u = head.A.T @ head.mix
        assert_close(out, torch.einsum("pc,bpn,nc->bc", u, W, head.B) + head.bias)
        with torch.no_grad():
            Z = head.A @ W[0] @ head.B
            K = torch.kron(head.B.T.contiguous(), head.A)
            assert_close(Z.T.reshape(-1), K @ W[0].T.reshape(-1))

    def test_default_has_no_head(self, device, dtype, generator):
        """kron_head=False: one output, Linear on [coord(log); vec(W)]"""
        model = make_model(device, dtype, generator, logeig_type="whitened")
        assert not hasattr(model, "kron")
        out = model(random_raw(5, 8, 20, dtype, generator))
        assert torch.is_tensor(out) and out.shape == (5, 3)

    @pytest.mark.parametrize("logeig_type", ["raw", "whitened"])
    @pytest.mark.parametrize("hidden_layers", [[4], [6, 4]])
    def test_kron_head_forward(
        self, logeig_type, hidden_layers, device, dtype, generator
    ):
        """Two logits: SPD stream (coord(log) + Linear) and raw stream (head
        applied to the raw output of the LogEig: V or Sigma^{-1/2} V)"""
        model = make_model(
            device,
            dtype,
            generator,
            hidden_layers_size=hidden_layers,
            logeig_type=logeig_type,
            kron_head=True,
            kron_k1=3,
        )
        n_last = hidden_layers[-1]
        assert isinstance(model.vectorization, VecLogOnly)
        assert model.linear.in_features == n_last * (n_last + 1) // 2
        X = random_raw(5, 8, 20, dtype, generator)
        logits_spd, logits_raw = model(X)
        assert logits_spd.shape == logits_raw.shape == (5, 3)
        log_sigma, raw = model.get_last_tensor(X)
        assert_close(logits_spd, model.linear(sym_matrix_to_coordinates(log_sigma)))
        assert_close(logits_raw, model.kron(raw))

    @pytest.mark.parametrize("logeig_type", ["raw", "whitened"])
    def test_kron_head_backward(self, logeig_type, device, dtype, generator):
        """Both losses reach every parameter (BiMap, Linear, head) and X"""
        model = make_model(
            device, dtype, generator, logeig_type=logeig_type, kron_head=True
        )
        X = random_raw(6, 8, 20, dtype, generator).requires_grad_(True)
        target = torch.randint(0, 3, (6,), generator=generator)
        logits_spd, logits_raw = model(X)
        ce = torch.nn.functional.cross_entropy
        (ce(logits_spd, target) + ce(logits_raw, target)).backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name
            assert param.grad.abs().sum() > 0, name
        assert torch.isfinite(X.grad).all() and X.grad.abs().sum() > 0

    def test_kron_head_reproducible_and_repr(self, device, dtype):
        models = [
            make_model(device, dtype, torch.Generator().manual_seed(0), kron_head=True)
            for _ in range(2)
        ]
        assert_close(models[0].kron.B, models[1].kron.B)
        assert "kron_head=True" in repr(models[0])
        assert "KronHead(" in models[0].layers_str()
        plain = make_model(device, dtype, torch.Generator().manual_seed(0))
        assert models[0].get_model_hash() != plain.get_model_hash()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"kron_head": True, "logeig_type": "mixing"},
            {"kron_head": True, "softmax": True},
            {"kron_head": True, "kron_k1": 0},
        ],
    )
    def test_kron_head_invalid(self, kwargs, device, dtype, generator):
        with pytest.raises(AssertionError):
            make_model(device, dtype, generator, **kwargs)
