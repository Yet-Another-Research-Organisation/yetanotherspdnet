import zlib

import torch
from torch import nn

from yetanotherspdnet.functions.spd_linalg import SymMatrixToCoordinates
from yetanotherspdnet.nn.rawandcov_base import (
    BiMapTwoStream,
    LogEigTwoStream,
    LogEigWhitenedTwoStream,
    MixingTwoStream,
    ReEigTwoStream,
    VecTwoStream,
)


class VecLogOnly(nn.Module):
    r"""
    Vectorization of the covariance stream only:
    :math:`(L, W) \mapsto z = \mathrm{coord}(L)`. The raw stream is dropped.
    The layer has no parameter.
    """

    def forward(
        self,
        data_sym: torch.Tensor,
        data_raw: torch.Tensor,  # noqa: ARG002 (same interface as VecTwoStream)
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        data_sym : torch.Tensor of shape (..., n_features, n_features)
            Batch of symmetric matrices

        data_raw : torch.Tensor of shape (..., n_features, n_samples)
            Batch of raw data (not used)

        Returns
        -------
        data_vec : torch.Tensor of shape (..., n_features*(n_features+1)//2)
            Euclidean orthonormal coordinates of data_sym
        """
        return SymMatrixToCoordinates.apply(data_sym)

    def __repr__(self) -> str:
        return "VecLogOnly()"


class KronHead(nn.Module):
    r"""
    Structured linear classifier of the raw stream (Kronecker head):

    .. math::
        \mathrm{logit}_c = \sum_{k=1}^{k_1} M_{kc}\, a_k^\top W\, b_c + \beta_c
                         = u_c^\top W\, b_c + \beta_c,
        \qquad u_c = A^\top m_c

    for W of shape (n_features, n_samples): :math:`A \in \mathbb{R}^{k_1 \times p}`
    holds :math:`k_1` spatial filters shared by all classes,
    :math:`B \in \mathbb{R}^{n \times C}` one temporal filter per class and
    :math:`M \in \mathbb{R}^{k_1 \times C}` the per-class mixing of the spatial
    filters. It is a linear layer on vec(W) whose weights are
    :math:`B^\top \otimes A`, with :math:`k_1 p + n C + k_1 C + C` parameters
    instead of :math:`p n C + C`.
    """

    def __init__(
        self,
        n_features: int,
        n_samples: int,
        output_dim: int,
        k1: int = 4,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float64,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_samples = n_samples
        self.output_dim = output_dim
        self.k1 = k1

        def randn(*shape):
            return torch.randn(shape, generator=generator, dtype=dtype, device=device)

        # k1 spatial filters shared by all classes
        self.A = nn.Parameter(randn(k1, n_features) / n_features**0.5)
        # one temporal filter per class
        self.B = nn.Parameter(randn(n_samples, output_dim) / n_samples**0.5)
        # per-class mixing of the k1 spatial filters
        self.mix = nn.Parameter(randn(k1, output_dim) / k1**0.5)
        self.bias = nn.Parameter(torch.zeros(output_dim, dtype=dtype, device=device))

    def forward(self, data_raw: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        data_raw : torch.Tensor of shape (..., n_features, n_samples)
            Batch of raw data (output of the raw stream)

        Returns
        -------
        torch.Tensor of shape (..., output_dim)
            Logits of the raw stream
        """
        Z = self.A @ data_raw @ self.B  # (..., k1, output_dim)
        return (Z * self.mix).sum(-2) + self.bias

    def __repr__(self) -> str:
        return (
            f"KronHead(n_features={self.n_features}, n_samples={self.n_samples}, "
            f"output_dim={self.output_dim}, k1={self.k1})"
        )


class rawandcov_SPDnet(nn.Module):
    _MIXING_MODES = ("none", "hidden", "before_logeig", "all")

    def __init__(
        self,
        input_dim: int,
        hidden_layers_size: list[int],
        output_dim: int,
        n_samples: int,
        softmax: bool = False,
        reeig_eps: float = 1e-3,
        reeig_mode: str = "whitening_Q",
        mixing: str = "none",
        mixing_alpha: float = 0.5,
        logeig_mixing_alpha: float | None = None,
        mixing_estimator: str = "scm",
        mixing_assume_centered: bool = False,
        logeig_type: str = "raw",
        kron_head: bool = False,
        kron_k1: int = 4,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float64,
        generator: torch.Generator | None = None,
    ) -> None:
        r"""
        Two-stream SPDnet model (covariance + raw data) with hidden layers

        Each hidden block is BiMapTwoStream -> ReEigTwoStream, optionally
        followed by MixingTwoStream. The network ends with a two-stream LogEig
        layer, VecTwoStream and a linear layer:

        .. math::
            (\Sigma, X) \to [\text{BiMap} \to \text{ReEig} \to (\text{Mixing})]
            \times L \to \text{LogEig} \to \text{Vec} \to \text{Linear}

        Parameters
        ----------
        input_dim : int
            Input dimension of the network (number of features of X)

        hidden_layers_size : List[int]
            List of hidden layer sizes

        output_dim : int
            Output dimension of the network

        n_samples : int
            Number of samples (columns) of the raw data X.
            Needed for the input size of the linear layer, since vec(X) is
            fed to the classifier.

        softmax : bool, optional
            Whether to apply softmax to output. Default is False

        reeig_eps : float, optional
            Regularization value for ReEig. Default is 1e-3

        reeig_mode : str, optional
            Transformation of the raw data in ReEigTwoStream.
            Default is "whitening_Q".
            Choices are: "projection", "whitening_Q", "whitening_Sigma"

        mixing : str, optional
            Where to add MixingTwoStream layers.
            Default is "none".
            Choices are:
            "none" (no Mixing layer),
            "hidden" (between the hidden blocks, i.e., after each ReEig
            except the last one),
            "before_logeig" (only after the last ReEig, just before LogEig),
            "all" (after each ReEig)

        mixing_alpha : float, optional
            Fixed mixing weight, in (0, 1], of every MixingTwoStream layer added
            by the `mixing` option. Same value for all of them. Default is 0.5

        logeig_mixing_alpha : float, optional
            Fixed mixing weight, in (0, 1], of the "mixing" LogEig only
            (logeig_type="mixing"), which classifies log M with
            :math:`M = \alpha\,\Sigma + (1-\alpha)\,\tfrac{1}{n} X X^\top`.
            Default is None: same value as mixing_alpha

        mixing_estimator : str, optional
            Covariance estimator of the raw data used by every MixingTwoStream
            layer: "scm" (sample covariance matrix (1/n) X X^T) or
            "ledoit_wolf" (Ledoit-Wolf shrinkage). Default is "scm"

        mixing_assume_centered : bool, optional
            assume_centered of every MixingTwoStream layer. False: X is
            recentered and divided by n - 1 before the estimator. True: X is
            used as it is, divided by n. Default is False

        logeig_type : str, optional
            Two-stream LogEig layer to use.
            Default is "raw".
            Choices are: "raw" (LogEigTwoStream, (log Sigma, X)),
            "whitened" (LogEigWhitenedTwoStream, (log Sigma, Sigma^{-1/2} X)) and
            "mixing" (log M only, with
            M = alpha Sigma + (1 - alpha) (1/n) X X^T and alpha =
            logeig_mixing_alpha: a Mixing layer is always placed before LogEig
            and the raw stream is not fed to the classifier)

        kron_head : bool, optional
            If True, the raw stream leaves through a :class:`KronHead`
            (structured linear layer u_c^T W b_c) instead of vec + Linear, and
            the forward returns two logits: (logits of the SPD stream, logits
            of the raw stream). The SPD stream keeps coord(log) + Linear. The
            raw stream fed to the head is the output of the LogEig: V with
            logeig_type="raw", Sigma^{-1/2} V with "whitened". Not available
            with logeig_type="mixing", whose raw stream has no output.
            Default is False

        kron_k1 : int, optional
            Number of shared spatial filters of the KronHead. Default is 4

        device : torch.device, optional
            Device to run model on. Default is torch.device('cpu')

        dtype : torch.dtype, optional
            Data type of the layer. Default is torch.float64

        generator : torch.Generator, optional
            Generator to ensure reproducibility. Default is None
        """
        super().__init__()
        assert len(hidden_layers_size) > 0, "hidden_layers_size must not be empty"

        assert logeig_type in [
            "raw",
            "whitened",
            "mixing",
        ], f"logeig_type must be 'raw', 'whitened' or 'mixing', got {logeig_type}"

        assert (
            reeig_mode in ReEigTwoStream._MODES
        ), f"reeig_mode must be one of {ReEigTwoStream._MODES}, got {reeig_mode}"

        assert (
            mixing in self._MIXING_MODES
        ), f"mixing must be one of {self._MIXING_MODES}, got {mixing}"

        assert 0 < mixing_alpha <= 1, "mixing_alpha must be in (0, 1]"
        if logeig_mixing_alpha is None:
            logeig_mixing_alpha = mixing_alpha
        assert 0 < logeig_mixing_alpha <= 1, "logeig_mixing_alpha must be in (0, 1]"
        assert kron_k1 >= 1, "kron_k1 must be >= 1"
        assert not (
            kron_head and softmax
        ), "kron_head returns logits: use softmax=False"
        assert not (kron_head and logeig_type == "mixing"), (
            "kron_head gives the raw stream its own output: use "
            "logeig_type='whitened' (Sigma^{-1/2} V) or 'raw' (V), not 'mixing'"
        )
        assert mixing_estimator in MixingTwoStream._ESTIMATORS, (
            f"mixing_estimator must be one of {MixingTwoStream._ESTIMATORS}, "
            f"got {mixing_estimator}"
        )

        self.input_dim = input_dim
        self.hidden_layers_size = hidden_layers_size
        self.output_dim = output_dim
        self.n_samples = n_samples
        self.softmax = softmax

        self.reeig_eps = reeig_eps
        self.reeig_mode = reeig_mode

        self.mixing = mixing
        self.mixing_alpha = mixing_alpha
        self.logeig_mixing_alpha = logeig_mixing_alpha
        self.mixing_estimator = mixing_estimator
        self.mixing_assume_centered = mixing_assume_centered

        self.logeig_type = logeig_type
        self.kron_head = kron_head
        self.kron_k1 = kron_k1

        self.device = device
        self.dtype = dtype
        self.generator = generator

        # Create layers
        layers_size = [self.input_dim] + list(self.hidden_layers_size)
        n_blocks = len(self.hidden_layers_size)
        rawandcov_spdnet_layers: list[nn.Module] = []
        for i in range(n_blocks):
            rawandcov_spdnet_layers.append(
                BiMapTwoStream(
                    n_in=layers_size[i],
                    n_out=layers_size[i + 1],
                    device=self.device,
                    dtype=self.dtype,
                    generator=self.generator,
                )
            )
            rawandcov_spdnet_layers.append(
                ReEigTwoStream(
                    eps=self.reeig_eps,
                    mode=self.reeig_mode,
                    dim=layers_size[i + 1],
                )
            )
            is_last = i == n_blocks - 1
            if is_last:
                # the "mixing" LogEig always takes the log of the mixed matrix
                add_mixing = self.logeig_type == "mixing" or self.mixing in (
                    "all",
                    "before_logeig",
                )
            else:
                add_mixing = self.mixing in ("all", "hidden")
            if add_mixing:
                rawandcov_spdnet_layers.append(
                    MixingTwoStream(
                        # logeig_mixing_alpha only for the Mixing of the "mixing"
                        # LogEig (log M only); mixing_alpha everywhere else
                        alpha=(
                            self.logeig_mixing_alpha
                            if is_last and self.logeig_type == "mixing"
                            else self.mixing_alpha
                        ),
                        dim=layers_size[i + 1],
                        estimator=self.mixing_estimator,
                        assume_centered=self.mixing_assume_centered,
                    )
                )

        if self.logeig_type in ("raw", "mixing"):
            rawandcov_spdnet_layers.append(
                LogEigTwoStream(dim=self.hidden_layers_size[-1])
            )
        else:
            rawandcov_spdnet_layers.append(
                LogEigWhitenedTwoStream(dim=self.hidden_layers_size[-1])
            )

        self.rawandcov_spdnet_layers = nn.ModuleList(rawandcov_spdnet_layers)

        # Create final layer(s)
        n_last = self.hidden_layers_size[-1]
        if self.kron_head:
            # SPD stream: coord(log) + Linear; raw stream: KronHead
            self.vectorization = VecLogOnly()
            n_linear = n_last * (n_last + 1) // 2
        elif self.logeig_type == "mixing":
            # log M only: the raw stream is not fed to the classifier
            self.vectorization = VecLogOnly()
            n_linear = n_last * (n_last + 1) // 2
        else:
            self.vectorization = VecTwoStream()
            n_linear = n_last * (n_last + 1) // 2 + n_last * self.n_samples
        self.linear = nn.Linear(
            n_linear,
            self.output_dim,
            dtype=self.dtype,
            device=self.device,
        )

        if self.kron_head:
            self.kron = KronHead(
                n_features=n_last,
                n_samples=self.n_samples,
                output_dim=self.output_dim,
                k1=self.kron_k1,
                device=self.device,
                dtype=self.dtype,
                generator=self.generator,
            )

        if self.softmax:
            self.softmax_layer = nn.Softmax(dim=-1)

    @staticmethod
    def sample_covariance(data_raw: torch.Tensor) -> torch.Tensor:
        r"""Sample covariance :math:`\frac{1}{n} X X^\top` of the raw data

        Parameters
        ----------
        data_raw : torch.Tensor of shape (..., n_features, n_samples)
            Batch of raw data

        Returns
        -------
        torch.Tensor of shape (..., n_features, n_features)
            Batch of sample covariance matrices
        """
        return data_raw @ data_raw.transpose(-1, -2) / data_raw.shape[-1]

    def get_last_tensor(
        self, data_raw: torch.Tensor, data_cov: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the two tensors at the output of the two-stream layers
        (after LogEig), rather than the output of the final layer

        Parameters
        ----------
        data_raw : torch.Tensor of shape (..., input_dim, n_samples)
            Batch of raw data

        data_cov : torch.Tensor of shape (..., input_dim, input_dim), optional
            Batch of SPD matrices associated with the raw data.
            If None, the sample covariance (1/n) X X^T is used. Default is None

        Returns
        -------
        data_log : torch.Tensor of shape (..., n_last, n_last)
            Batch of matrix logarithms

        data_raw_transformed : torch.Tensor of shape (..., n_last, n_samples)
            Batch of transformed raw data
        """
        if data_cov is None:
            data_cov = self.sample_covariance(data_raw)
        for layer in self.rawandcov_spdnet_layers:
            data_cov, data_raw = layer(data_cov, data_raw)
        return data_cov, data_raw

    def forward(
        self, data_raw: torch.Tensor, data_cov: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of the two-stream SPDnet

        Parameters
        ----------
        data_raw : torch.Tensor of shape (..., input_dim, n_samples)
            Batch of raw data

        data_cov : torch.Tensor of shape (..., input_dim, input_dim), optional
            Batch of SPD matrices associated with the raw data.
            If None, the sample covariance (1/n) X X^T is used. Default is None

        Returns
        -------
        torch.Tensor of shape (..., output_dim)
            Output tensor. With kron_head=True, a pair (logits of the SPD
            stream, logits of the raw stream), each of shape (..., output_dim)
        """
        # Run through two-stream layers
        data_log, data_raw = self.get_last_tensor(data_raw, data_cov)
        # Run through final layer(s)
        X = self.vectorization(data_log, data_raw)
        X = self.linear(X)
        if self.kron_head:
            return X, self.kron(data_raw)
        # Apply softmax if required
        if self.softmax:
            X = self.softmax_layer(X)
        return X

    def register_optimizer_hook(self, optimizer: torch.optim.Optimizer) -> None:
        """
        Register optimizer hooks for all layers with dynamic parametrization.
        No two-stream layer has a dynamic parametrization yet, so this does
        nothing for now. Kept for compatibility with SPDnet training scripts.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            The optimizer used for training
        """
        for module in self.modules():
            if (
                hasattr(module, "register_optimizer_hook")
                and module is not self
                and getattr(module, "is_dynamic", False) is True
            ):
                module.register_optimizer_hook(optimizer)

    def __repr__(self) -> str:
        """
        String representation of rawandcov_SPDnet
        """
        return (
            f"rawandcov_SPDnet(\n"
            f"  input_dim={self.input_dim},\n"
            f"  hidden_layers_size={self.hidden_layers_size},\n"
            f"  output_dim={self.output_dim},\n"
            f"  n_samples={self.n_samples},\n"
            f"  softmax={self.softmax},\n"
            f"  reeig_eps={self.reeig_eps},\n"
            f"  reeig_mode='{self.reeig_mode}',\n"
            f"  mixing='{self.mixing}',\n"
            f"  mixing_alpha={self.mixing_alpha},\n"
            f"  logeig_mixing_alpha={self.logeig_mixing_alpha},\n"
            f"  mixing_estimator='{self.mixing_estimator}',\n"
            f"  mixing_assume_centered={self.mixing_assume_centered},\n"
            f"  logeig_type='{self.logeig_type}',\n"
            f"  kron_head={self.kron_head},\n"
            f"  kron_k1={self.kron_k1},\n"
            f"  device={self.device},\n"
            f"  dtype={self.dtype},\n"
            f"  generator={self.generator},\n"
            f")"
        )

    def __str__(self) -> str:
        """
        String representation of rawandcov_SPDnet

        Returns
        -------
        str
            String representation of rawandcov_SPDnet
        """
        return self.__repr__()

    def layers_str(self) -> str:
        """Return a formatted string listing the layers of rawandcov_SPDnet."""
        string = self.__repr__() + "\n\nrawandcov_SPDnet Layers:\n"
        string += "------------------------\n"
        for i, layer in enumerate(self.rawandcov_spdnet_layers):
            string += f"  ({i}). {layer}\n"
        string += f"  ({len(self.rawandcov_spdnet_layers)}). {self.vectorization}\n"
        string += f"  ({len(self.rawandcov_spdnet_layers) + 1}). {self.linear}\n"
        if self.kron_head:
            string += f"  (raw stream). {self.kron}\n"
        if self.softmax:
            string += f"  ({len(self.rawandcov_spdnet_layers) + 2}). Softmax(dim=-1)\n"
        return string

    def create_model_name_hash(self) -> str:
        """Creates a very short hash of the model name based on the model parameters

        Returns
        -------
        str
            Short hash of model name (8 characters)
        """
        crc_hash = zlib.crc32(self.__str__().encode("utf-8")) & 0xFFFFFFFF
        self.model_hash = f"{crc_hash:08x}"
        return self.model_hash

    def get_model_hash(self) -> str:
        """Returns the model hash

        Returns
        -------
        str
            Model hash
        """
        if not hasattr(self, "model_hash"):
            self.create_model_name_hash()
        return self.model_hash
