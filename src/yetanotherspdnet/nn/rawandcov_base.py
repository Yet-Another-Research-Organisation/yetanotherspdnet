"""Two-stream (covariance + raw data) SPDnet layers."""

import torch
from torch import nn
from torch.nn.utils import parametrizations

from ..functions.covariance import LedoitWolfCovariance, SampleCovariance
from ..functions.rawandcov_linalg import (
    CongruenceAndProjection,
    CoordinatesAndVec,
    EighReLuAndProjection,
    EighReLuAndWhitening,
    LogmAndWhitening,
    LogmTwoStream,
)
from ..random.stiefel import _init_weights_stiefel


class BiMapTwoStream(nn.Module):
    r"""
    Two-stream BiMap layer: :math:`(\Sigma, X) \mapsto (W^\top \Sigma W, W^\top X)`.

    The same weight :math:`W \in \mathbb{R}^{n_{in} \times n_{out}}`, on the
    Stiefel manifold, is applied to the SPD matrices (congruence) and to the
    associated raw data (projection). If :math:`\Sigma = \frac{1}{n} X X^\top`,
    the outputs satisfy :math:`P = \frac{1}{n} Y Y^\top`.

    The orthogonality constraint :math:`W^\top W = I` is enforced with the
    orthogonal parametrization of torch.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        parametrized: bool = True,
        parametrization_options: dict | None = None,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float64,
        generator: torch.Generator | None = None,
    ) -> None:
        """
        Build a two-stream BiMap layer.

        Parameters
        ----------
        n_in : int
            Number of input features (p1 in the note)

        n_out : int
            Number of output features (p2 in the note), n_out <= n_in

        parametrized : bool, optional
            Whether to enforce the orthogonality constraint W^T W = I with
            the orthogonal parametrization of torch. Default is True

        parametrization_options : dict, optional
            Options for torch.nn.utils.parametrizations.orthogonal
            (e.g., orthogonal_map). Default is None

        device : torch.device, optional
            Device on which the layer is initialized.
            Default is torch.device("cpu")

        dtype : torch.dtype, optional
            Data type of the layer. Default is torch.float64

        generator : torch.Generator, optional
            Generator to ensure reproducibility. Default is None
        """
        super().__init__()
        assert n_out <= n_in, "must have n_out <= n_in"
        self.n_in = n_in
        self.n_out = n_out
        self.parametrized = parametrized
        self.parametrization_options = parametrization_options
        self.device = device
        self.dtype = dtype
        self.generator = generator

        # create the weight W (n_in x n_out) and initialize it on the Stiefel manifold
        self.weight = nn.Parameter(
            torch.empty((n_in, n_out), dtype=dtype, device=device), requires_grad=True
        )
        with torch.no_grad():
            _init_weights_stiefel(self.weight, generator=self.generator)

        # constraint W^T W = I with the orthogonal parametrization of torch
        if self.parametrized:
            parametrizations.orthogonal(
                module=self, name="weight", **(self.parametrization_options or {})
            )

        # two-stream BiMap function, with the hand-derived backward
        self.bimap_fun = CongruenceAndProjection.apply

    def forward(
        self, data_cov: torch.Tensor, data_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the two-stream BiMap layer

        Parameters
        ----------
        data_cov : torch.Tensor of shape (..., n_in, n_in)
            Batch of SPD matrices

        data_raw : torch.Tensor of shape (..., n_in, n_samples)
            Batch of raw data associated with the SPD matrices

        Returns
        -------
        data_cov_transformed : torch.Tensor of shape (..., n_out, n_out)
            Batch of transformed SPD matrices

        data_raw_transformed : torch.Tensor of shape (..., n_out, n_samples)
            Batch of projected raw data
        """
        # apply the same W to both streams
        return self.bimap_fun(data_cov, data_raw, self.weight)

    def __repr__(self) -> str:
        """
        Representation of the layer

        Returns
        -------
        str
            Representation of the layer
        """
        return (
            f"BiMapTwoStream(n_in={self.n_in}, n_out={self.n_out}, "
            f"parametrized={self.parametrized}, "
            f"parametrization_options={self.parametrization_options}, "
            f"device={self.device}, dtype={self.dtype}, generator={self.generator})"
        )


class ReEigTwoStream(nn.Module):
    r"""
    Two-stream ReEig layer: :math:`(\Sigma, X) \mapsto (Q, V)` with
    :math:`Q = U \max(\varepsilon I, \Lambda) U^\top` and, depending on
    ``mode``,

    - ``"projection"``: :math:`V = U\, \mathrm{ReLU}(U^\top X)`;
    - ``"whitening_Q"``: :math:`V = Q^{1/2}\, \mathrm{ReLU}(Q^{-1/2} X)`;
    - ``"whitening_Sigma"``:
      :math:`V = \Sigma^{1/2}\, \mathrm{ReLU}(\Sigma^{-1/2} X)`,

    where :math:`\Sigma = U \Lambda U^\top`. The SPD stream is the classical
    ReEig layer. The layer has no parameter.
    """

    _MODES = ("projection", "whitening_Q", "whitening_Sigma")

    def __init__(
        self, eps: float = 1e-4, mode: str = "whitening_Q", dim: int | None = None
    ) -> None:
        """
        Build a two-stream ReEig layer.

        Parameters
        ----------
        eps : float, optional
            Value of rectification of the eigenvalues. Default is 1e-4

        mode : str, optional
            Transformation of the raw data: "projection", "whitening_Q" or
            "whitening_Sigma". Default is "whitening_Q"

        dim : int, optional
            Dimension of the SPD matrices. Default is None.
            Used for logging purposes.
        """
        super().__init__()
        assert mode in self._MODES, f"mode must be one of {self._MODES}"
        self.eps = eps
        self.mode = mode
        self.dim = dim

    def forward(
        self, data_cov: torch.Tensor, data_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the two-stream ReEig layer

        Parameters
        ----------
        data_cov : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        data_raw : torch.Tensor of shape (..., n_features, n_samples)
            Batch of raw data associated with the SPD matrices

        Returns
        -------
        data_cov_transformed : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices with rectified eigenvalues

        data_raw_transformed : torch.Tensor of shape (..., n_features, n_samples)
            Batch of transformed raw data
        """
        if self.mode == "projection":
            return EighReLuAndProjection.apply(data_cov, data_raw, self.eps)
        whitening = "Q" if self.mode == "whitening_Q" else "Sigma"
        return EighReLuAndWhitening.apply(data_cov, data_raw, self.eps, whitening)

    def __repr__(self) -> str:
        """
        Representation of the layer

        Returns
        -------
        str
            Representation of the layer
        """
        return f"ReEigTwoStream(eps={self.eps}, mode={self.mode!r}, dim={self.dim})"


class LogEigTwoStream(nn.Module):
    r"""
    Two-stream LogEig layer, version 1: :math:`(\Sigma, X) \mapsto (\log\Sigma, X)`.

    The SPD stream is the classical LogEig layer, and the raw data are left
    unchanged. The layer has no parameter; it is usually followed by
    :class:`VecTwoStream`.
    """

    def __init__(self, dim: int | None = None) -> None:
        """
        Build a two-stream LogEig layer, version 1.

        Parameters
        ----------
        dim : int, optional
            Dimension of the SPD matrices. Default is None.
            Used for logging purposes.
        """
        super().__init__()
        self.dim = dim

    def forward(
        self, data_cov: torch.Tensor, data_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the two-stream LogEig layer, version 1

        Parameters
        ----------
        data_cov : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        data_raw : torch.Tensor of shape (..., n_features, n_samples)
            Batch of raw data associated with the SPD matrices

        Returns
        -------
        data_log : torch.Tensor of shape (..., n_features, n_features)
            Batch of matrix logarithms of the SPD matrices

        data_raw_transformed : torch.Tensor of shape (..., n_features, n_samples)
            Batch of raw data (unchanged)
        """
        return LogmTwoStream.apply(data_cov, data_raw)

    def __repr__(self) -> str:
        """
        Representation of the layer

        Returns
        -------
        str
            Representation of the layer
        """
        return f"LogEigTwoStream(dim={self.dim})"


class LogEigWhitenedTwoStream(nn.Module):
    r"""
    Two-stream LogEig layer, version 2:
    :math:`(\Sigma, X) \mapsto (\log\Sigma, \Sigma^{-1/2} X)`.

    The SPD stream is the classical LogEig layer, and the raw data are whitened
    by the SPD matrices. The layer has no parameter; it is usually followed by
    :class:`VecTwoStream`.
    """

    def __init__(self, dim: int | None = None) -> None:
        """
        Build a two-stream LogEig layer, version 2.

        Parameters
        ----------
        dim : int, optional
            Dimension of the SPD matrices. Default is None.
            Used for logging purposes.
        """
        super().__init__()
        self.dim = dim

    def forward(
        self, data_cov: torch.Tensor, data_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the two-stream LogEig layer, version 2

        Parameters
        ----------
        data_cov : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        data_raw : torch.Tensor of shape (..., n_features, n_samples)
            Batch of raw data associated with the SPD matrices

        Returns
        -------
        data_log : torch.Tensor of shape (..., n_features, n_features)
            Batch of matrix logarithms of the SPD matrices

        data_raw_transformed : torch.Tensor of shape (..., n_features, n_samples)
            Batch of whitened raw data
        """
        return LogmAndWhitening.apply(data_cov, data_raw)

    def __repr__(self) -> str:
        """
        Representation of the layer

        Returns
        -------
        str
            Representation of the layer
        """
        return f"LogEigWhitenedTwoStream(dim={self.dim})"


class VecTwoStream(nn.Module):
    r"""
    Two-stream vectorization layer:
    :math:`(L, W) \mapsto z = [\mathrm{coord}(L)\,;\,\mathrm{vec}(W)]`, the
    vector fed to the classifier.

    :math:`\mathrm{coord}` gives the Euclidean orthonormal coordinates of a
    symmetric matrix (off-diagonal entries scaled by :math:`\sqrt{2}`).
    The layer has no parameter.
    """

    def forward(self, data_sym: torch.Tensor, data_raw: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the two-stream vectorization layer

        Parameters
        ----------
        data_sym : torch.Tensor of shape (..., n_features, n_features)
            Batch of symmetric matrices

        data_raw : torch.Tensor of shape (..., n_features, n_samples)
            Batch of raw data

        Returns
        -------
        data_vec : torch.Tensor of shape (..., n_features*(n_features+1)//2 + n_features*n_samples)
            Batch of concatenated vectors
        """
        return CoordinatesAndVec.apply(data_sym, data_raw)

    def __repr__(self) -> str:
        """
        Representation of the layer

        Returns
        -------
        str
            Representation of the layer
        """
        return "VecTwoStream()"


class MixingTwoStream(nn.Module):
    r"""
    Two-stream Mixing layer (Euclidean path):
    :math:`(\Sigma, X) \mapsto (P, Y)` with

    .. math::
        P = \alpha\,\Sigma + (1-\alpha)\,C(X), \qquad Y = X,

    where :math:`C(X)` is a covariance estimate of the raw data
    (yetanotherspdnet.functions.covariance). With assume_centered=False
    (default), it is computed on the recentered data
    :math:`X_c = X - \bar{x} 1^\top`; with assume_centered=True, on X as it is:

    - "scm": sample covariance matrix, :math:`\tfrac{1}{n-1} X_c X_c^\top`
      or :math:`\tfrac{1}{n} X X^\top` (SampleCovariance);
    - "ledoit_wolf": Ledoit-Wolf shrinkage of this sample covariance towards
      :math:`\nu I`, :math:`\nu` = mean of its eigenvalues
      (LedoitWolfCovariance), better conditioned when n is small compared to p.

    It restores the link between both streams after a layer that partially breaks it.
    The mixing weight :math:`\alpha` is fixed: the layer has no learnable parameter.
    """

    _ESTIMATORS = ("scm", "ledoit_wolf")

    def __init__(
        self,
        alpha: float = 0.5,
        dim: int | None = None,
        estimator: str = "scm",
        assume_centered: bool = False,
    ) -> None:
        """
        Build a two-stream Mixing layer.

        Parameters
        ----------
        alpha : float, optional
            Fixed mixing weight, in (0, 1]. alpha = 1 leaves the SPD matrices
            unchanged. Default is 0.5

        dim : int, optional
            Dimension of SPD matrices. Default is None.
            Used for logging purposes.

        estimator : str, optional
            Covariance estimator of the raw data: "scm" (sample covariance
            matrix) or "ledoit_wolf". Default is "scm"

        assume_centered : bool, optional
            Passed to the estimator. False: the mean of each feature over the
            samples is removed and the sum is divided by n - 1. True: the raw
            data are used as they are, divided by n (C = (1/n) X X^T for "scm").
            Default is False
        """
        super().__init__()
        assert 0 < alpha <= 1, "alpha must be in (0, 1]"
        assert (
            estimator in self._ESTIMATORS
        ), f"estimator must be one of {self._ESTIMATORS}, got {estimator}"
        self.alpha = alpha
        self.dim = dim
        self.estimator = estimator
        self.assume_centered = assume_centered

    def covariance(
        self, data_raw: torch.Tensor, assume_centered: bool | None = None
    ) -> torch.Tensor:
        """
        Covariance estimate of the raw data

        Parameters
        ----------
        data_raw : torch.Tensor of shape (..., n_features, n_samples)
            Batch of raw data

        assume_centered : bool, optional
            Overrides the value given to the layer. Default is None (the
            layer's value)

        Returns
        -------
        torch.Tensor of shape (..., n_features, n_features)
            Batch of covariance matrices
        """
        if assume_centered is None:
            assume_centered = self.assume_centered
        # the estimators of functions.covariance take (..., n_samples, n_features)
        data = data_raw.transpose(-1, -2)
        if self.estimator == "ledoit_wolf":
            return LedoitWolfCovariance.apply(data, assume_centered)
        return SampleCovariance.apply(data, assume_centered)

    def forward(
        self, data_cov: torch.Tensor, data_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the two-stream Mixing layer

        Parameters
        ----------
        data_cov : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        data_raw : torch.Tensor of shape (..., n_features, n_samples)
            Batch of raw data associated with the SPD matrices

        Returns
        -------
        data_cov_transformed : torch.Tensor of shape (..., n_features, n_features)
            Batch of mixed SPD matrices

        data_raw_transformed : torch.Tensor of shape (..., n_features, n_samples)
            Batch of raw data (unchanged)
        """
        mixed = self.alpha * data_cov + (1 - self.alpha) * self.covariance(data_raw)
        return mixed, data_raw

    def __repr__(self) -> str:
        """
        Representation of the layer

        Returns
        -------
        str
            Representation of the layer
        """
        return (
            f"MixingTwoStream(alpha={self.alpha}, dim={self.dim}, "
            f"estimator='{self.estimator}', assume_centered={self.assume_centered})"
        )
