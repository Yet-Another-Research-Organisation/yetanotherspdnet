"""Symmetrized KL geometry: GAH curve and means, Jeffreys std and divergences, Kubo-Ando mean."""

import math

import torch
from torch.autograd import Function

from yetanotherspdnet._deprecation import _deprecated
from yetanotherspdnet.functions.scalar_functions import (
    inv_sqrt,
    std_from_variance,
    zero_where_zero_std,
)
from yetanotherspdnet.functions.spd_linalg import (
    eigh_operation,
    eigh_operation_grad,
    inv_SPD,
    symmetric_eigh,
)

from .affine_invariant import (
    AffineInvariantGeodesic,
    affine_invariant_geodesic,
)
from .euclidean import (
    ArithmeticMean,
    EuclideanGeodesic,
    arithmetic_mean,
    euclidean_geodesic,
)
from .kullback_leibler import (
    HarmonicCurve,
    HarmonicMean,
    harmonic_curve,
    harmonic_mean,
)


def geometric_euclidean_harmonic_curve(
    point1: torch.Tensor, point2: torch.Tensor, t: float | torch.Tensor
) -> torch.Tensor:
    r"""
    GAH curve: geometric mean of the Euclidean geodesic and the harmonic curve.

    .. math::

        \gamma(t) = G\big(E(t),\ H(t)\big), \qquad
        E(t) = (1-t)P_1 + tP_2, \qquad
        H(t) = \big((1-t)P_1^{-1} + tP_2^{-1}\big)^{-1}

    where :math:`E` is the Euclidean geodesic
    (:func:`~yetanotherspdnet.functions.spd_geometries.euclidean.euclidean_geodesic`),
    :math:`H` is the harmonic curve
    (:func:`~yetanotherspdnet.functions.spd_geometries.kullback_leibler.harmonic_curve`),
    and :math:`G` is the affine-invariant geometric mean of two points, the
    midpoint of the affine-invariant geodesic
    (:func:`~yetanotherspdnet.functions.spd_geometries.affine_invariant.affine_invariant_geodesic`
    at :math:`t = 1/2`).

    Parameters
    ----------
    point1 : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices

    point2 : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices

    t : float | torch.Tensor
        parameter on the path, should be in [0,1]

    Returns
    -------
    point : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices
    """
    if t == 0.0:
        return point1
    if t == 1.0:
        return point2
    point_euclidean = euclidean_geodesic(point1, point2, t)
    point_harmonic = harmonic_curve(point1, point2, t)
    return affine_invariant_geodesic(point_euclidean, point_harmonic, 0.5)


def GeometricEuclideanHarmonicCurve(
    point1: torch.Tensor, point2: torch.Tensor, t: float | torch.Tensor
) -> torch.Tensor:
    """
    GAH curve: geometric mean of the Euclidean geodesic and the harmonic curve.

    Parameters
    ----------
    point1 : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices

    point2 : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices

    t : float | torch.Tensor
        parameter on the path, should be in [0,1]

    Returns
    -------
    point : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices
    """
    if t == 0.0:
        return point1
    if t == 1.0:
        return point2
    point_euclidean = EuclideanGeodesic.apply(point1, point2, t)
    point_harmonic = HarmonicCurve.apply(point1, point2, t)
    return AffineInvariantGeodesic.apply(point_euclidean, point_harmonic, 0.5)


# -----------------------------------------------
# Geometric mean of arithmetic and harmonic means
# -----------------------------------------------
def geometric_arithmetic_harmonic_mean(
    data: torch.Tensor,
) -> torch.Tensor:
    r"""
    GAH mean: geometric mean of the arithmetic and harmonic means of a batch.

    .. math::

        \bar{P}_{GAH} = G\big(\bar{P}_{arith},\ \bar{P}_{harm}\big)

    with :math:`\bar{P}_{arith}` the arithmetic mean
    (:func:`~yetanotherspdnet.functions.spd_geometries.euclidean.arithmetic_mean`),
    :math:`\bar{P}_{harm}` the harmonic mean
    (:func:`~yetanotherspdnet.functions.spd_geometries.kullback_leibler.harmonic_mean`),
    and :math:`G` the affine-invariant geometric mean of two points.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices. The mean is computed along ... axes

    Returns
    -------
    mean : torch.Tensor of shape (n_features, n_features)
        Geometric mean of the arithmetic and harmonic means
    """
    if data.ndim == 2:
        return data
    mean_arithmetic = arithmetic_mean(data)
    mean_harmonic = harmonic_mean(data)
    return affine_invariant_geodesic(mean_arithmetic, mean_harmonic, 0.5)


def GeometricArithmeticHarmonicMean(
    data: torch.Tensor,
) -> torch.Tensor:
    """
    Geometric mean of the arithmetic and harmonic means.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices. The mean is computed along ... axes

    Returns
    -------
    mean : torch.Tensor of shape (n_features, n_features)
        Geometric mean of the arithmetic and harmonic means
    """
    if data.ndim == 2:
        return data
    mean_arithmetic = ArithmeticMean.apply(data)
    mean_harmonic = HarmonicMean.apply(data)
    return AffineInvariantGeodesic.apply(mean_arithmetic, mean_harmonic, 0.5)


# ---------------
# Scalar variance
# ---------------
def symmetrized_kullback_leibler_std_scalar(
    data: torch.Tensor, reference_point: torch.Tensor
) -> torch.Tensor:
    r"""
    Scalar standard deviation with respect to the Jeffreys divergence.

    The Jeffreys divergence is the symmetrized Kullback-Leibler divergence.

    .. math::

        \sigma^2 = \frac{1}{N}\sum_{i=1}^{N}
            \frac{\operatorname{tr}(G^{-1}P_i) + \operatorname{tr}(P_i^{-1}G)}{2}
            - n

    the average Jeffreys divergence between the batch's covariances and the
    reference point :math:`G` — symmetrizing
    :func:`~yetanotherspdnet.functions.spd_geometries.kullback_leibler.left_kullback_leibler_std_scalar`
    and
    :func:`~yetanotherspdnet.functions.spd_geometries.kullback_leibler.right_kullback_leibler_std_scalar`
    (the :math:`\log\det` terms cancel out).

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    reference_point : torch.Tensor of shape (n_features, n_features)
        SPD matrix (some kind of mean of data)

    Returns
    -------
    scalar_std : torch.Tensor of shape ()
        scalar standard deviation
    """
    return _symmetrized_kullback_leibler_std_scalar(data, reference_point)[0]


def _symmetrized_kullback_leibler_std_scalar(
    data: torch.Tensor, reference_point: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetrized KL scalar std and the inverses of data and G."""
    n_matrices = math.prod(data.shape[:-2])
    n_features = data.shape[-1]
    G_inv = inv_SPD(reference_point)
    data_inv = inv_SPD(data)
    term1 = torch.einsum("ik,...ki->", G_inv, data)
    term2 = torch.einsum("...ik,ki->", data_inv, reference_point)
    # clamp to avoid small numerical errors yielding small negative variance
    std_scalar = std_from_variance((term1 + term2) / 2 / n_matrices - n_features)
    return std_scalar, data_inv, G_inv


class SymmetrizedKullbackLeiblerStdScalar(Function):
    """Scalar standard deviation with respect to the symmetrized KL divergence."""

    @staticmethod
    def forward(ctx, data: torch.Tensor, reference_point: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the symmetrized KL scalar standard deviation.

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        reference_point : torch.Tensor of shape (n_features, n_features)
            SPD matrix (some kind of mean of data)

        Returns
        -------
        scalar_std : torch.Tensor of shape ()
            scalar standard deviation
        """
        std_scalar, data_inv, G_inv = _symmetrized_kullback_leibler_std_scalar(
            data, reference_point
        )
        ctx.n_matrices = math.prod(data.shape[:-2])
        ctx.save_for_backward(data, reference_point, data_inv, G_inv, std_scalar)
        return std_scalar

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Backward pass of the symmetrized KL scalar standard deviation.

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape ()
            Gradient of the loss with respect to the output of the scalar standard deviation Function

        Returns
        -------
        grad_input_data : torch.Tensor of shape (..., n_features, n_features)
            gradient of the loss with respect to the input data

        grad_input_reference_point : torch.Tensor of shape (n_features, n_features)
            gradient of the loss with respect to the input reference point
        """
        n_matrices = ctx.n_matrices
        data, reference_point, data_inv, G_inv, std_scalar = ctx.saved_tensors
        grad_input_data = (
            grad_output
            * (G_inv - data_inv @ reference_point @ data_inv)
            / 4
            / std_scalar
            / n_matrices
        )
        grad_input_G = (
            grad_output
            * arithmetic_mean(data_inv - G_inv @ data @ G_inv)
            / 4
            / std_scalar
        )
        # std = 0: zero subgradient instead of 0/0
        return (
            zero_where_zero_std(grad_input_data, std_scalar),
            zero_where_zero_std(grad_input_G, std_scalar),
        )


# ---------------------------------------------------------------------------
# Adaptive Geometric mean of arithmetic and harmonic means (learnable t)
# ---------------------------------------------------------------------------
# the adaptive GAH geodesic is the affine-invariant geodesic, whose manual
# backward also gives the gradient with respect to t
adaptive_geometric_arithmetic_harmonic_geodesic = _deprecated(
    "adaptive_geometric_arithmetic_harmonic_geodesic", affine_invariant_geodesic
)
AdaptiveGeometricArithmeticHarmonicGeodesic = _deprecated(
    "AdaptiveGeometricArithmeticHarmonicGeodesic", AffineInvariantGeodesic
)


def adaptive_geometric_arithmetic_harmonic_mean(
    data: torch.Tensor, t: float | torch.Tensor
) -> torch.Tensor:
    r"""
    Adaptive GAH mean, with a learnable position t on the geodesic.

    Point at :math:`t` on the affine-invariant geodesic from the harmonic to the
    arithmetic mean of a batch of SPD matrices.

    .. math::

        \bar{P}_{t} = \gamma_{AI}\big(\bar{P}_{harm}, \bar{P}_{arith}, t\big)

    where :math:`\gamma_{AI}` is the affine-invariant geodesic
    (:func:`~yetanotherspdnet.functions.spd_geometries.affine_invariant.affine_invariant_geodesic`).
    Unlike
    :func:`geometric_arithmetic_harmonic_mean` (fixed at :math:`t=0.5`),
    :math:`t` here can be learned, letting the model pick where between the
    harmonic and arithmetic means the effective "center" of BatchNorm sits.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices. The mean is computed along ... axes

    t : float | torch.Tensor
        parameter on the geodesic between harmonic (t=0) and arithmetic (t=1) means.
        t=0.5 gives the standard geometric mean of arithmetic and harmonic means.

    Returns
    -------
    mean : torch.Tensor of shape (n_features, n_features)
        Adaptive geometric mean of the arithmetic and harmonic means
    """
    if data.ndim == 2:
        return data
    mean_arithmetic = arithmetic_mean(data)
    mean_harmonic = harmonic_mean(data)
    return affine_invariant_geodesic(mean_harmonic, mean_arithmetic, t)


def AdaptiveGeometricArithmeticHarmonicMean(
    data: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    """
    Adaptive GAH mean, with a learnable position t (manual backward).

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices. The mean is computed along ... axes

    t : torch.Tensor of shape ()
        Learnable parameter on the geodesic between harmonic (t=0) and arithmetic (t=1) means.
        t=0.5 gives the standard geometric mean of arithmetic and harmonic means.

    Returns
    -------
    mean : torch.Tensor of shape (n_features, n_features)
        Adaptive geometric mean of the arithmetic and harmonic means
    """
    if data.ndim == 2:
        return data
    mean_arithmetic = ArithmeticMean.apply(data)
    mean_harmonic = HarmonicMean.apply(data)
    return AffineInvariantGeodesic.apply(mean_harmonic, mean_arithmetic, t)


# ---------------------------------------------------------
# Jeffreys divergence and weighted arithmetic/harmonic means
# ---------------------------------------------------------
def jeffreys_divergence_pairwise(
    first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    r"""
    Pairwise Jeffreys (symmetrized Kullback-Leibler) divergences.

    .. math::

        J(A, B) = \tfrac12 \operatorname{tr}(A^{-1} B + B^{-1} A) - p

    between every matrix of ``first`` and every matrix of ``second``.
    :math:`J` is invariant under a common congruence and under inversion of both
    arguments, and :math:`J = d_{AI}^2 / 2` at second order. The table costs one
    inverse per matrix and Frobenius inner products, without a
    decomposition per pair.

    Parameters
    ----------
    first : torch.Tensor of shape (..., n_first, n_features, n_features)
        Batch of sequences of SPD matrices
    second : torch.Tensor of shape (..., n_second, n_features, n_features)
        Batch of sequences of SPD matrices

    Returns
    -------
    divergence : torch.Tensor of shape (..., n_first, n_second)
        Pairwise divergences
    """
    cross = torch.einsum("...sij,...tij->...st", inv_SPD(first), second)
    cross = cross + torch.einsum("...sij,...tij->...st", first, inv_SPD(second))
    return cross / 2 - first.shape[-1]


def arithmetic_weighted_mean(data: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    r"""
    Weighted arithmetic means of a batch of sequences of SPD matrices.

    .. math:: A_s = \sum_t w_{st} P_t

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_matrices, n_features, n_features)
        Batch of sequences of SPD matrices
    weights : torch.Tensor of shape (..., n_means, n_matrices)
        Non-negative weights, each row summing to 1 (e.g. attention weights)

    Returns
    -------
    mean : torch.Tensor of shape (..., n_means, n_features, n_features)
        Weighted arithmetic means
    """
    return torch.einsum("...st,...tij->...sij", weights, data)


def harmonic_weighted_mean(data: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    r"""
    Weighted harmonic means of a batch of sequences of SPD matrices.

    .. math:: H_s = \Big(\sum_t w_{st} P_t^{-1}\Big)^{-1}

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_matrices, n_features, n_features)
        Batch of sequences of SPD matrices
    weights : torch.Tensor of shape (..., n_means, n_matrices)
        Non-negative weights, each row summing to 1 (e.g. attention weights)

    Returns
    -------
    mean : torch.Tensor of shape (..., n_means, n_features, n_features)
        Weighted harmonic means
    """
    return inv_SPD(arithmetic_weighted_mean(inv_SPD(data), weights))


def geometric_arithmetic_harmonic_weighted_mean(
    data: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    r"""
    Weighted GAH means of a batch of sequences of SPD matrices.

    Affine-invariant midpoint :math:`A_s \#_{1/2} H_s` of the weighted arithmetic
    and harmonic means, the minimizer of :math:`\sum_t w_{st} J(M, P_t)`
    (:func:`jeffreys_divergence_pairwise`). Closed form, equivariant under
    congruence and inversion, differentiable with respect to data and weights.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_matrices, n_features, n_features)
        Batch of sequences of SPD matrices
    weights : torch.Tensor of shape (..., n_means, n_matrices)
        Non-negative weights, each row summing to 1 (e.g. attention weights)

    Returns
    -------
    mean : torch.Tensor of shape (..., n_means, n_features, n_features)
        Weighted GAH means
    """
    return AffineInvariantGeodesic.apply(
        harmonic_weighted_mean(data, weights),
        arithmetic_weighted_mean(data, weights),
        0.5,
    )


# --------------------------------------------------------------
# Parametric symmetrized Kullback-Leibler divergence and its means
# --------------------------------------------------------------
def _logdet_SPD(data: torch.Tensor) -> torch.Tensor:
    """Log-determinant of SPD matrices, from their Cholesky factors."""
    cholesky = torch.linalg.cholesky(data)
    return 2 * torch.log(cholesky.diagonal(dim1=-2, dim2=-1)).sum(-1)


def parametric_kl_pairwise(
    first: torch.Tensor, second: torch.Tensor, t: float | torch.Tensor
) -> torch.Tensor:
    r"""
    Pairwise parametric symmetrized Kullback-Leibler divergences.

    .. math::

        D_t(X, \Phi) = t\, D_{KL}(X, \Phi) + (1 - t)\, D_{KL}(\Phi, X), \qquad
        D_{KL}(A, B) = \tfrac12\big(\operatorname{tr}(B^{-1} A) - p
            - \log\det(B^{-1} A)\big),

    with :math:`\Phi` the matrices of ``first`` and :math:`X` those of
    ``second``, i.e.

    .. math::

        2 D_t = t \operatorname{tr}(\Phi^{-1} X) + (1 - t) \operatorname{tr}(X^{-1} \Phi)
            - p + (1 - 2t)(\log\det X - \log\det \Phi).

    At :math:`t = 1/2` it is half the Jeffreys divergence
    (:func:`jeffreys_divergence_pairwise`), and :math:`4 D_t = d_{AI}^2` at
    second order for every :math:`t`. It is invariant under a common congruence,
    and inversion of both arguments maps :math:`t` to :math:`1 - t`.

    Parameters
    ----------
    first : torch.Tensor of shape (..., n_first, n_features, n_features)
        Batch of sequences of SPD matrices :math:`\Phi`
    second : torch.Tensor of shape (..., n_second, n_features, n_features)
        Batch of sequences of SPD matrices :math:`X`
    t : float | torch.Tensor
        Scalar in [0, 1]

    Returns
    -------
    divergence : torch.Tensor of shape (..., n_first, n_second)
        Pairwise divergences
    """
    cross = t * torch.einsum("...sij,...tij->...st", inv_SPD(first), second)
    cross = cross + (1 - t) * torch.einsum(
        "...sij,...tij->...st", first, inv_SPD(second)
    )
    shift = (1 - 2 * t) * (
        _logdet_SPD(second)[..., None, :] - _logdet_SPD(first)[..., :, None]
    )
    return (cross - first.shape[-1] + shift) / 2


def armagnac_weighted_mean(
    data: torch.Tensor, weights: torch.Tensor, t: float | torch.Tensor
) -> torch.Tensor:
    r"""
    Weighted ARMAGNAC means of a batch of sequences of SPD matrices.

    Point :math:`H_s \#_t A_s` at :math:`t` on the affine-invariant geodesic from
    the weighted harmonic mean (:math:`t = 0`) to the weighted arithmetic mean
    (:math:`t = 1`); :math:`t = 1/2` gives
    :func:`geometric_arithmetic_harmonic_weighted_mean` (Gallet et al.,
    EUSIPCO 2026). Differentiable with respect to data, weights and :math:`t`.

    It minimizes :math:`\sum_t w_{st} D_t(P_t, M)` (:func:`parametric_kl_pairwise`)
    only at :math:`t \in \{0, 1/2, 1\}`; for other :math:`t` the minimizer is the
    Kubo-Ando mean of :class:`KuboAndoMean`, which is not on the geodesic.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_matrices, n_features, n_features)
        Batch of sequences of SPD matrices
    weights : torch.Tensor of shape (..., n_means, n_matrices)
        Non-negative weights, each row summing to 1 (e.g. attention weights)
    t : float | torch.Tensor
        Scalar position on the geodesic, in [0, 1]

    Returns
    -------
    mean : torch.Tensor of shape (..., n_means, n_features, n_features)
        Weighted ARMAGNAC means
    """
    t = torch.as_tensor(t, dtype=data.dtype, device=data.device)
    return AffineInvariantGeodesic.apply(
        harmonic_weighted_mean(data, weights),
        arithmetic_weighted_mean(data, weights),
        t,
    )


def _kubo_ando_function(
    eigvals: torch.Tensor, t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    Evaluate the representing function of the Kubo-Ando mean minimizing :math:`D_t`.

    :math:`f_t(b)` is the positive root of :math:`(1-t) y^2 + (2t-1) y - t b = 0`.
    With :math:`c = 2t - 1` and :math:`s = \sqrt{c^2 + 4 t (1-t) b}`,
    :math:`f_t = (s - c) / (2 (1-t))` for :math:`t < 1/2` and the rationalized
    :math:`2 t b / (c + s)` for :math:`t \geq 1/2` (each form is 0/0 at one end).
    Implicit differentiation of the quadratic gives :math:`f_t' = t / s` and
    :math:`\partial_t f_t = (f_t^2 - 2 f_t + b) / s`.

    Parameters
    ----------
    eigvals : torch.Tensor of shape (..., n_features)
        Positive eigenvalues :math:`b`
    t : torch.Tensor of shape ()
        Scalar in [0, 1]

    Returns
    -------
    f : torch.Tensor of shape (..., n_features)
        :math:`f_t(b)`
    f_deriv : torch.Tensor of shape (..., n_features)
        :math:`f_t'(b)`
    f_t_deriv : torch.Tensor of shape (..., n_features)
        :math:`\partial_t f_t(b)`
    """
    c = 2 * t - 1
    s = torch.sqrt(c * c + 4 * t * (1 - t) * eigvals)
    f = (s - c) / (2 * (1 - t)) if float(t) < 0.5 else 2 * t * eigvals / (c + s)
    return f, t / s, (f * f - 2 * f + eigvals) / s


class KuboAndoMean(Function):
    r"""
    Minimizer of the parametric divergence :math:`D_t` (manual backward).

    The minimizer over :math:`\Phi` of the average of
    :math:`D_t(X, \Phi) = t\, D_{KL}(X, \Phi) + (1-t)\, D_{KL}(\Phi, X)`
    (:func:`parametric_kl_pairwise`) over a batch with arithmetic mean :math:`A`
    and harmonic mean :math:`H` solves the Riccati equation
    :math:`(1-t)\Phi H^{-1}\Phi + (2t-1)\Phi = tA`, whose solution is the
    Kubo-Ando mean

    .. math:: \Phi_t = H^{1/2} f_t(H^{-1/2} A H^{-1/2}) H^{1/2}

    with :math:`f_t` the positive root of :math:`(1-t) y^2 + (2t-1) y - t b`:
    :math:`H` at :math:`t = 0`, the geometric mean :math:`H \# A` at
    :math:`t = 1/2`, :math:`A` at :math:`t = 1`. The geodesic point
    :math:`H \#_t A` (:class:`AffineInvariantGeodesic`) is this minimizer only
    for :math:`t \in \{0, 1/2, 1\}`.

    The gradients with respect to :math:`A` and :math:`t` follow from the
    Daleckii-Krein formula on :math:`f_t`; the gradient with respect to
    :math:`H` from the same formula on the transpose function
    :math:`f_t^\circ(x) = x f_t(1/x)`, since
    :math:`H \sigma_{f} A = A \sigma_{f^\circ} H`.
    """

    @staticmethod
    def forward(
        ctx, harmonic: torch.Tensor, arithmetic: torch.Tensor, t: float | torch.Tensor
    ) -> torch.Tensor:
        r"""
        Forward pass of the Kubo-Ando mean.

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to save tensors for the backward pass
        harmonic : torch.Tensor of shape (..., n_features, n_features)
            SPD matrices :math:`H` (harmonic means)
        arithmetic : torch.Tensor of shape (..., n_features, n_features)
            SPD matrices :math:`A` (arithmetic means)
        t : float | torch.Tensor
            Scalar in [0, 1]

        Returns
        -------
        mean : torch.Tensor of shape (..., n_features, n_features)
            Kubo-Ando means :math:`\Phi_t`
        """
        t = torch.as_tensor(t, dtype=harmonic.dtype, device=harmonic.device)
        eigvals_h, eigvecs_h = symmetric_eigh(harmonic)
        h_sqrt = eigh_operation(eigvals_h, eigvecs_h, torch.sqrt)
        h_inv_sqrt = eigh_operation(eigvals_h, eigvecs_h, inv_sqrt)
        eigvals_b, eigvecs_b = symmetric_eigh(h_inv_sqrt @ arithmetic @ h_inv_sqrt)
        f, _, _ = _kubo_ando_function(eigvals_b, t)
        middle = eigh_operation(eigvals_b, eigvecs_b, lambda _: f)
        ctx.save_for_backward(
            h_sqrt, h_inv_sqrt, eigvals_b, eigvecs_b, harmonic, arithmetic, t
        )
        return h_sqrt @ middle @ h_sqrt

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """
        Backward pass of the Kubo-Ando mean.

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass
        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the means

        Returns
        -------
        grad_harmonic : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to harmonic
        grad_arithmetic : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to arithmetic
        grad_t : torch.Tensor of shape ()
            Gradient of the loss with respect to t
        """
        h_sqrt, h_inv_sqrt, eigvals_b, eigvecs_b, harmonic, arithmetic, t = (
            ctx.saved_tensors
        )
        grad_harmonic = grad_arithmetic = grad_t = None
        if ctx.needs_input_grad[1]:
            grad_arithmetic = (
                h_inv_sqrt
                @ eigh_operation_grad(
                    h_sqrt @ grad_output @ h_sqrt,
                    eigvals_b,
                    eigvecs_b,
                    lambda x: _kubo_ando_function(x, t)[0],
                    lambda x: _kubo_ando_function(x, t)[1],
                )
                @ h_inv_sqrt
            )
        if ctx.needs_input_grad[0]:
            eigvals_a, eigvecs_a = symmetric_eigh(arithmetic)
            a_sqrt = eigh_operation(eigvals_a, eigvecs_a, torch.sqrt)
            a_inv_sqrt = eigh_operation(eigvals_a, eigvecs_a, inv_sqrt)
            eigvals_c, eigvecs_c = symmetric_eigh(a_inv_sqrt @ harmonic @ a_inv_sqrt)

            def transpose(x: torch.Tensor) -> torch.Tensor:
                # f^o(x) = x f(1/x)
                return x * _kubo_ando_function(1 / x, t)[0]

            def transpose_deriv(x: torch.Tensor) -> torch.Tensor:
                # (f^o)'(x) = f(1/x) - f'(1/x) / x
                f, f_deriv, _ = _kubo_ando_function(1 / x, t)
                return f - f_deriv / x

            grad_harmonic = (
                a_inv_sqrt
                @ eigh_operation_grad(
                    a_sqrt @ grad_output @ a_sqrt,
                    eigvals_c,
                    eigvecs_c,
                    transpose,
                    transpose_deriv,
                )
                @ a_inv_sqrt
            )
        if ctx.needs_input_grad[2]:
            _, _, f_t_deriv = _kubo_ando_function(eigvals_b, t)
            derivative = (
                h_sqrt
                @ eigh_operation(eigvals_b, eigvecs_b, lambda _: f_t_deriv)
                @ h_sqrt
            )
            grad_t = torch.sum(grad_output * derivative)
        return grad_harmonic, grad_arithmetic, grad_t


def KuboAndoGeometricArithmeticHarmonicMean(
    data: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    r"""
    Minimizer of the parametric divergence :math:`D_t` over a batch (manual backward).

    :class:`KuboAndoMean` of the harmonic and arithmetic means of the batch.
    Unlike :func:`AdaptiveGeometricArithmeticHarmonicMean` (the geodesic point
    :math:`H \#_t A`), it is the exact Fréchet mean of :math:`D_t`
    (:func:`parametric_kl_pairwise`) for every :math:`t`; both coincide at
    :math:`t \in \{0, 1/2, 1\}`.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices. The mean is computed along ... axes
    t : torch.Tensor of shape ()
        Learnable parameter in [0, 1] (0: harmonic mean, 1: arithmetic mean)

    Returns
    -------
    mean : torch.Tensor of shape (n_features, n_features)
        Kubo-Ando mean of the arithmetic and harmonic means
    """
    if data.ndim == 2:
        return data
    return KuboAndoMean.apply(HarmonicMean.apply(data), ArithmeticMean.apply(data), t)
