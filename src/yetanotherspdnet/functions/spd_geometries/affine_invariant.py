"""Affine-invariant geometry: geodesic, exp / log maps, distance, means, std, transport."""

import math

import torch
from torch.autograd import Function

from yetanotherspdnet._deprecation import _deprecated
from yetanotherspdnet.functions._constants import (
    KARCHER_STEP_DECAY,
    SPD_EIGVAL_CEILING,
    SPD_EIGVAL_FLOOR,
)
from yetanotherspdnet.functions.scalar_functions import (
    inv,
    inv_sqrt,
    pow_divided_difference,
    pow_exponent_derivative,
    sqrt_derivative,
    std_from_variance,
    zero_where_zero_std,
)

from ..spd_linalg import (
    CongruenceRectangular,
    ExpmSymmetric,
    InvSqrtmSPD,
    LogmSPD,
    SqrtmAndInvSqrtmSPD,
    SqrtmSPD,
    congruence_rectangular,
    congruence_SPD,
    eigh_clamp,
    eigh_operation,
    eigh_operation_grad,
    eigh_precision,
    expm_symmetric,
    get_eigh_dtype,
    inv_sqrtm_SPD,
    logm_SPD,
    solve_sylvester_SPD,
    sqrtm_and_inv_sqrtm_SPD,
    sym_coordinates_to_matrix,
    sym_matrix_to_coordinates,
    symmetric_eigh,
    symmetric_eigvalsh,
    symmetrize,
)
from .euclidean import arithmetic_mean
from .log_euclidean import log_euclidean_weighted_mean


# --------------------------
# Affine-invariant geodesics
# --------------------------
def affine_invariant_geodesic(
    point1: torch.Tensor, point2: torch.Tensor, t: float | torch.Tensor
) -> torch.Tensor:
    r"""
    Affine-invariant geodesic between two SPD matrices.

    .. math::

        \gamma(t) = P_1^{1/2}
            \big(P_1^{-1/2} P_2 P_1^{-1/2}\big)^{t}
            P_1^{1/2}

    with :math:`t \in [0, 1]` (:math:`\gamma(0) = P_1`,
    :math:`\gamma(1) = P_2`). This is the geodesic for the affine-invariant
    Riemannian metric on the SPD manifold, invariant under congruence
    transformations :math:`P \mapsto A P A^\top` for any invertible
    :math:`A`.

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
    return _affine_invariant_geodesic(point1, point2, t)[0]


def _affine_invariant_geodesic(
    point1: torch.Tensor, point2: torch.Tensor, t: float | torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """
    Affine-invariant geodesic and the intermediate results its backward uses.

    Returns
    -------
    point : torch.Tensor of shape (..., n_features, n_features)
        Point at t on the geodesic
    point1_sqrtm, point1_inv_sqrtm : torch.Tensor of shape (..., n_features, n_features)
        Square root and inverse square root of point1
    eigvals_middle, eigvecs_middle : torch.Tensor
        Eigendecomposition of point1^{-1/2} point2 point1^{-1/2}
    """
    point1_sqrtm, point1_inv_sqrtm, _, _ = sqrtm_and_inv_sqrtm_SPD(point1)
    eigvals_middle, eigvecs_middle = symmetric_eigh(
        point1_inv_sqrtm @ point2 @ point1_inv_sqrtm
    )
    pow_t = lambda x: torch.pow(x, t)
    middle_term = eigh_operation(eigvals_middle, eigvecs_middle, pow_t)
    return (
        point1_sqrtm @ middle_term @ point1_sqrtm,
        point1_sqrtm,
        point1_inv_sqrtm,
        eigvals_middle,
        eigvecs_middle,
    )


class AffineInvariantGeodesic(Function):
    """
    Affine-invariant geodesic between two batches of SPD matrices.

    Computes: point1^{1/2} (point1^{-1/2} point2 point1^{-1/2})^t point1^{1/2}

    Supports gradients with respect to point1, point2, and optionally t
    (when t is a tensor with requires_grad=True).
    """

    @staticmethod
    def forward(
        ctx, point1: torch.Tensor, point2: torch.Tensor, t: float | torch.Tensor
    ):
        """
        Forward pass of the affine-invariant geodesic.

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        point1 : torch.Tensor of shape (..., nfeatures, nfeatures)
            SPD matrices

        point2 : torch.Tensor of shape (..., nfeatures, nfeatures)
            SPD matrices

        t : float | torch.Tensor
            Parameter on the geodesic path, should be in [0, 1]

        Returns
        -------
        point : torch.Tensor of shape (..., n_features, n_features)
            SPD matrices
        """
        point, point1_sqrtm, point1_inv_sqrtm, eigvals_middle, eigvecs_middle = (
            _affine_invariant_geodesic(point1, point2, t)
        )
        saved = (
            point1_sqrtm,
            point1_inv_sqrtm,
            eigvals_middle,
            eigvecs_middle,
            point1,
            point2,
        )
        # the backward recomputes decompositions: same precision as the forward
        ctx.eigh_dtype = get_eigh_dtype()
        # save_for_backward only accepts tensors: a python t is stored on ctx
        ctx.t_is_tensor = isinstance(t, torch.Tensor)
        if ctx.t_is_tensor:
            ctx.save_for_backward(*saved, t)
        else:
            ctx.save_for_backward(*saved)
            ctx.t = t
        return point

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """
        Backward pass of the affine-invariant geodesic.

        Computes gradients with respect to point1, point2, and optionally t.

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., nfeatures, nfeatures)
            Gradient of the loss with respect to the output

        Returns
        -------
        grad_input1 : torch.Tensor of shape (..., nfeatures, nfeatures) or None
            Gradient of the loss with respect to point1

        grad_input2 : torch.Tensor of shape (..., nfeatures, nfeatures) or None
            Gradient of the loss with respect to point2

        grad_t : torch.Tensor of shape () or None
            Gradient of the loss with respect to t (only when t requires grad)
        """
        (
            point1_sqrtm,
            point1_inv_sqrtm,
            eigvals_middle_term1,
            eigvecs_middle_term1,
            point1,
            point2,
            *t_saved,
        ) = ctx.saved_tensors
        t = t_saved[0] if ctx.t_is_tensor else ctx.t

        grad_input1 = None
        grad_input2 = None
        grad_t = None

        if ctx.needs_input_grad[1]:
            # Gradient with respect to point2
            pow_t = lambda x: torch.pow(x, t)
            pow_t_deriv = lambda x: t * torch.pow(x, t - 1)
            grad_input2 = (
                point1_inv_sqrtm
                @ eigh_operation_grad(
                    point1_sqrtm @ grad_output @ point1_sqrtm,
                    eigvals_middle_term1,
                    eigvecs_middle_term1,
                    pow_t,
                    pow_t_deriv,
                    lambda a, b: pow_divided_difference(a, b, t),
                )
                @ point1_inv_sqrtm
            )

        if ctx.needs_input_grad[0]:
            # Gradient with respect to point1
            with eigh_precision(ctx.eigh_dtype):
                point2_sqrtm, point2_inv_sqrtm, _, _ = sqrtm_and_inv_sqrtm_SPD(point2)
                eigvals_middle_term2, eigvecs_middle_term2 = symmetric_eigh(
                    point2_inv_sqrtm @ point1 @ point2_inv_sqrtm
                )
            pow_1_t = lambda x: torch.pow(x, 1 - t)
            pow_1_t_deriv = lambda x: (1 - t) * torch.pow(x, -t)
            grad_input1 = (
                point2_inv_sqrtm
                @ eigh_operation_grad(
                    point2_sqrtm @ grad_output @ point2_sqrtm,
                    eigvals_middle_term2,
                    eigvecs_middle_term2,
                    pow_1_t,
                    pow_1_t_deriv,
                    lambda a, b: pow_divided_difference(a, b, 1 - t),
                )
                @ point2_inv_sqrtm
            )

        if ctx.needs_input_grad[2]:
            # Gradient with respect to t
            # d/dt [V D^t V^T] = V diag(D^t * log(D)) V^T
            middle_term_deriv = eigh_operation(
                eigvals_middle_term1,
                eigvecs_middle_term1,
                lambda x: pow_exponent_derivative(x, t),
            )
            deriv_output_t = point1_sqrtm @ middle_term_deriv @ point1_sqrtm
            grad_t = torch.sum(grad_output * deriv_output_t)

        return grad_input1, grad_input2, grad_t


# -----------------------------------
# Affine-invariant mean of two points
# -----------------------------------
# the geometric mean of two points is the midpoint of the geodesic
affine_invariant_mean_2points = _deprecated(
    "affine_invariant_mean_2points",
    affine_invariant_geodesic,
    call=lambda point1, point2: affine_invariant_geodesic(point1, point2, 0.5),
    replacement="affine_invariant_geodesic(point1, point2, 0.5)",
)
AffineInvariantMean2Points = _deprecated(
    "AffineInvariantMean2Points",
    AffineInvariantGeodesic,
    call=lambda point1, point2: AffineInvariantGeodesic.apply(point1, point2, 0.5),
    replacement="AffineInvariantGeodesic.apply(point1, point2, 0.5)",
)


# ---------------------
# Affine-invariant mean
# ---------------------
def affine_invariant_mean(data: torch.Tensor, n_iterations: int = 5) -> torch.Tensor:
    r"""
    Affine-invariant (Fréchet) mean, by a fixed-point (Karcher flow) algorithm.

    Starting from :math:`M_0 = I`, each iteration :math:`k` moves along the
    average tangent direction at :math:`M_k` and retracts back onto the
    manifold with the affine-invariant exponential map
    (:func:`affine_invariant_exp`):

    .. math::

        M_{k+1} = M_k^{1/2} \exp\!\left(\eta_k \cdot
            \frac{1}{N}\sum_{i=1}^{N} \log\big(M_k^{-1/2} P_i M_k^{-1/2}\big)
            \right) M_k^{1/2}

    with step size :math:`\eta_k = 0.95^k`. This converges to the unique
    minimizer of :math:`\sum_i d_{AI}(M, P_i)^2` for the affine-invariant
    distance :math:`d_{AI}`.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices. The mean is computed along ... axes

    n_iterations : int
        Number of iterations to perform to estimate the geometric mean, by default 5

    Returns
    -------
    mean : torch.Tensor of shape (n_features, n_features)
        SPD matrix
    """
    if data.ndim == 2:
        return data
    n_features = data.shape[-1]
    mean = torch.eye(
        n_features, dtype=data.dtype, device=data.device
    )  # initialize with identity to ensure correct manual backpropagation
    for it in range(n_iterations):
        mean_sqrtm, mean_inv_sqrtm, _, _ = sqrtm_and_inv_sqrtm_SPD(mean)
        # transform data
        transformed_data = mean_inv_sqrtm @ data @ mean_inv_sqrtm
        # compute descent direction
        logm_transformed_data = logm_SPD(transformed_data)[0]
        logm_mean = arithmetic_mean(logm_transformed_data)
        # step-size to stabilize algorithm
        stepsize = KARCHER_STEP_DECAY**it
        # compute new iterate
        expm_logm_mean = expm_symmetric(stepsize * logm_mean)[0]
        mean = mean_sqrtm @ expm_logm_mean @ mean_sqrtm
    return mean


class AffineInvariantMeanIteration(Function):
    """One iteration of the fixed-point algorithm of the affine-invariant mean."""

    @staticmethod
    def forward(
        ctx, mean_iterate: torch.Tensor, data: torch.Tensor, stepsize: float
    ) -> torch.Tensor:
        """
        Forward pass of one iteration of the affine-invariant mean algorithm.

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        mean_iterate : torch.Tensor of shape (n_features, n_features)
            Current iterate of the affine-invariant mean

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices. The mean is computed along ... axes

        stepsize : float
            step-size to stabilize the fixed-point algorithm

        Returns
        -------
        mean_iterate_new : torch.Tensor of shape (n_features, n_features)
            New iterate of the affine-invariant mean
        """
        (
            mean_iterate_sqrtm,
            mean_iterate_inv_sqrtm,
            eigvals_mean_iterate,
            eigvecs_mean_iterate,
        ) = sqrtm_and_inv_sqrtm_SPD(mean_iterate)
        transformed_data = mean_iterate_inv_sqrtm @ data @ mean_iterate_inv_sqrtm
        eigvals_transformed_data, eigvecs_transformed_data = symmetric_eigh(
            transformed_data
        )
        log_transformed_data = eigh_operation(
            eigvals_transformed_data, eigvecs_transformed_data, torch.log
        )
        log_mean = stepsize * arithmetic_mean(log_transformed_data)
        eigvals_log_mean, eigvecs_log_mean = symmetric_eigh(log_mean)
        exp_log_mean = eigh_operation(eigvals_log_mean, eigvecs_log_mean, torch.exp)
        ctx.shape = data.shape
        ctx.stepsize = stepsize
        ctx.save_for_backward(
            eigvals_mean_iterate,
            eigvecs_mean_iterate,
            data,
            mean_iterate_sqrtm,
            mean_iterate_inv_sqrtm,
            eigvals_transformed_data,
            eigvecs_transformed_data,
            eigvals_log_mean,
            eigvecs_log_mean,
            exp_log_mean,
        )
        return mean_iterate_sqrtm @ exp_log_mean @ mean_iterate_sqrtm

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """
        Backward pass of one iteration of the affine-invariant mean algorithm.

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (nfeatures, nfeatures)
            Gradient of the loss with respect to the new iterate of the affine-invariant mean

        Returns
        -------
        grad_input_mean : torch.Tensor of shape (nfeatures, nfeatures)
            Gradient of the loss with respect to the current iterate of the affine-invariant mean

        grad_input_data : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the data at the current iterate
        """
        shape = ctx.shape
        stepsize = ctx.stepsize
        n_matrices = math.prod(shape[:-2])
        (
            eigvals_mean_iterate,
            eigvecs_mean_iterate,
            data,
            mean_iterate_sqrtm,
            mean_iterate_inv_sqrtm,
            eigvals_transformed_data,
            eigvecs_transformed_data,
            eigvals_log_mean,
            eigvecs_log_mean,
            exp_log_mean,
        ) = ctx.saved_tensors

        diff_exp = eigh_operation_grad(
            mean_iterate_sqrtm @ grad_output @ mean_iterate_sqrtm,
            eigvals_log_mean,
            eigvecs_log_mean,
            torch.exp,
            torch.exp,
        )
        diff_log_data = eigh_operation_grad(
            diff_exp.expand(shape),
            eigvals_transformed_data,
            eigvecs_transformed_data,
            torch.log,
            inv,
        )

        syl2_right = stepsize * data @ mean_iterate_inv_sqrtm @ diff_log_data
        syl2_right = arithmetic_mean(syl2_right + syl2_right.transpose(-1, -2))
        syl2_sol = solve_sylvester_SPD(
            1 / torch.sqrt(eigvals_mean_iterate), eigvecs_mean_iterate, syl2_right
        )

        syl1_right = exp_log_mean @ mean_iterate_sqrtm @ grad_output
        syl1_right = syl1_right + syl1_right.transpose(-1, -2)
        syl1_sol = solve_sylvester_SPD(
            torch.sqrt(eigvals_mean_iterate), eigvecs_mean_iterate, syl1_right
        )

        mean_iterate_inv = eigh_operation(
            eigvals_mean_iterate, eigvecs_mean_iterate, inv
        )

        return (
            syl1_sol - mean_iterate_inv @ syl2_sol @ mean_iterate_inv,
            mean_iterate_inv_sqrtm
            @ (stepsize * diff_log_data)
            @ mean_iterate_inv_sqrtm
            / n_matrices,
            None,
        )


def AffineInvariantMean(data: torch.Tensor, n_iterations: int = 5) -> torch.Tensor:
    """
    Affine-invariant (geometric) mean computed with fixed-point algorithm.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices. The mean is computed along ... axes

    n_iterations : int
        Number of iterations to perform to estimate the geometric mean.
        Default is 5

    Returns
    -------
    mean : torch.Tensor of shape (n_features, n_features)
        SPD matrix
    """
    if data.ndim == 2:
        return data
    n_features = data.shape[-1]
    mean = torch.eye(n_features, dtype=data.dtype, device=data.device)
    for it in range(n_iterations):
        stepsize = KARCHER_STEP_DECAY**it
        mean = AffineInvariantMeanIteration.apply(mean, data, stepsize)
    return mean


# ---------------
# Scalar variance
# ---------------
def affine_invariant_std_scalar(
    data: torch.Tensor, reference_point: torch.Tensor
) -> torch.Tensor:
    r"""
    Scalar standard deviation with respect to the affine-invariant distance.

    .. math::

        \sigma = \sqrt{\frac{1}{N}\sum_{i=1}^{N}
            \big\lVert \log\big(G^{-1/2} P_i G^{-1/2}\big) \big\rVert_F^2}

    where :math:`G` is the reference point (typically the affine-invariant
    mean) — equivalently, the norm of :math:`\mathrm{Log}_G(P_i)` under the
    affine-invariant metric (:func:`affine_invariant_log`).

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
    n_matrices = math.prod(data.shape[:-2])
    G_inv_sqrtm = inv_sqrtm_SPD(reference_point)[0]
    transformed_data = G_inv_sqrtm @ data @ G_inv_sqrtm
    eigvals = symmetric_eigvalsh(transformed_data)
    variance = torch.sum(torch.log(eigvals) ** 2) / n_matrices
    return std_from_variance(variance)


class AffineInvariantStdScalar(Function):
    """Scalar standard deviation with respect to the affine-invariant distance."""

    @staticmethod
    def forward(ctx, data: torch.Tensor, reference_point: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the affine-invariant scalar standard deviation.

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
        n_matrices = math.prod(data.shape[:-2])
        G_inv_sqrtm = inv_sqrtm_SPD(reference_point)[0]
        transformed_data = G_inv_sqrtm @ data @ G_inv_sqrtm
        eigvals_transdat, eigvecs_transdat = symmetric_eigh(transformed_data)
        variance = torch.sum(torch.log(eigvals_transdat) ** 2) / n_matrices
        scalar_std = std_from_variance(variance)
        ctx.n_matrices = n_matrices
        ctx.save_for_backward(
            G_inv_sqrtm,
            eigvals_transdat,
            eigvecs_transdat,
            scalar_std,
        )
        return scalar_std

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Backward pass of the log-Euclidean scalar standard deviation.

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
        (
            G_inv_sqrtm,
            eigvals_transdat,
            eigvecs_transdat,
            scalar_std,
        ) = ctx.saved_tensors

        # with C_i = G^{-1/2} X_i G^{-1/2}:
        # d sigma / dX_i = G^{-1/2} C_i^{-1} log(C_i) G^{-1/2} / (N sigma)
        # d sigma / dG = -G^{-1/2} mean_i(log C_i) G^{-1/2} / sigma
        # (the second from d^2(G, X) = ||log(X^{-1/2} G X^{-1/2})||^2 and the
        # similarity X^{-1/2} f(X^{-1/2} G X^{-1/2}) X^{1/2} = f(X^{-1} G)), so
        # both reuse the decomposition of the forward
        log_inv = lambda x: torch.log(x) / x
        middle_term_data = eigh_operation(eigvals_transdat, eigvecs_transdat, log_inv)
        log_transdat = eigh_operation(eigvals_transdat, eigvecs_transdat, torch.log)

        grad_input_data = (
            grad_output
            * G_inv_sqrtm
            @ middle_term_data
            @ G_inv_sqrtm
            / n_matrices
            / scalar_std
        )
        grad_input_G = (
            -grad_output
            * G_inv_sqrtm
            @ arithmetic_mean(log_transdat)
            @ G_inv_sqrtm
            / scalar_std
        )
        # std = 0: zero subgradient instead of 0/0
        return (
            zero_where_zero_std(grad_input_data, scalar_std),
            zero_where_zero_std(grad_input_G, scalar_std),
        )


# -----------------------------------
# Affine-invariant parallel transport
# -----------------------------------
def affine_invariant_parallel_transport_transformation(
    current_reference: torch.Tensor, new_reference: torch.Tensor
) -> torch.Tensor:
    r"""
    Affine-invariant transformation matrix for parallel transport.

    Parameters
    ----------
    current_reference : torch.Tensor of shape (n_features, n_features) or (..., n_features, n_features)
        SPD matrix

    new_reference : torch.Tensor of shape (n_features, n_features) or (..., n_features, n_features)
        SPD matrix

    Returns
    -------
    transformation_matrix : torch.Tensor of shape (..., n_features, n_features)
        Non-singular matrices :math:`E^\top`, :math:`E = (Y X^{-1})^{1/2}` for
        the transport from :math:`X` (current) to :math:`Y` (new)
    """
    Y_sqrtm, Y_inv_sqrtm, _, _ = sqrtm_and_inv_sqrtm_SPD(new_reference)
    M_inv_sqrtm = inv_sqrtm_SPD(Y_inv_sqrtm @ current_reference @ Y_inv_sqrtm)[0]
    return Y_inv_sqrtm @ M_inv_sqrtm @ Y_sqrtm


def AffineInvariantParallelTransportTransformation(
    current_reference: torch.Tensor, new_reference: torch.Tensor
) -> torch.Tensor:
    r"""
    Affine-invariant transformation matrix for parallel transport.

    Parameters
    ----------
    current_reference : torch.Tensor of shape (n_features, n_features) or (..., n_features, n_features)
        SPD matrix

    new_reference : torch.Tensor of shape (n_features, n_features) or (..., n_features, n_features)
        SPD matrix

    Returns
    -------
    transformation_matrix : torch.Tensor of shape (..., n_features, n_features)
        Non-singular matrices :math:`E^\top`, :math:`E = (Y X^{-1})^{1/2}` for
        the transport from :math:`X` (current) to :math:`Y` (new)
    """
    Y_sqrtm, Y_inv_sqrtm = SqrtmAndInvSqrtmSPD.apply(new_reference)
    M_inv_sqrtm = InvSqrtmSPD.apply(Y_inv_sqrtm @ current_reference @ Y_inv_sqrtm)
    return Y_inv_sqrtm @ M_inv_sqrtm @ Y_sqrtm


def affine_invariant_parallel_transport(
    data: torch.Tensor, current_reference: torch.Tensor, new_reference: torch.Tensor
) -> torch.Tensor:
    r"""
    Affine-invariant parallel transport of some symmetric (or SPD) matrices data from current_reference to new_reference.

    .. math:: \Gamma_{X \to Y}(V) = E V E^\top, \qquad E = (Y X^{-1})^{1/2}
        = Y^{1/2} (Y^{1/2} X^{-1} Y^{1/2})^{1/2} Y^{-1/2}

    One reference pair for the batch, or one pair per matrix (batched
    references, e.g. a residual branch output and its input): the backward of
    :class:`~yetanotherspdnet.functions.spd_linalg.CongruenceRectangular` sums
    the gradient of the transformation over the batch dimensions it does not
    have.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of symmetric (or SPD) matrices

    current_reference : torch.Tensor of shape (n_features, n_features) or (..., n_features, n_features)
        SPD matrix

    new_reference : torch.Tensor of shape (n_features, n_features) or (..., n_features, n_features)
        SPD matrix

    Returns
    -------
    data_transp : torch.Tensor of shape (..., n_features, n_features)
        Batch of transported symmetric (or SPD) matrices
    """
    transformation_matrix = affine_invariant_parallel_transport_transformation(
        current_reference, new_reference
    )
    return congruence_rectangular(data, transformation_matrix)


def AffineInvariantParallelTransport(
    data: torch.Tensor, current_reference: torch.Tensor, new_reference: torch.Tensor
) -> torch.Tensor:
    r"""
    Affine-invariant parallel transport of some symmetric (or SPD) matrices data from current_reference to new_reference.

    .. math:: \Gamma_{X \to Y}(V) = E V E^\top, \qquad E = (Y X^{-1})^{1/2}
        = Y^{1/2} (Y^{1/2} X^{-1} Y^{1/2})^{1/2} Y^{-1/2}

    One reference pair for the batch, or one pair per matrix (batched
    references, e.g. a residual branch output and its input): the backward of
    :class:`~yetanotherspdnet.functions.spd_linalg.CongruenceRectangular` sums
    the gradient of the transformation over the batch dimensions it does not
    have.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of symmetric (or SPD) matrices

    current_reference : torch.Tensor of shape (n_features, n_features) or (..., n_features, n_features)
        SPD matrix

    new_reference : torch.Tensor of shape (n_features, n_features) or (..., n_features, n_features)
        SPD matrix

    Returns
    -------
    data_transp : torch.Tensor of shape (..., n_features, n_features)
        Batch of transported symmetric (or SPD) matrices
    """
    transformation_matrix = AffineInvariantParallelTransportTransformation(
        current_reference, new_reference
    )
    return CongruenceRectangular.apply(data, transformation_matrix)


# -----------------------------------
# Riemannian logarithm in coordinates
# -----------------------------------
def affine_invariant_log_coordinates(
    data: torch.Tensor, reference_point: torch.Tensor
) -> torch.Tensor:
    r"""
    Affine-invariant Riemannian logarithm in orthonormal coordinates.

    .. math::

        \varphi\big(\log(G^{-1/2} P G^{-1/2})\big)

    with :math:`\varphi` the orthonormal coordinates of symmetric matrices
    (:func:`sym_matrix_to_coordinates`). The Euclidean inner product of two
    coordinate vectors equals the affine-invariant inner product
    :math:`\operatorname{tr}(G^{-1} A G^{-1} B)` of the tangent vectors at :math:`G`.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    reference_point : torch.Tensor of shape (..., n_features, n_features)
        SPD matrix (or batch of SPD matrices, broadcast against data)

    Returns
    -------
    data_log_coordinates : torch.Tensor of shape (..., n_features*(n_features+1)//2)
        Batch of coordinates in the tangent space of reference_point
    """
    # stable spectral Functions: finite gradients for repeated eigenvalues (e.g. identity)
    whitened = congruence_SPD(data, InvSqrtmSPD.apply(reference_point))
    return sym_matrix_to_coordinates(LogmSPD.apply(whitened))


# ---------------------------------------
# Riemannian exponential from coordinates
# ---------------------------------------
def affine_invariant_exp_coordinates(
    data_coordinates: torch.Tensor, reference_point: torch.Tensor
) -> torch.Tensor:
    r"""
    Affine-invariant Riemannian exponential from orthonormal coordinates.

    Inverse of :func:`affine_invariant_log_coordinates`.

    .. math::

        G^{1/2} \exp\big(\varphi^{-1}(v)\big) G^{1/2}

    Parameters
    ----------
    data_coordinates : torch.Tensor of shape (..., n_features*(n_features+1)//2)
        Batch of coordinates in the tangent space of reference_point

    reference_point : torch.Tensor of shape (..., n_features, n_features)
        SPD matrix (or batch of SPD matrices, broadcast against data_coordinates)

    Returns
    -------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices
    """
    data = sym_coordinates_to_matrix(data_coordinates, reference_point.shape[-1])
    return congruence_SPD(ExpmSymmetric.apply(data), SqrtmSPD.apply(reference_point))


# --------------------------
# Affine-invariant distance
# --------------------------
def affine_invariant_distance_squared(
    point1: torch.Tensor, point2: torch.Tensor
) -> torch.Tensor:
    r"""
    Squared affine-invariant distance between SPD matrices.

    .. math::

        d_{AI}(P_1, P_2)^2 = \big\lVert \log(P_1^{-1/2} P_2 P_1^{-1/2}) \big\rVert_F^2
        = \sum_k \log^2 \lambda_k

    with :math:`\lambda_k` the eigenvalues of :math:`P_1^{-1/2} P_2 P_1^{-1/2}`.
    Leading dimensions are broadcast, so pairwise distances between two sequences
    are obtained with ``point1[..., :, None, :, :]`` and ``point2[..., None, :, :, :]``.

    Parameters
    ----------
    point1 : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices

    point2 : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices

    Returns
    -------
    distance_squared : torch.Tensor of shape (...)
        Squared distances
    """
    whitened = congruence_SPD(point2, InvSqrtmSPD.apply(point1))
    eigvals = symmetric_eigvalsh(symmetrize(whitened))
    return torch.sum(torch.log(eigvals) ** 2, dim=-1)


def affine_invariant_distance(
    point1: torch.Tensor, point2: torch.Tensor
) -> torch.Tensor:
    r"""
    Affine-invariant distance between SPD matrices.

    :math:`d_{AI}(P_1, P_2) = \lVert \log(P_1^{-1/2} P_2 P_1^{-1/2}) \rVert_F`.
    See :func:`affine_invariant_distance_squared` for broadcasting.
    Not differentiable where the two points coincide (as any norm at 0).

    Parameters
    ----------
    point1 : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices

    point2 : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices

    Returns
    -------
    distance : torch.Tensor of shape (...)
        Distances
    """
    return torch.sqrt(affine_invariant_distance_squared(point1, point2))


# ---------------------------------
# Affine-invariant weighted mean
# ---------------------------------
def affine_invariant_weighted_mean(
    data: torch.Tensor, weights: torch.Tensor, n_iterations: int = 5
) -> torch.Tensor:
    r"""
    Weighted affine-invariant (Karcher) means of sequences of SPD matrices.

    For each output index :math:`s`, minimizes
    :math:`\sum_t w_{st}\, d_{AI}(M_s, P_t)^2` with a Karcher flow started at the
    weighted log-Euclidean mean :math:`\exp(\sum_t w_{st} \log P_t)`:

    .. math::

        M_s \leftarrow M_s^{1/2} \exp\!\Big(\theta_s \sum_t w_{st}
            \log\big(M_s^{-1/2} P_t M_s^{-1/2}\big)\Big) M_s^{1/2}

    with the adaptive step of Bini & Iannazzo (2013),
    :math:`\theta_s = 2 / \sum_t w_{st} \frac{c_{st}+1}{c_{st}-1} \log c_{st}`,
    where :math:`c_{st}` is the condition number of :math:`M_s^{-1/2} P_t M_s^{-1/2}`.
    It tends to 1 (full step) for concentrated data and keeps the flow convergent
    for spread or ill-conditioned data, where a fixed step oscillates.

    Differentiable (autograd) with respect to both data and weights. Unlike
    :func:`affine_invariant_mean`, the mean is taken along the sequence axis only.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_matrices, n_features, n_features)
        Batch of sequences of SPD matrices

    weights : torch.Tensor of shape (..., n_means, n_matrices)
        Non-negative weights, each row summing to 1 (e.g. attention weights)

    n_iterations : int
        Number of Karcher-flow iterations after the log-Euclidean initialization,
        by default 5

    Returns
    -------
    mean : torch.Tensor of shape (..., n_means, n_features, n_features)
        Weighted affine-invariant means
    """
    mean = log_euclidean_weighted_mean(data, weights)
    data = data.unsqueeze(-4)  # (..., 1, n_matrices, n, n)
    for _ in range(n_iterations):
        mean_sqrtm, mean_inv_sqrtm = SqrtmAndInvSqrtmSPD.apply(mean)
        whitened = congruence_SPD(data, mean_inv_sqrtm.unsqueeze(-3))
        logm_whitened = LogmSPD.apply(whitened)
        # adaptive step; eigvalsh has a stable gradient (no eigenvalue gaps),
        # and x / tanh(x/2) -> 2 when the condition number -> 1
        eigvals_whitened = symmetric_eigvalsh(whitened)
        log_cond = torch.log(eigvals_whitened[..., -1] / eigvals_whitened[..., 0])
        log_cond = log_cond.clamp(min=1e-8)
        step = 2 / torch.sum(weights * log_cond / torch.tanh(log_cond / 2), dim=-1)
        tangent = torch.einsum("...st,...stij->...sij", weights, logm_whitened)
        mean = congruence_SPD(
            ExpmSymmetric.apply(step[..., None, None] * tangent), mean_sqrtm
        )
    return mean


# --------------------------------
# Affine-invariant exponential map
# --------------------------------
def affine_invariant_exp(base: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
    r"""
    Affine-invariant exponential map on the SPD manifold.

    .. math::

        \mathrm{Exp}_X(V) = X^{1/2} \exp\big(X^{-1/2} V X^{-1/2}\big) X^{1/2}

    Maps a tangent vector :math:`V` at base point :math:`X` (a symmetric
    matrix) to a point on the SPD manifold, by following the geodesic from
    :math:`X` in direction :math:`V` for unit time. Inverse of
    :func:`affine_invariant_log`.

    Parameters
    ----------
    base : torch.Tensor of shape (..., n, n)
        Base point(s) on the SPD manifold

    tangent : torch.Tensor of shape (..., n, n)
        Tangent vector(s) at base (symmetric matrices)

    Returns
    -------
    result : torch.Tensor of shape (..., n, n)
        Point(s) on the SPD manifold
    """
    return _affine_invariant_exp(base, tangent)[0]


def _affine_invariant_exp(
    base: torch.Tensor, tangent: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """
    Affine-invariant exponential map and the intermediate results its backward uses.

    Returns
    -------
    result : torch.Tensor of shape (..., n, n)
        Exp_base(tangent)
    base_sqrtm, base_inv_sqrtm : torch.Tensor of shape (..., n, n)
        Square root and inverse square root of base
    eigvals_base, eigvecs_base : torch.Tensor
        Eigendecomposition of base
    eigvals_trans, eigvecs_trans : torch.Tensor
        Eigendecomposition of base^{-1/2} tangent base^{-1/2}
    """
    base_sqrtm, base_inv_sqrtm, eigvals_base, eigvecs_base = sqrtm_and_inv_sqrtm_SPD(
        base
    )
    transformed = base_inv_sqrtm @ tangent @ base_inv_sqrtm
    exp_transformed, eigvals_trans, eigvecs_trans = expm_symmetric(transformed)
    return (
        base_sqrtm @ exp_transformed @ base_sqrtm,
        base_sqrtm,
        base_inv_sqrtm,
        eigvals_base,
        eigvecs_base,
        eigvals_trans,
        eigvecs_trans,
    )


class AffineInvariantExp(Function):
    """
    Affine-invariant exponential map with manual backward.

    Exp_X(V) = X^{1/2} expm(X^{-1/2} V X^{-1/2}) X^{1/2}
    """

    @staticmethod
    def forward(ctx, base: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the affine-invariant exponential map.

        Parameters
        ----------
        ctx : context
            Context for saving tensors for backward

        base : torch.Tensor of shape (..., n, n)
            Base point(s) on the SPD manifold

        tangent : torch.Tensor of shape (..., n, n)
            Tangent vector(s) at base (symmetric matrices)

        Returns
        -------
        result : torch.Tensor of shape (..., n, n)
            Point(s) on the SPD manifold
        """
        (
            result,
            base_sqrtm,
            base_inv_sqrtm,
            eigvals_base,
            eigvecs_base,
            eigvals_trans,
            eigvecs_trans,
        ) = _affine_invariant_exp(base, tangent)
        ctx.save_for_backward(
            base_sqrtm,
            base_inv_sqrtm,
            eigvals_base,
            eigvecs_base,
            eigvals_trans,
            eigvecs_trans,
            base,
            tangent,
        )
        return result

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        Backward pass of the affine-invariant exponential map.

        Parameters
        ----------
        ctx : context
            Context with saved tensors

        grad_output : torch.Tensor of shape (..., n, n)
            Gradient w.r.t. the output

        Returns
        -------
        grad_base : torch.Tensor of shape (..., n, n) or None
        grad_tangent : torch.Tensor of shape (..., n, n) or None
        """
        (
            base_sqrtm,
            base_inv_sqrtm,
            eigvals_base,
            eigvecs_base,
            eigvals_trans,
            eigvecs_trans,
            _base,
            tangent,
        ) = ctx.saved_tensors

        grad_tangent = None
        grad_base = None

        if ctx.needs_input_grad[1]:
            # d(result)/d(tangent):
            # result = S @ expm(S^{-1} V S^{-1}) @ S with S = base^{1/2}
            # grad_tangent = S^{-1} @ d_expm(S^T @ grad @ S) @ S^{-1}
            grad_tangent = (
                base_inv_sqrtm
                @ eigh_operation_grad(
                    base_sqrtm @ grad_output @ base_sqrtm,
                    eigvals_trans,
                    eigvecs_trans,
                    torch.exp,
                    torch.exp,
                )
                @ base_inv_sqrtm
            )

        if ctx.needs_input_grad[0]:
            # Product rule for result = S @ M @ S where
            # S = base^{1/2}, M = expm(S^{-1} V S^{-1})
            exp_trans = eigh_operation(eigvals_trans, eigvecs_trans, torch.exp)

            # d/dS [S M S] with M=expm(T), S=base^{1/2}, G=grad_output:
            # gradient = M @ S @ G + G @ S @ M
            grad_through_sandwich = (
                exp_trans @ base_sqrtm @ grad_output
                + grad_output @ base_sqrtm @ exp_trans
            )
            grad_through_sqrtm = eigh_operation_grad(
                grad_through_sandwich,
                eigvals_base,
                eigvecs_base,
                torch.sqrt,
                sqrt_derivative,
            )

            # d/dR through expm argument T = R V R, where R = base^{-1/2}:
            # G_T = Daleckii-Krein gradient of expm at T w.r.t. S @ G @ S
            # d/dR = V @ R @ G_T + G_T @ R @ V
            inner_grad = eigh_operation_grad(
                base_sqrtm @ grad_output @ base_sqrtm,
                eigvals_trans,
                eigvecs_trans,
                torch.exp,
                torch.exp,
            )
            grad_through_inv_sqrtm = (
                tangent @ base_inv_sqrtm @ inner_grad
                + inner_grad @ base_inv_sqrtm @ tangent
            )
            grad_through_inv_sqrtm = eigh_operation_grad(
                grad_through_inv_sqrtm,
                eigvals_base,
                eigvecs_base,
                inv_sqrt,
                lambda x: -0.5 * torch.pow(x, -1.5),
            )

            grad_base = grad_through_sqrtm + grad_through_inv_sqrtm

        return grad_base, grad_tangent


# ----------------------------------------
# Affine-invariant norm of tangent vectors
# ----------------------------------------
def affine_invariant_norm(base: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
    r"""
    Affine-invariant norm of tangent vectors.

    :math:`\lVert X^{-1/2} V X^{-1/2} \rVert_F = \lVert L^{-1} V L^{-\top} \rVert_F`
    with :math:`X = LL^\top`: Cholesky and triangular solves only, so the
    gradient does not go through an eigendecomposition.

    Parameters
    ----------
    base : torch.Tensor of shape (..., n, n)
        SPD base points

    tangent : torch.Tensor of shape (..., n, n)
        Symmetric tangent vectors at *base*

    Returns
    -------
    norm : torch.Tensor of shape (...)
        Affine-invariant norms
    """
    cholesky = torch.linalg.cholesky(base)
    return torch.linalg.matrix_norm(_whiten_cholesky(cholesky, tangent))


def _whiten_cholesky(cholesky: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    r""":math:`L^{-1} M L^{-\top}` for symmetric :math:`M` (triangular solves)."""
    half = torch.linalg.solve_triangular(cholesky, mat, upper=False)
    return torch.linalg.solve_triangular(cholesky, half.mT, upper=False)


def _unwhiten_cholesky(cholesky: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    r""":math:`L^{-\top} M L^{-1}` for symmetric :math:`M` (triangular solves)."""
    upper = cholesky.mT
    half = torch.linalg.solve_triangular(upper, mat, upper=True)
    return torch.linalg.solve_triangular(upper, half.mT, upper=True)


class AffineInvariantNorm(Function):
    r"""
    Affine-invariant norm of tangent vectors, with a hand-written backward.

    With :math:`W = L^{-1} V L^{-\top}` (:math:`X = LL^\top`) and
    :math:`\nu = \lVert W \rVert_F`:

    .. math::

        \bar V = \frac{\bar\nu}{\nu} X^{-1} V X^{-1}
            = \frac{\bar\nu}{\nu} L^{-\top} W L^{-1},
        \qquad
        \bar X = -\frac{\bar\nu}{\nu} X^{-1} V X^{-1} V X^{-1}
            = -\frac{\bar\nu}{\nu} L^{-\top} W^2 L^{-1}

    (zero subgradient at :math:`\nu = 0`). The Cholesky factor of the forward
    is reused: no decomposition is differentiated.
    """

    @staticmethod
    def forward(ctx, base: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
        r"""
        Affine-invariant norms :math:`\lVert X^{-1/2} V X^{-1/2} \rVert_F`.

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to save tensors for the backward pass

        base : torch.Tensor of shape (..., n, n)
            SPD base points

        tangent : torch.Tensor of shape (..., n, n)
            Symmetric tangent vectors at *base*

        Returns
        -------
        norm : torch.Tensor of shape (...)
            Affine-invariant norms
        """
        cholesky = torch.linalg.cholesky(base)
        whitened = _whiten_cholesky(cholesky, tangent)
        norm = torch.linalg.matrix_norm(whitened)
        ctx.save_for_backward(cholesky, whitened, norm)
        ctx.shapes = (base.shape, tangent.shape)
        return norm

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        Gradients with respect to the base points and the tangent vectors.

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to save tensors for the backward pass

        grad_output : torch.Tensor of shape (...)
            Gradient of the loss with respect to the norms

        Returns
        -------
        grad_base : torch.Tensor of shape (..., n, n)
            Gradient with respect to the base points

        grad_tangent : torch.Tensor of shape (..., n, n)
            Gradient with respect to the tangent vectors
        """
        cholesky, whitened, norm = ctx.saved_tensors
        base_shape, tangent_shape = ctx.shapes
        safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
        factor = torch.where(norm > 0, grad_output / safe_norm, torch.zeros_like(norm))[
            ..., None, None
        ]
        grad_base = grad_tangent = None
        if ctx.needs_input_grad[1]:
            grad_tangent = factor * _unwhiten_cholesky(cholesky, whitened)
            grad_tangent = grad_tangent.sum_to_size(tangent_shape)
        if ctx.needs_input_grad[0]:
            grad_base = -factor * _unwhiten_cholesky(cholesky, whitened @ whitened)
            grad_base = symmetrize(grad_base).sum_to_size(base_shape)
        return grad_base, grad_tangent


# ----------------------------
# Affine-invariant log map
# ----------------------------
def affine_invariant_log(base: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    r"""
    Affine-invariant logarithmic map on the SPD manifold.

    .. math::

        \mathrm{Log}_X(Y) = X^{1/2} \log\big(X^{-1/2} Y X^{-1/2}\big) X^{1/2}

    Maps a point :math:`Y` on the manifold to a tangent vector at base
    :math:`X`. Inverse of :func:`affine_invariant_exp`.

    Parameters
    ----------
    base : torch.Tensor of shape (..., n, n)
        Base point(s) on the SPD manifold

    point : torch.Tensor of shape (..., n, n)
        Point(s) on the SPD manifold

    Returns
    -------
    tangent : torch.Tensor of shape (..., n, n)
        Tangent vector(s) at base (symmetric matrices)
    """
    base_sqrtm, base_inv_sqrtm, _, _ = sqrtm_and_inv_sqrtm_SPD(base)
    transformed = base_inv_sqrtm @ point @ base_inv_sqrtm
    log_transformed = logm_SPD(transformed)[0]
    return base_sqrtm @ log_transformed @ base_sqrtm


# -------------------------------------------
# Affine-invariant projection onto SPD
# -------------------------------------------
def _projx(data: torch.Tensor) -> torch.Tensor:
    """Symmetrize, then clamp the eigenvalues to [1e-8, 1e8] (reference RResNet)."""
    return eigh_clamp(symmetrize(data), SPD_EIGVAL_FLOOR, SPD_EIGVAL_CEILING)[0]


affine_invariant_projx = _deprecated(
    "affine_invariant_projx",
    eigh_clamp,
    note=(
        "affine_invariant_projx(x) is eigh_clamp(symmetrize(x), 1e-8, 1e8)[0]; "
        "EighClamp is its manual-backward twin."
    ),
    call=_projx,
)
