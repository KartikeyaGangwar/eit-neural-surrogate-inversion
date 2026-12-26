"""
Standalone educational EIT shape-inversion pipeline
====================================================

This file intentionally keeps the main mathematics in one place so that the
pipeline can be read from top to bottom without jumping between modules.

Pipeline
--------
1. Represent a closed inclusion boundary with 32 cubic B-spline control
   points.  The parameter vector is
       theta = [x_0, ..., x_31, y_0, ..., y_31] in R^64.
2. Evaluate the boundary and its tangent.
3. Convert the smooth boundary into element conductivities with a mollified
   divergence-theorem indicator.
4. Differentiate conductivity analytically with respect to theta.
5. Compose the FEM conductivity Jacobian with dSigma/dtheta:
       J_theta = J_sigma @ dSigma/dtheta.
6. Optionally use a PyTorch neural surrogate for voltage and autodiff
   Jacobians.
7. Solve the least-squares inverse problem with Levenberg-Marquardt.

The exact EIDORS/Octave process is deliberately not duplicated here because
it is an external runtime.  A small FEMBackend protocol below documents the
only two calls required by the inversion code.

Run:
    python standalone_eit_pipeline.py

The demo uses a deterministic synthetic linear forward model, so it runs
without EIDORS, PyTorch, checkpoints, or repository data files.  The
geometry and conductivity functions are the same numerical model used by the
modular implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

import numpy as np


# ============================================================================
# 1. AUTHORITATIVE CONSTANTS
# ============================================================================

N_CONTROL = 32
N_THETA = 2 * N_CONTROL
N_BOUNDARY_SAMPLES = 1024
DOMAIN_RADIUS = 1.0
MOLLIFIER_EPS = 0.05
MOLLIFIER_EPS2 = MOLLIFIER_EPS**2
SERIES_THRESHOLD = 1.0e-10
ALPHA = 80.0
SIGMA_BACKGROUND = 1.0
SIGMA_INCLUSION = 1.0e-4
N_ELECTRODES = 16
N_STIMULATIONS = N_ELECTRODES * (N_ELECTRODES - 1) // 2
N_MEASUREMENTS = N_STIMULATIONS * N_ELECTRODES


# ============================================================================
# 2. CLOSED CUBIC B-SPLINE GEOMETRY
# ============================================================================

def theta_to_control_points(theta: np.ndarray) -> np.ndarray:
    """Convert [x_0..x_31,y_0..y_31] into an array of shape (32, 2)."""
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (N_THETA,):
        raise ValueError(f"theta must have shape ({N_THETA},), got {theta.shape}")
    return np.column_stack((theta[:N_CONTROL], theta[N_CONTROL:]))


def control_points_to_theta(control_points: np.ndarray) -> np.ndarray:
    """Convert control points of shape (32, 2) into the canonical theta."""
    points = np.asarray(control_points, dtype=float)
    if points.shape != (N_CONTROL, 2):
        raise ValueError(f"control_points must have shape ({N_CONTROL}, 2)")
    return np.concatenate((points[:, 0], points[:, 1]))


def _cubic_basis(t: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Return cubic uniform B-spline basis functions and d/dt derivatives."""
    b0 = (1.0 - t) ** 3 / 6.0
    b1 = (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0
    b2 = (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0
    b3 = t**3 / 6.0
    db0 = -(1.0 - t) ** 2 / 2.0
    db1 = (3.0 * t**2 - 4.0 * t) / 2.0
    db2 = (-3.0 * t**2 + 2.0 * t + 1.0) / 2.0
    db3 = t**2 / 2.0
    return b0, b1, b2, b3, db0, db1, db2, db3


def compute_bspline_boundary(
    theta: np.ndarray,
    n_samples: int = N_BOUNDARY_SAMPLES,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate a periodic cubic B-spline.

    The parameter u covers [0, 32).  Each interval uses four wrapped control
    points.  The returned tangent is d(boundary)/du, not a unit tangent.
    """
    if n_samples < 8:
        raise ValueError("n_samples must be at least 8")
    cp = theta_to_control_points(theta)
    u = np.linspace(0.0, float(N_CONTROL), n_samples + 1)[:-1]
    segment = np.floor(u).astype(int)
    t = u - segment
    b0, b1, b2, b3, db0, db1, db2, db3 = _cubic_basis(t)
    i0 = segment % N_CONTROL
    i1 = (segment + 1) % N_CONTROL
    i2 = (segment + 2) % N_CONTROL
    i3 = (segment + 3) % N_CONTROL

    points = (
        b0[:, None] * cp[i0]
        + b1[:, None] * cp[i1]
        + b2[:, None] * cp[i2]
        + b3[:, None] * cp[i3]
    )
    tangents = (
        db0[:, None] * cp[i0]
        + db1[:, None] * cp[i1]
        + db2[:, None] * cp[i2]
        + db3[:, None] * cp[i3]
    )
    return points, tangents


def sample_reference_geometry() -> np.ndarray:
    """Return the repository's canonical concave reference geometry."""
    points = np.array(
        [
            [0.45, 0.00], [0.43, 0.10], [0.36, 0.19], [0.25, 0.27],
            [0.12, 0.31], [-0.02, 0.30], [-0.15, 0.25], [-0.28, 0.18],
            [-0.38, 0.07], [-0.42, -0.06], [-0.38, -0.18], [-0.29, -0.27],
            [-0.17, -0.31], [-0.04, -0.30], [0.06, -0.24], [0.03, -0.13],
            [-0.05, -0.06], [-0.10, 0.03], [-0.07, 0.12], [0.02, 0.17],
            [0.13, 0.16], [0.22, 0.10], [0.28, 0.00], [0.25, -0.10],
            [0.18, -0.17], [0.27, -0.22], [0.38, -0.19], [0.46, -0.12],
            [0.49, -0.04], [0.48, 0.02], [0.47, 0.05], [0.45, 0.00],
        ],
        dtype=float,
    )
    return control_points_to_theta(points)


# ============================================================================
# 3. GEOMETRY VALIDATION
# ============================================================================

def _orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ab = b - a
    ac = c - a
    return float(ab[0] * ac[1] - ab[1] * ac[0])


def _segments_intersect(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> bool:
    """Inclusive segment test, including collinear overlap."""
    eps = 1.0e-12
    o1, o2 = _orientation(a, b, c), _orientation(a, b, d)
    o3, o4 = _orientation(c, d, a), _orientation(c, d, b)

    def on_segment(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps
            and min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps
        )

    if (o1 * o2 < -eps and o3 * o4 < -eps):
        return True
    return (
        abs(o1) <= eps and on_segment(a, c, b)
        or abs(o2) <= eps and on_segment(a, d, b)
        or abs(o3) <= eps and on_segment(c, a, d)
        or abs(o4) <= eps and on_segment(c, b, d)
    )


def check_self_intersection(points: np.ndarray) -> bool:
    """Check non-neighbouring segments of a closed polygonal approximation."""
    points = np.asarray(points, dtype=float)
    n = len(points)
    for i in range(n):
        a, b = points[i], points[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_intersect(a, b, points[j], points[(j + 1) % n]):
                return True
    return False


def check_geometry_validity(
    theta: np.ndarray,
    domain_radius: float = DOMAIN_RADIUS,
    margin: float = 0.02,
) -> Tuple[bool, str]:
    """Validate finiteness, domain containment, and self-intersection."""
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (N_THETA,):
        return False, f"theta shape must be ({N_THETA},), got {theta.shape}"
    if not np.all(np.isfinite(theta)):
        return False, "theta contains NaN or infinity"
    if not 0.0 <= margin < domain_radius:
        return False, "margin must satisfy 0 <= margin < domain_radius"

    limit = domain_radius - margin
    control_points = theta_to_control_points(theta)
    if np.max(np.linalg.norm(control_points, axis=1)) > limit:
        return False, "a control point is outside the FEM domain"

    boundary, _ = compute_bspline_boundary(theta, 256)
    if np.max(np.linalg.norm(boundary, axis=1)) > limit:
        return False, "the B-spline boundary is outside the FEM domain"
    if check_self_intersection(boundary):
        return False, "the B-spline boundary self-intersects"
    return True, "valid"


# ============================================================================
# 4. CONDUCTIVITY FIELD AND ANALYTIC DERIVATIVE
# ============================================================================

def compute_sigma_and_derivative(
    theta: np.ndarray,
    element_centres: np.ndarray,
    sigma_background: float = SIGMA_BACKGROUND,
    sigma_inclusion: float = SIGMA_INCLUSION,
    alpha: float = ALPHA,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute element conductivity and dSigma/dtheta.

    For an element centre p and boundary point q(u), define

        s = ||q - p||^2
        A(s) = (1 - exp(-s/eps^2)) / s
        H(p) = 1/(2*pi) * integral A(s) * (q_x'*(q_y-p_y)
                                                - q_y'*(q_x-p_x)) du.

    The removable singularity at s=0 is evaluated by a Taylor series.
    Conductivity is then a smooth inside/outside transition:

        occupancy = 0.5 * (1 + tanh(alpha*(H - 0.5)))
        sigma = sigma_bg + (sigma_inc - sigma_bg) * occupancy.

    The derivative below applies the product rule to A(s)*cross(q-p,q').
    """
    theta = np.asarray(theta, dtype=float)
    centres = np.asarray(element_centres, dtype=float)
    if theta.shape != (N_THETA,):
        raise ValueError(f"theta must have shape ({N_THETA},)")
    if centres.ndim != 2 or centres.shape[1] != 2:
        raise ValueError("element_centres must have shape (n_elements, 2)")
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and positive")

    n_elements = len(centres)
    points, tangents = compute_bspline_boundary(theta, N_BOUNDARY_SAMPLES)
    u = np.linspace(0.0, float(N_CONTROL), N_BOUNDARY_SAMPLES + 1)[:-1]
    segment = np.floor(u).astype(int)
    t = u - segment
    b0, b1, b2, b3, db0, db1, db2, db3 = _cubic_basis(t)
    indices = np.column_stack(
        (segment % N_CONTROL, (segment + 1) % N_CONTROL,
         (segment + 2) % N_CONTROL, (segment + 3) % N_CONTROL)
    )
    basis = (b0, b1, b2, b3)
    dbasis = (db0, db1, db2, db3)

    h = np.zeros(n_elements)
    dh = np.zeros((n_elements, N_THETA))
    factor = (N_CONTROL / N_BOUNDARY_SAMPLES) / (2.0 * np.pi)

    for m, (q, tangent) in enumerate(zip(points, tangents)):
        rx, ry = q[0] - centres[:, 0], q[1] - centres[:, 1]
        s = rx * rx + ry * ry
        small = s < SERIES_THRESHOLD
        a = np.empty(n_elements)
        a_prime = np.empty(n_elements)
        ss = s[small]
        a[small] = 1.0 / MOLLIFIER_EPS2 - ss / (2.0 * MOLLIFIER_EPS2**2)
        a[small] += ss**2 / (6.0 * MOLLIFIER_EPS2**3)
        a_prime[small] = -1.0 / (2.0 * MOLLIFIER_EPS2**2)
        a_prime[small] += ss / (3.0 * MOLLIFIER_EPS2**3)
        normal = ~small
        sn = s[normal]
        e = np.exp(-sn / MOLLIFIER_EPS2)
        a[normal] = (1.0 - e) / sn
        a_prime[normal] = ((1.0 + sn / MOLLIFIER_EPS2) * e - 1.0) / sn**2

        cross = rx * tangent[1] - ry * tangent[0]
        h += factor * a * cross

        for local, cp_index in enumerate(indices[m]):
            b, db = basis[local][m], dbasis[local][m]
            d_cross_x = b * tangent[1] - ry * db
            d_cross_y = -b * tangent[0] + rx * db
            dh[:, cp_index] += factor * (
                a_prime * (2.0 * rx * b) * cross + a * d_cross_x
            )
            dh[:, N_CONTROL + cp_index] += factor * (
                a_prime * (2.0 * ry * b) * cross + a * d_cross_y
            )

    occupancy_argument = alpha * (h - 0.5)
    tanh_value = np.tanh(occupancy_argument)
    occupancy = 0.5 * (1.0 + tanh_value)
    doccupancy_dh = 0.5 * alpha * (1.0 - tanh_value**2)
    delta_sigma = sigma_inclusion - sigma_background
    sigma = sigma_background + delta_sigma * occupancy
    dsigma = delta_sigma * doccupancy_dh[:, None] * dh
    return sigma, dsigma


# ============================================================================
# 5. FEM INTERFACE AND JACOBIAN COMPOSITION
# ============================================================================

class FEMBackend(Protocol):
    """Minimal interface implemented by the real EIDORS/Octave backend."""

    def solve(self, theta: np.ndarray) -> np.ndarray:
        """Return physical voltages with shape (N_MEASUREMENTS,)."""

    def solve_with_jacobian(
        self, theta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return voltage and dV/dtheta with shapes (N_MEASUREMENTS,), (N_MEASUREMENTS, 64)."""


def compose_geometry_jacobian(
    conductivity_jacobian: np.ndarray,
    conductivity_parameter_jacobian: np.ndarray,
) -> np.ndarray:
    """Apply the chain rule J_theta = J_sigma @ dSigma/dtheta."""
    j_sigma = np.asarray(conductivity_jacobian, dtype=float)
    d_sigma = np.asarray(conductivity_parameter_jacobian, dtype=float)
    if j_sigma.ndim != 2 or d_sigma.ndim != 2:
        raise ValueError("both Jacobians must be two-dimensional")
    if j_sigma.shape[1] != d_sigma.shape[0]:
        raise ValueError("J_sigma columns must equal dSigma/dtheta rows")
    if d_sigma.shape[1] != N_THETA:
        raise ValueError(f"dSigma/dtheta must have {N_THETA} columns")
    return j_sigma @ d_sigma


# ============================================================================
# 6. NOISE AND OPTIONAL PYTORCH SURROGATE
# ============================================================================

def add_gaussian_noise(
    voltage: np.ndarray,
    noise_fraction: float,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Add N(0, (noise_fraction * std(voltage))^2) measurement noise."""
    voltage = np.asarray(voltage, dtype=float)
    if not np.all(np.isfinite(voltage)):
        raise ValueError("voltage must contain only finite values")
    if not np.isfinite(noise_fraction) or noise_fraction < 0.0:
        raise ValueError("noise_fraction must be finite and non-negative")
    if noise_fraction == 0.0:
        return voltage.copy()
    rng = np.random.default_rng(seed)
    return voltage + rng.normal(
        0.0, noise_fraction * float(np.std(voltage)), size=voltage.shape
    )


def make_pytorch_surrogate(
    hidden_dim: int = 128,
    n_blocks: int = 3,
):
    """
    Build a compact optional PyTorch surrogate.

    The import is local: geometry, conductivity, and LM remain usable when
    PyTorch is not installed.  The model returns normalized voltages; real
    checkpoints must provide their training mean/std for denormalization.
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError("Install PyTorch to use the neural surrogate") from exc

    class ResidualBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.activation = nn.SiLU()

        def forward(self, x):
            return self.activation(x + self.layers(x))

    class Surrogate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(N_THETA, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.blocks = nn.Sequential(
                *(ResidualBlock() for _ in range(n_blocks))
            )
            self.head = nn.Linear(hidden_dim, N_MEASUREMENTS)
            self.register_buffer("voltage_mean", torch.zeros(N_MEASUREMENTS))
            self.register_buffer("voltage_std", torch.ones(N_MEASUREMENTS))

        def forward(self, theta):
            x = self.blocks(self.encoder(theta))
            return self.head(x)

        def predict_physical(self, theta):
            return self.forward(theta) * (self.voltage_std + 1.0e-8) + self.voltage_mean

    return Surrogate()


# ============================================================================
# 7. LEVENBERG-MARQUARDT INVERSION
# ============================================================================

class InversionProblem(Protocol):
    def residual_and_jacobian(
        self, theta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return r(theta) and J(theta) for least squares."""


@dataclass
class LMConfig:
    max_iterations: int = 50
    lambda_initial: float = 1.0e-2
    lambda_minimum: float = 1.0e-12
    lambda_maximum: float = 1.0e8
    gradient_tolerance: float = 1.0e-6
    step_tolerance: float = 1.0e-6
    objective_tolerance: float = 1.0e-8


@dataclass
class LMResult:
    theta: np.ndarray
    objective: float
    iterations: int
    converged: bool
    reason: str


def solve_lm(
    problem: InversionProblem,
    theta_initial: np.ndarray,
    config: LMConfig = LMConfig(),
) -> LMResult:
    """
    Solve min_theta 1/2 ||r(theta)||^2 with damped Gauss-Newton steps.

    The predicted quadratic decrease is
        1/2 * delta^T (lambda*delta - g),
    because the normal equations are (J^T J + lambda I)delta = -g.
    A step is accepted only when it produces a positive actual decrease.
    """
    theta = np.asarray(theta_initial, dtype=float).copy()
    if theta.shape != (N_THETA,):
        raise ValueError(f"theta_initial must have shape ({N_THETA},)")
    valid, reason = check_geometry_validity(theta)
    if not valid:
        raise ValueError(f"invalid initial geometry: {reason}")

    damping = config.lambda_initial
    residual, jacobian = problem.residual_and_jacobian(theta)
    objective = 0.5 * float(residual @ residual)
    gradient = jacobian.T @ residual

    for iteration in range(config.max_iterations):
        gradient_norm = float(np.linalg.norm(gradient))
        if gradient_norm < config.gradient_tolerance:
            return LMResult(theta, objective, iteration, True, "gradient tolerance")

        normal_matrix = jacobian.T @ jacobian + damping * np.eye(N_THETA)
        try:
            step = np.linalg.solve(normal_matrix, -gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(normal_matrix, -gradient, rcond=None)[0]
        if np.linalg.norm(step) < config.step_tolerance:
            return LMResult(theta, objective, iteration, True, "step tolerance")

        trial_theta = theta + step
        valid, _ = check_geometry_validity(trial_theta)
        if not valid:
            damping = min(config.lambda_maximum, 2.0 * damping)
            continue

        trial_residual, _ = problem.residual_and_jacobian(trial_theta)
        trial_objective = 0.5 * float(trial_residual @ trial_residual)
        actual_decrease = objective - trial_objective
        predicted_decrease = 0.5 * float(step @ (damping * step - gradient))

        if actual_decrease > 0.0 and predicted_decrease > 0.0:
            relative_decrease = actual_decrease / max(objective, 1.0e-14)
            theta = trial_theta
            residual = trial_residual
            objective = trial_objective
            residual, jacobian = problem.residual_and_jacobian(theta)
            gradient = jacobian.T @ residual
            damping = max(config.lambda_minimum, damping / 3.0)
            if relative_decrease < config.objective_tolerance:
                return LMResult(theta, objective, iteration + 1, True, "objective tolerance")
        else:
            damping = min(config.lambda_maximum, 2.0 * damping)
            if damping >= config.lambda_maximum:
                return LMResult(theta, objective, iteration + 1, False, "maximum damping")

    return LMResult(theta, objective, config.max_iterations, False, "maximum iterations")


# ============================================================================
# 8. DETERMINISTIC RUNNABLE DEMO
# ============================================================================

class SyntheticLinearProblem:
    """
    Small dependency-free problem used only to demonstrate LM mechanics.

    It is not a replacement for EIDORS.  The real project supplies
    residual_and_jacobian through the FEM backend or a trained surrogate.
    """

    def __init__(self, target_theta: np.ndarray, seed: int = 7) -> None:
        self.target = np.asarray(target_theta, dtype=float)
        rng = np.random.default_rng(seed)
        self.matrix = rng.normal(0.0, 1.0, (N_THETA, N_THETA))
        self.matrix /= np.linalg.norm(self.matrix, axis=0, keepdims=True)

    def residual_and_jacobian(
        self, theta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        residual = self.matrix @ (theta - self.target)
        return residual, self.matrix


def main() -> None:
    theta = sample_reference_geometry()
    valid, message = check_geometry_validity(theta)
    print(f"Reference geometry: {message}")
    boundary, tangent = compute_bspline_boundary(theta, 128)
    print(f"Boundary shape: {boundary.shape}, tangent shape: {tangent.shape}")

    centres = np.array([[0.0, 0.0], [0.30, 0.0], [0.85, 0.0]])
    sigma, dsigma = compute_sigma_and_derivative(theta, centres)
    print(f"Conductivity: {sigma}")
    print(f"dSigma/dtheta shape: {dsigma.shape}")

    target = theta.copy()
    target[:N_CONTROL] *= 0.92
    target[N_CONTROL:] *= 0.92
    result = solve_lm(SyntheticLinearProblem(target), theta)
    print(
        f"LM demo: converged={result.converged}, "
        f"iterations={result.iterations}, objective={result.objective:.3e}"
    )


if __name__ == "__main__":
    main()
