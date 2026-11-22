"""Journal scoring protocol v1: float64, scale-safe SVD, explicit degeneracy.

No centering or row normalization. Scaling a whole matrix for numerical safety
preserves its singular-value probabilities and right-singular subspaces.
"""
from dataclasses import dataclass
import numpy as np

PROTOCOL = 'journal-scoring-v1'


class AmbiguousSubspaceError(ValueError):
    pass


@dataclass
class Spectrum:
    singular_values: np.ndarray
    right_vectors: np.ndarray
    shape: tuple
    input_scale: float


def decompose(features):
    h = np.asarray(features, dtype=np.float64)
    if h.ndim != 2 or min(h.shape) == 0 or not np.isfinite(h).all():
        raise ValueError('features must be a finite nonempty 2-D matrix')
    scale = float(np.max(np.abs(h)))
    if scale == 0:
        raise ValueError('zero features have undefined normalized spectrum')
    _, s, vt = np.linalg.svd(h / scale, full_matrices=False)
    return Spectrum(s, vt, h.shape, scale)


def effective_rank_from_singular_values(singular_values):
    s = np.asarray(singular_values, dtype=np.float64)
    if s.ndim != 1 or s.size == 0 or not np.isfinite(s).all() or (s < 0).any():
        raise ValueError('singular values must be a finite nonnegative vector')
    maximum = float(s.max())
    if maximum == 0:
        raise ValueError('all-zero spectrum is undefined')
    s = s / maximum
    # Include every positive value; do not truncate by an absolute amplitude.
    p = s[s > 0] / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def effective_rank(features):
    return effective_rank_from_singular_values(decompose(features).singular_values)


def boundary_diagnostic(spectrum, k):
    s = spectrum.singular_values
    numerical_tol = 8 * np.finfo(np.float64).eps * max(spectrum.shape)
    retained_relative = float(s[k-1] / s[0])
    # With n < d, omitted singular directions still exist and have value zero.
    next_value = float(s[k]) if k < len(s) else 0.0
    gap = float((s[k-1] - next_value) / s[0])
    full_ambient = k == spectrum.shape[1]
    ambiguous = bool(not full_ambient and (retained_relative <= numerical_tol or gap <= numerical_tol))
    return dict(k=k, relative_gap=gap, retained_relative=retained_relative,
                numerical_tolerance=numerical_tol, ambiguous=ambiguous,
                near_boundary=bool(not full_ambient and gap <= 1e-6))


def alignment_from_spectra(target, reference, k=20, strict=True):
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError('k must be a positive integer')
    if target.shape[1] != reference.shape[1]:
        raise ValueError('target/reference feature dimensions differ')
    used = min(k, *target.shape, reference.shape[0])
    td, rd = boundary_diagnostic(target, used), boundary_diagnostic(reference, used)
    ambiguous = td['ambiguous'] or rd['ambiguous']
    if strict and ambiguous:
        raise AmbiguousSubspaceError(f'nonunique top-k subspace: target={td}, reference={rd}')
    cross = target.right_vectors[:used] @ reference.right_vectors[:used].T
    sa = float(np.clip(np.sum(cross**2) / used, 0.0, 1.0))
    return dict(sa_k=sa, k_used=used, ambiguous=ambiguous, target_boundary=td, reference_boundary=rd)


def ssr_dagger(reff, sa_k, n_class=None):
    if not np.isfinite(reff) or reff < 1 or not np.isfinite(sa_k) or not 0 <= sa_k <= 1:
        raise ValueError('invalid effective rank or alignment')
    value = float(np.log(reff) - np.log(max(sa_k, 1e-12)))
    if n_class is None:
        return value
    if not np.isfinite(n_class) or n_class <= 1 or int(n_class) != n_class:
        raise ValueError('n_class must be an integer greater than one')
    return value / np.log(n_class)


def score_features(target, reference, n_class=None, k=20):
    t, r = decompose(target), decompose(reference)
    geometry = alignment_from_spectra(t, r, k=k)
    rank = effective_rank_from_singular_values(t.singular_values)
    return dict(**geometry, reff=rank, ssr_dagger=ssr_dagger(rank, geometry['sa_k'], n_class))
