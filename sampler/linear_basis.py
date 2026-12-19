"""
Module for Creating the smooth basis functions.
"""


import numpy as np
import pickle
from numpy.polynomial.legendre import legvander
from numpy.polynomial.chebyshev import chebvander
from scipy.interpolate import BSpline

def construct_legendre_basis(x: np.ndarray,
                             y: np.ndarray,
                             n_x_coeffs: int,
                             n_y_coeffs: int):
    """
    Construct a 2D legendre polynomial basis.

    f(x,y) = Σ_{m,n} a_{mn} P_m(x) P_n(y)
    Parameters
    ----------
    x, y : ndarray
        1D coordinate arrays.
    n_x_coeffs, n_y_coeffs : int
        Number of Polynomial modes in x and y.

    Returns
    -------
    basis : ndarray
        Shape (len(x)*len(y), n_x_coeffs*n_y_coeffs).
    """
    # Create 2D coordinate grid
    xx, yy = np.meshgrid(x, y)

    x_flat = xx.ravel()
    y_flat = yy.ravel()
    # Legendre Vandermonde matrices
    #
    # Columns are:
    # P_0(x), P_1(x), ..., P_(n_x_coeffs-1)(x)
    Vx = legvander(x_flat, n_x_coeffs - 1)
    Vy = legvander(y_flat, n_y_coeffs - 1)

    # Construct all combinations P_n(y) * P_m(x)
    basis = (Vy[:, :, None] * Vx[:, None, :]).reshape(
        x_flat.size,
        n_x_coeffs * n_y_coeffs
    )

    return np.asarray(basis, dtype=np.float64)


def construct_chebyshev_basis(x: np.ndarray,
                              y: np.ndarray,
                              n_x_coeffs: int,
                              n_y_coeffs: int):
    """
    Construct a 2D legendre Chebyshev basis.

    f(x,y) = Σ_{m,n} a_{mn} T_m(x) T_n(y)
    Parameters
    ----------
    x, y : ndarray
        1D coordinate arrays.
    n_x_coeffs, n_y_coeffs : int
        Number of Polynomial modes in x and y.

    Returns
    -------
    basis : ndarray
        Shape (len(x)*len(y), n_x_coeffs*n_y_coeffs).
    """
    # Create 2D coordinate grid
    xx, yy = np.meshgrid(x, y)

    x_flat = xx.ravel()
    y_flat = yy.ravel()
    # Legendre Vandermonde matrices
    #
    # Columns are:
    # P_0(x), P_1(x), ..., P_(n_x_coeffs-1)(x)
    Vx = chebvander(x_flat, n_x_coeffs - 1)
    Vy = chebvander(y_flat, n_y_coeffs - 1)

    # Construct all combinations P_n(y) * P_m(x)
    basis = (Vy[:, :, None] * Vx[:, None, :]).reshape(
        x_flat.size,
        n_x_coeffs * n_y_coeffs
    )

    return np.asarray(basis, dtype=np.float64)

def polybasis_gen(x: np.ndarray,
                  y: np.ndarray,
                  n_x_coeffs: int,
                  n_y_coeffs: int):
    """
    Construct a 2D polynomial basis of the form

        f(x,y) = Σ_{m,n} a_{mn} x^m y^n

    Parameters
    ----------
    x, y : ndarray
        1D coordinate arrays.
    n_x_coeffs, n_y_coeffs : int
        Number of Polynomial modes in x and y.

    Returns
    -------
    basis : ndarray
        Shape (len(x)*len(y), n_x_coeffs*n_y_coeffs).
    """
    xx, yy = np.meshgrid(x, y)

    x_flat = xx.ravel()
    y_flat = yy.ravel()

    Vx = np.vander(x_flat, n_x_coeffs)
    Vy = np.vander(y_flat, n_y_coeffs)

    # Swap order to match original implementation
    basis = (Vy[:, :, None] * Vx[:, None, :]).reshape(
        x_flat.size, n_x_coeffs * n_y_coeffs
    )
    basis = np.asarray(basis, dtype=np.float64) # Ensure the basis is of type float64
    return basis


def construct_fourier_basis(
        x: np.ndarray,
        y: np.ndarray,
        n_x_coeffs: int,
        n_y_coeffs: int,
    ) -> np.ndarray:
    """
    Construct a 2D Fourier basis of the form

        cos(2πmx + 2πny)
        sin(2πmx + 2πny)

    Parameters
    ----------
    x, y : ndarray
        1D coordinate arrays.
    n_x_coeffs, n_y_coeffs : int
        Number of Fourier modes in x and y.

    Returns
    -------
    basis : ndarray
        Shape (len(x)*len(y), 2*n_x_coeffs*n_y_coeffs).
        The first half of the columns are cosine terms and the
        second half are sine terms.
    """
 
    xx, yy = np.meshgrid(x, y)

    x_flat = np.asarray(xx, dtype=np.float64).ravel()
    y_flat = np.asarray(yy, dtype=np.float64).ravel()

    m = np.arange(n_x_coeffs)
    n = np.arange(n_y_coeffs)

    # Shape: (Npoints, n_x_coeffs)
    phase_x = 2 * np.pi * x_flat[:, None] * m 

    # Shape: (Npoints, n_y_coeffs)
    phase_y = 2 * np.pi * y_flat[:, None] * n 

    # Shape: (Npoints, n_y_coeffs, n_x_coeffs)
    phase = phase_y[:, :, None] + phase_x[:, None, :]

    # Flatten the mode dimensions
    cos_basis = np.cos(phase).reshape(x_flat.size, -1)
    sin_basis = np.sin(phase).reshape(x_flat.size, -1)

    # Remove the identically zero sin(m=0, n=0) mode.
    sin_basis = sin_basis[:, 1:]

    basis = np.hstack((cos_basis, sin_basis))

    return np.asarray(basis, dtype=np.float64)


def construct_spline_basis(
    x: np.ndarray,
    y: np.ndarray,
    n_x_coeffs: int,
    n_y_coeffs: int,
    degree: int = 3,
) -> np.ndarray:
    """
    Construct a 2D tensor-product B-spline basis.

    f(x,y) = sum_ij c_ij B_i(x) B_j(y)

    Parameters
    ----------
    x, y : ndarray
        1D coordinate arrays.

    n_x_coeffs, n_y_coeffs : int
        Number of spline basis functions in x and y.

    degree : int, optional
        Spline polynomial degree. Default is 3 (cubic).
        Automatically reduced if fewer than degree+1
        basis functions are requested.

    Returns
    -------
    basis : ndarray
        Shape (len(x)*len(y), n_x_coeffs*n_y_coeffs).

        Column ordering matches polybasis_gen:
        y basis index outermost, x basis index innermost.
    """

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1D arrays.")

    if x.size == 0 or y.size == 0:
        raise ValueError("x and y must not be empty.")

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x and y must contain finite values.")

    if n_x_coeffs < 1 or n_y_coeffs < 1:
        raise ValueError("Number of coefficients must be >= 1.")

    if degree < 0:
        raise ValueError("degree must be >= 0.")

    # Reduce degree if insufficient basis functions
    degree_x = min(degree, n_x_coeffs - 1)
    degree_y = min(degree, n_y_coeffs - 1)

    def construct_1d_basis(coords, n_coeffs, degree):

        xmin = np.min(coords)
        xmax = np.max(coords)

        if xmin == xmax:
            if n_coeffs != 1:
                raise ValueError(
                    "Coordinates must span a non-zero range "
                    "when using multiple basis functions."
                )
            return np.ones((len(coords), 1), dtype=np.float64)

        # Number of interior knots
        n_interior = n_coeffs - degree - 1

        # Uniformly distributed interior knots
        interior = np.linspace(
            xmin, xmax, n_interior + 2
        )[1:-1]

        # Clamped knot vector
        knots = np.concatenate((
            np.repeat(xmin, degree + 1),
            interior,
            np.repeat(xmax, degree + 1)
        ))

        # Construct sparse 1D design matrix, then densify
        return BSpline.design_matrix(
            coords,
            knots,
            degree,
            extrapolate=False
        ).toarray()

    # Construct independent 1D spline bases
    Bx = construct_1d_basis(x, n_x_coeffs, degree_x)
    By = construct_1d_basis(y, n_y_coeffs, degree_y)

    # Tensor product.
    # Ordering: (y coordinate, x coordinate, y mode, x mode)
    basis = np.einsum(
        'yj,xi->yxji',
        By,
        Bx,
        optimize=True
    ).reshape(
        len(y) * len(x),
        n_y_coeffs * n_x_coeffs
    )

    return np.asarray(basis, dtype=np.float64)




BASIS_DICT = {'polynomial':polybasis_gen,
              'fourier':construct_fourier_basis,
              'legendre':construct_legendre_basis,
              'chebyshev':construct_chebyshev_basis,
              'spline':construct_spline_basis}

class BasisConstructor:
    """
    Basis construction for smooth functions in time and frequency.
    """
    
    def __init__(self,
                 times: np.ndarray | None,
                 frequencies: np.ndarray | None,
                 n_time_modes: int | None,
                 n_freq_modes: int | None,
                 basis_function,
                 time_norm: float | int | None=None,
                 frequency_norm: float | int | None=None,
                 zero_time: bool = False,
                 pickle_path: str | None = None,
                 norm_to_pm_one: bool = True,
                 padding: float|int = 0.,
                 ):

        print(f"BasisConstructor: {basis_function} with {n_time_modes} time modes and {n_freq_modes} frequency modes.")

        if isinstance(basis_function, str):
            assert basis_function in BASIS_DICT, f"Basis function '{basis_function}' not recognized. Available options: {list(BASIS_DICT.keys())}"
            basis_function = BASIS_DICT[basis_function]

        if pickle_path is not None:
            try:
                with open(pickle_path, 'rb') as f:
                    loaded_obj = pickle.load(f)
                    self.__dict__.update(loaded_obj.__dict__)
                    return
            except FileNotFoundError:
                pass  # If the file doesn't exist, continue with normal initialization

        else:
            assert n_freq_modes >= 1, 'n_freq_modes must be >= 1'
            assert n_time_modes >= 1, 'n_time_modes must be >= 1'

            self.x, self.y = frequencies, times
            self.n_x_modes, self.n_y_modes = n_freq_modes, n_time_modes

            if zero_time:
                self.y = self.y - self.y[0] # zeros time

            if not norm_to_pm_one:
                if time_norm is not None:
                    self.y = self.y / time_norm
                if frequency_norm is not None:
                    self.x = self.x / frequency_norm
            else:
                self.x = self.norm_across_ones(self.x, padding_perc=padding)
                self.y = self.norm_across_ones(self.y, padding_perc=padding)
            
            self.basis_matrix = basis_function(self.x, self.y,
                                            self.n_x_modes, self.n_y_modes)

    def norm_across_ones(self,
                         array: np.ndarray,
                         padding_perc=0):
        array_min = np.min(array)
        array_max = np.max(array)

        delta_a = array_max - array_min

        array_min -= (padding_perc / 100) * delta_a
        array_max += (padding_perc / 100) * delta_a

        array_center = (array_min + array_max) / 2
        delta_a = (array_max - array_min) / 2

        return (array - array_center) / delta_a


    def pickle(self, path: str):
        """
        Pickle and save object to file. 
        """
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    def reconstruct_surface(self,
                            amplitudes):
        """
        Reconstruct the 2D surface given a vector of associated basis amplitudes.
        """
        return (self.basis_matrix @ amplitudes).reshape(len(self.y), len(self.x))
