"""
singleScatter.py

Single-scatter plane-parallel atmospheric scattering model.
Based on the tutorial by James T. Adams (2025):
'Simple Model of the Daytime Sky Light Field'

Polarimetric formalism follows:
Van de Hulst, H.C. 'Light Scattering by Small Particles'
Dover Publications, 1957.

Author: Nikolaas Van Kley
Date: April, 11 2026
"""

import math
import numpy as np

def photon_unit_vector(theta, phi):
    """
    Convert spherical angles to a Cartesian unit vector.
    
    Parameters
    ----------
    theta : float
        Polar angle from zenith in degrees (0 = straight up, 90 = horizon)
    phi : float
        Azimuth angle in degrees (0 = reference direction)
    
    Returns
    -------
    numpy array [x, y, z]
    """
    theta_rad = math.radians(theta)
    phi_rad = math.radians(phi)
    
    x = math.sin(theta_rad) * math.cos(phi_rad)
    y = math.sin(theta_rad) * math.sin(phi_rad)
    z = math.cos(theta_rad)
    
    return np.array([x, y, z])

def rayleigh_matrix(theta):
    """
    Reduced Mueller matrix for Rayleigh scattering.
    
    Parameters
    ----------
    theta : float
        Scattering angle in degrees
    
    Returns
    -------
    4x4 numpy array
    
    Reference: Van de Hulst, Chapter 5
    """
    theta_rad = math.radians(theta)
    cos_theta = math.cos(theta_rad)
    cos2_theta = cos_theta**2
    
    denom = 1.0 + cos2_theta
    off_diag = -(1.0 - cos2_theta) / denom
    diag_34 = 2.0 * cos_theta / denom
    
    M = np.array([
        [1.0,      off_diag,  0.0,     0.0    ],
        [off_diag, 1.0,       0.0,     0.0    ],
        [0.0,      0.0,       diag_34, 0.0    ],
        [0.0,      0.0,       0.0,     diag_34]
    ])
    
    return M

def rotation_matrix(phi):
    """
    Stokes vector rotation matrix through angle phi.
    
    Parameters
    ----------
    phi : float
        Rotation angle in degrees
    
    Returns
    -------
    4x4 numpy array
    
    Reference: Van de Hulst, Chapter 5
    """
    phi_rad = math.radians(phi)
    cos2 = math.cos(2.0 * phi_rad)
    sin2 = math.sin(2.0 * phi_rad)
    
    R = np.array([
        [1.0,  0.0,   0.0,  0.0],
        [0.0,  cos2,  sin2, 0.0],
        [0.0, -sin2,  cos2, 0.0],
        [0.0,  0.0,   0.0,  1.0]
    ])
    
    return R

def rayleigh(psi):
    """
    Rayleigh phase function.
    
    Parameters
    ----------
    psi : float
        Scattering angle in degrees
    
    Returns
    -------
    float
        Normalized phase function value.
        Integral over 4pi steradians = 1.
    
    Reference: Adams (2025), Section 3.1
    """
    psi_rad = math.radians(psi)
    phase = (3.0 / (16.0 * math.pi)) * (1.0 + math.cos(psi_rad)**2)
    return phase

def rotation_angles(u0, u1):
    """
    Compute scattering and rotation angles for a scattering event.
    
    Parameters
    ----------
    u0 : numpy array
        Unit vector of incoming photon direction
    u1 : numpy array
        Unit vector of outgoing photon direction
    
    Returns
    -------
    tuple (phi, psi, theta) in degrees
        phi   : rotation from initial principal plane to scattering plane
        psi   : rotation from scattering plane to final principal plane
        theta : scattering angle between u0 and u1
    
    Reference: Van de Hulst, Chapter 5
    """
    # Zenith direction
    z_hat = np.array([0.0, 0.0, 1.0])
    
    # --- Scattering angle Theta ---
    cos_theta = np.clip(np.dot(u0, u1), -1.0, 1.0)
    theta = math.degrees(math.acos(cos_theta))
    
    # --- Normal to scattering plane ---
    n_scatter = np.cross(u0, u1)
    n_scatter_norm = np.linalg.norm(n_scatter)
    
    # Degenerate case - forward or backward scatter
    if n_scatter_norm < 1e-10:
        return (0.0, 0.0, theta)
    n_scatter = n_scatter / n_scatter_norm
    
    # --- Normal to initial principal plane ---
    n_init = np.cross(z_hat, u0)
    n_init_norm = np.linalg.norm(n_init)
    
    # Degenerate case - u0 parallel to zenith
    if n_init_norm < 1e-10:
        return (0.0, 0.0, theta)
    n_init = n_init / n_init_norm
    
    # --- Normal to final principal plane ---
    n_final = np.cross(z_hat, u1)
    n_final_norm = np.linalg.norm(n_final)
    
    # Degenerate case - u1 parallel to zenith
    if n_final_norm < 1e-10:
        return (0.0, 0.0, theta)
    n_final = n_final / n_final_norm
    
    # --- Phi: rotation from initial principal plane to scattering plane ---
    cos_phi = np.clip(np.dot(n_init, n_scatter), -1.0, 1.0)
    phi = math.degrees(math.acos(cos_phi))
    if np.dot(np.cross(n_init, n_scatter), u0) < 0:
        phi = -phi
    
    # --- Psi: rotation from scattering plane to final principal plane ---
    cos_psi = np.clip(np.dot(n_scatter, n_final), -1.0, 1.0)
    psi = math.degrees(math.acos(cos_psi))
    if np.dot(np.cross(n_scatter, n_final), u1) < 0:
        psi = -psi
    
    return (phi, psi, theta)

def scattered_intensity_at_tau(theta_0, theta_obs, tau, tau_max):
    """
    Compute scattered intensity at optical depth tau without phase function.
    
    Parameters
    ----------
    theta_0 : float
        Solar zenith angle in degrees
    theta_obs : float
        Observer zenith angle in degrees
    tau : float
        Optical depth of observer position (0 = ground)
    tau_max : float
        Total optical depth of atmosphere
    
    Returns
    -------
    float
        Scattered intensity factor
    
    Reference: Adams (2025), Section 3.1
    """
    mu_obs = abs(math.cos(math.radians(theta_obs)))
    mu_0 = abs(math.cos(math.radians(theta_0)))
    
    if theta_obs < 90.0:
        if abs(mu_0 - mu_obs) < 1e-10:
            return (tau_max / mu_0) * math.exp(-tau_max / mu_0)
        factor0 = math.exp(-(tau_max - tau) / mu_0)
        factor1 = mu_0 / (mu_0 - mu_obs)
        bracket = tau_max * (1.0 / mu_obs - 1.0 / mu_0)
        factor2 = 1.0 - math.exp(-bracket)
        return factor0 * factor1 * factor2

    # Downward looking or horizontal observer (theta_obs >= 90)
    if abs(mu_0 - mu_obs) > 1e-10:
        factor0 = math.exp(-(tau_max - tau) / mu_0)
        factor1 = mu_0 * math.exp(-tau / mu_0) / (mu_0 - mu_obs)
        arg_inter = (tau_max - tau) * (1.0 / mu_obs - 1.0 / mu_0)
        factor2 = 1.0 - math.exp(-arg_inter)
        return factor0 * factor1 * factor2

    # Degenerate case
    return ((tau_max - tau) * 
            math.exp(-(tau_max - tau) / mu_obs) / mu_obs)
def intensity_at_tau(theta_0, theta_obs, phi_obs, tau, tau_max):
    """
    Compute full Stokes vector of scattered skylight at ground level.
    
    Parameters
    ----------
    theta_0 : float
        Solar zenith angle in degrees
    theta_obs : float
        Observer zenith angle in degrees
    phi_obs : float
        Observer azimuth angle in degrees
    tau : float
        Optical depth of observer position (0 = ground)
    tau_max : float
        Total optical depth of atmosphere
    
    Returns
    -------
    numpy array [I, Q, U, V]
        Full Stokes vector of scattered light
    
    Reference: Adams (2025), Section 3.2
    """
    u_0 = photon_unit_vector(theta_0, 0.0)
    u_1 = photon_unit_vector(theta_obs, phi_obs)
    
    if phi_obs == 0.0 and theta_0 == theta_obs:
        phi, psi, theta = 0.0, 0.0, 0.0
    else:
        phi, psi, theta = rotation_angles(u_0, u_1)
    
    # Scalar intensity
    intensity = scattered_intensity_at_tau(
        theta_0, theta_obs, tau, tau_max) * rayleigh(theta)
    
    # Full Stokes vector via Mueller matrix pipeline
    stokes_init = np.array([1.0, 0.0, 0.0, 0.0])
    M = rayleigh_matrix(theta)
    R_phi = rotation_matrix(phi)
    R_psi = rotation_matrix(-psi)
    
    scattered_stokes = R_psi @ M @ R_phi @ stokes_init
    
    return intensity * scattered_stokes
