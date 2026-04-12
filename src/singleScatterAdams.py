
'''This file contains the code explicitly listed in the Daytime Sky Light Field tutorial'''



def rayleigh(psi):
    ''' Rayleigh phase function '''
    # Return the Rayleigh phase function for a scattering angle psi
    # expressed in degrees.
    psi_rad = math.radians(psi)
    phase_function = (3.0/(16.0*math.pi))*(1.0 + math.pow(math.cos(psi_rad), 2))
    return phase_function


def scattered_intensity_at_tau(theta_0, theta_obs, tau, tau_max):
    ''' Give the scattered intensity (without the phase function) of
    light in the atmosphere. '''
    mu_obs = abs(math.cos(math.radians(theta_obs)))
    mu_0 = abs(math.cos(math.radians(theta_0)))
    factor0 = math.exp(-(tau_max - tau)/mu_0)
    if theta_obs < 90.0:
        factor1 = mu_0/(mu_0 + mu_obs)
        arg_inter = (tau)*(1.0/mu_obs + 1.0/mu_0)
        factor2 = 1.0 - math.exp(-arg_inter)
        return factor0 * factor1 * factor2
    if theta_0 != theta_obs:
        factor1 = mu_0 * math.exp(-tau/mu_0)/(mu_0 - mu_obs)
        arg_inter = (tau_max - tau)*(1.0/mu_obs - 1.0/mu_0)
        factor2 = 1.0 - math.exp(-arg_inter)
        return factor0 * factor1 * factor2
    return (tau_max - tau) * math.exp(-(tau_max - tau)/mu_obs)/mu_obs


def intensity_at_tau(theta_0, theta_obs, phi_obs, tau, tau_max):
    ''' Give the scattered intensity of
    light in the atmosphere
    in the direction theta, phi. '''
    u_0 = photon_unit_vector(theta_0, 0.0)
    u_1 = photon_unit_vector(theta_obs, phi_obs)
    if phi_obs == 0.0 and theta_0 == theta_obs:
        (phi, psi, theta) = (0.0, 0.0, 0.0)
    else:
        (phi, psi, theta) = rotation_angles(u_0, u_1)
    intensity = scattered_intensity_at_tau(theta_0, theta_obs, tau, tau_max) * \
        rayleigh(theta)
    # (phi, psi, theta) = rotation_angles(u_0, u_1)
    mueller_scatter = rayleigh_matrix(theta)
    mueller_rotation = rotation_matrix(psi)
    stokes_init = np.array([1.0, 0.0, 0.0, 0.0])
    scattered_stokes = np.dot(mueller_rotation, np.dot(mueller_scatter, stokes_init))
    return intensity * scattered_stokes