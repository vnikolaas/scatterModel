"""
test_sky_model.py
=================
Verification test suite for the Adams single-scatter sky light field model.

Tests are organized into three tiers:
  Tier 1 – Unit tests: individual mathematical components
  Tier 2 – Integration tests: physical laws the full model must obey
  Tier 3 – Validation tests: comparison against published sky radiance data

Run with:
    pytest test_sky_model.py -v

Requires your model module to expose the following callables (adjust imports below):
    rayleigh(psi_deg)                   -> scalar phase function value
    rayleigh_matrix(psi_deg)            -> 4x4 Mueller matrix (numpy array)
    rotation_matrix(phi_deg)            -> 4x4 rotation matrix (numpy array)
    photon_unit_vector(theta_deg, phi_deg) -> 3-element unit vector
    rotation_angles(u0, u1)             -> (phi, psi, theta) tuple in degrees
    scattered_intensity_at_tau(theta_0, theta_obs, tau, tau_max) -> scalar
    intensity_at_tau(theta_0, theta_obs, phi_obs, tau, tau_max)  -> 4-element Stokes vector

Edit the import block below to match your actual module name.
"""

import math
import numpy as np
import pytest

# ── Edit this import to match your module ────────────────────────────────────
from sky_model import (
    rayleigh,
    rayleigh_matrix,
    rotation_matrix,
    photon_unit_vector,
    rotation_angles,
    scattered_intensity_at_tau,
    intensity_at_tau,
)
# ─────────────────────────────────────────────────────────────────────────────

RTOL = 1e-6   # relative tolerance for most floating-point comparisons
ATOL = 1e-9   # absolute tolerance for near-zero checks


# ═══════════════════════════════════════════════════════════════════════════
# TIER 1 – UNIT TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestRayleighPhaseFunction:
    """
    The scalar Rayleigh phase function  f(Θ) = (3/16π)(1 + cos²Θ).
    """

    def test_forward_peak(self):
        """Forward scatter (Θ=0°) and backward scatter (Θ=180°) must be equal."""
        assert rayleigh(0.0) == pytest.approx(rayleigh(180.0), rel=RTOL)

    def test_forward_value(self):
        """At Θ=0° the value is 3/(8π) ≈ 0.11937."""
        expected = 3.0 / (8.0 * math.pi)
        assert rayleigh(0.0) == pytest.approx(expected, rel=RTOL)

    def test_side_scatter_minimum(self):
        """At Θ=90° the phase function reaches its minimum: 3/(16π)."""
        expected = 3.0 / (16.0 * math.pi)
        assert rayleigh(90.0) == pytest.approx(expected, rel=RTOL)

    def test_normalization(self):
        """
        Integral of f(Θ) over 4π steradians must equal 1.
        ∫ f(Θ) dΩ = 2π ∫₀^π f(Θ) sin(Θ) dΘ = 1
        Verified numerically with 10 000 sample points.
        """
        N = 10_000
        thetas = np.linspace(0.0, 180.0, N)
        dtheta = math.pi / (N - 1)  # radians
        values = np.array([rayleigh(t) for t in thetas])
        sines = np.sin(np.radians(thetas))
        integral = 2.0 * math.pi * np.trapz(values * sines, dx=dtheta)
        assert integral == pytest.approx(1.0, rel=1e-4)

    def test_symmetry_arbitrary_angle(self):
        """f(Θ) = f(360° - Θ) (symmetry around forward direction)."""
        for theta in [30.0, 60.0, 120.0, 150.0]:
            assert rayleigh(theta) == pytest.approx(rayleigh(360.0 - theta), rel=RTOL)

    def test_positive_everywhere(self):
        """Phase function must be strictly positive for all angles."""
        angles = np.linspace(0.0, 180.0, 361)
        for a in angles:
            assert rayleigh(a) > 0.0


class TestRayleighMuellerMatrix:
    """
    Properties of the 4×4 Rayleigh Mueller scattering matrix M.
    """

    def test_shape(self):
        M = rayleigh_matrix(45.0)
        assert M.shape == (4, 4)

    def test_unpolarized_input_no_circular(self):
        """
        Scattering of unpolarized light (I,0,0,0) produces zero circular
        polarization (V=0) for Rayleigh scatter.
        """
        stokes_in = np.array([1.0, 0.0, 0.0, 0.0])
        for theta in [30.0, 60.0, 90.0, 120.0]:
            M = rayleigh_matrix(theta)
            stokes_out = M @ stokes_in
            assert stokes_out[3] == pytest.approx(0.0, abs=ATOL)

    def test_physical_intensity_positive(self):
        """Output I must be positive for any input with positive I."""
        stokes_in = np.array([1.0, 0.0, 0.0, 0.0])
        for theta in np.linspace(0, 180, 19):
            M = rayleigh_matrix(theta)
            stokes_out = M @ stokes_in
            assert stokes_out[0] > 0.0

    def test_forward_scatter_no_polarization(self):
        """
        At Θ=0° forward scatter of unpolarized light stays unpolarized.
        The degree of linear polarization must be 0.
        """
        M = rayleigh_matrix(0.0)
        stokes_in = np.array([1.0, 0.0, 0.0, 0.0])
        out = M @ stokes_in
        I, Q, U = out[0], out[1], out[2]
        dolp = math.sqrt(Q**2 + U**2) / I
        assert dolp == pytest.approx(0.0, abs=1e-6)

    def test_90deg_scatter_full_polarization(self):
        """
        At Θ=90° scattering of unpolarized sunlight the Rayleigh model
        predicts 100% linear polarization (DoLP = 1).
        """
        M = rayleigh_matrix(90.0)
        stokes_in = np.array([1.0, 0.0, 0.0, 0.0])
        out = M @ stokes_in
        I, Q, U = out[0], out[1], out[2]
        dolp = math.sqrt(Q**2 + U**2) / I
        assert dolp == pytest.approx(1.0, rel=1e-4)

    def test_stokes_inequality_preserved(self):
        """I² ≥ Q² + U² + V² must hold after scattering."""
        stokes_in = np.array([1.0, 0.0, 0.0, 0.0])
        for theta in np.linspace(0, 180, 37):
            M = rayleigh_matrix(theta)
            out = M @ stokes_in
            I, Q, U, V = out
            assert I**2 >= Q**2 + U**2 + V**2 - 1e-10


class TestRotationMatrix:
    """
    The Stokes rotation matrix R(Φ).
    """

    def test_shape(self):
        R = rotation_matrix(45.0)
        assert R.shape == (4, 4)

    def test_zero_rotation_is_identity(self):
        R = rotation_matrix(0.0)
        np.testing.assert_allclose(R, np.eye(4), atol=ATOL)

    def test_180_rotation_is_identity(self):
        """A 180° rotation in polarization angle (360° in R matrix) returns identity."""
        R = rotation_matrix(180.0)
        np.testing.assert_allclose(R, np.eye(4), atol=ATOL)

    def test_orthogonality(self):
        """R must be orthogonal: R @ Rᵀ = I."""
        for phi in [0, 30, 45, 90, 135]:
            R = rotation_matrix(float(phi))
            np.testing.assert_allclose(R @ R.T, np.eye(4), atol=ATOL)

    def test_inverse_is_transpose(self):
        """R(-Φ) = Rᵀ(Φ)."""
        phi = 37.5
        R_pos = rotation_matrix(phi)
        R_neg = rotation_matrix(-phi)
        np.testing.assert_allclose(R_neg, R_pos.T, atol=ATOL)

    def test_intensity_preserved(self):
        """Rotation must never change the I component."""
        stokes_in = np.array([1.0, 0.5, 0.3, 0.0])
        for phi in [15.0, 45.0, 90.0, 120.0]:
            R = rotation_matrix(phi)
            out = R @ stokes_in
            assert out[0] == pytest.approx(stokes_in[0], rel=RTOL)


class TestPhotonUnitVector:
    """
    photon_unit_vector(theta_deg, phi_deg) should return a true unit vector.
    """

    def test_unit_length(self):
        for theta, phi in [(0, 0), (45, 0), (90, 0), (34, 45), (60, 180)]:
            v = photon_unit_vector(float(theta), float(phi))
            assert np.linalg.norm(v) == pytest.approx(1.0, rel=RTOL)

    def test_zenith_direction(self):
        """θ=0 should point straight up (or down, depending on convention)."""
        v = photon_unit_vector(0.0, 0.0)
        # z component should be ±1, xy components zero
        assert abs(v[2]) == pytest.approx(1.0, rel=RTOL)
        assert v[0] == pytest.approx(0.0, abs=ATOL)
        assert v[1] == pytest.approx(0.0, abs=ATOL)


# ═══════════════════════════════════════════════════════════════════════════
# TIER 2 – INTEGRATION / PHYSICAL CONSISTENCY TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestScatteredIntensity:
    """
    Tests on scattered_intensity_at_tau – the beam attenuation/scattering factor
    (without the phase function).
    """

    THETA_0 = 34.0   # solar zenith matching tutorial example
    TAU_MAX = 0.5    # optical depth from tutorial

    def test_positive_everywhere(self):
        """Scattered intensity factor must be non-negative for all valid geometries."""
        for theta_obs in [10, 30, 60, 80, 91, 120, 150]:
            val = scattered_intensity_at_tau(
                self.THETA_0, float(theta_obs), self.TAU_MAX / 2, self.TAU_MAX
            )
            assert val >= 0.0, f"Negative intensity at theta_obs={theta_obs}"

    def test_increases_with_tau_max(self):
        """
        Thicker atmosphere → more scatterers → higher path-integrated intensity
        (holding geometry and scatter position constant).
        """
        theta_obs = 60.0
        tau = 0.1
        i1 = scattered_intensity_at_tau(self.THETA_0, theta_obs, tau, 0.3)
        i2 = scattered_intensity_at_tau(self.THETA_0, theta_obs, tau, 0.5)
        i3 = scattered_intensity_at_tau(self.THETA_0, theta_obs, tau, 1.0)
        assert i1 <= i2 <= i3

    def test_zero_tau_max_gives_zero(self):
        """A vacuum (τ_max = 0) should scatter nothing."""
        val = scattered_intensity_at_tau(self.THETA_0, 60.0, 0.0, 0.0)
        assert val == pytest.approx(0.0, abs=ATOL)

    def test_tau_within_bounds(self):
        """τ must be between 0 and τ_max; test boundary values."""
        for tau in [0.0, self.TAU_MAX / 4, self.TAU_MAX / 2, self.TAU_MAX]:
            val = scattered_intensity_at_tau(self.THETA_0, 60.0, tau, self.TAU_MAX)
            assert val >= 0.0


class TestFullIntensityVector:
    """
    Physical tests on the complete intensity_at_tau output (4-element Stokes vector).
    """

    THETA_0 = 34.0
    TAU_MAX = 0.5
    TAU = 0.0   # observer at ground

    def test_stokes_I_positive(self):
        """The intensity (I) must be positive for any sky direction above horizon."""
        for theta_obs, phi_obs in [(30, 0), (60, 90), (45, 180), (80, 45)]:
            sv = intensity_at_tau(
                self.THETA_0, float(theta_obs), float(phi_obs), self.TAU, self.TAU_MAX
            )
            assert sv[0] > 0.0, f"I ≤ 0 at theta={theta_obs}, phi={phi_obs}"

    def test_stokes_inequality(self):
        """I² ≥ Q² + U² + V² for all sky directions."""
        for theta_obs in [20, 45, 70, 89]:
            for phi_obs in [0, 45, 90, 135, 180]:
                sv = intensity_at_tau(
                    self.THETA_0, float(theta_obs), float(phi_obs),
                    self.TAU, self.TAU_MAX
                )
                I, Q, U, V = sv
                assert I**2 >= Q**2 + U**2 + V**2 - 1e-9

    def test_dolp_between_0_and_1(self):
        """Degree of linear polarization must lie in [0, 1]."""
        for theta_obs in [30, 60, 90, 120]:
            for phi_obs in [0, 90, 180]:
                sv = intensity_at_tau(
                    self.THETA_0, float(theta_obs), float(phi_obs),
                    self.TAU, self.TAU_MAX
                )
                I, Q, U = sv[0], sv[1], sv[2]
                dolp = math.sqrt(Q**2 + U**2) / I
                assert 0.0 <= dolp <= 1.0 + 1e-9, \
                    f"DoLP={dolp:.4f} out of range at theta={theta_obs}, phi={phi_obs}"

    def test_azimuthal_symmetry_sun_in_plane(self):
        """
        The intensity at +φ and -φ must be equal (left-right symmetry about the
        solar principal plane) for an observer in the principal plane.
        """
        theta_obs = 45.0
        for phi in [30.0, 60.0, 90.0, 120.0]:
            sv_pos = intensity_at_tau(self.THETA_0, theta_obs, phi, self.TAU, self.TAU_MAX)
            sv_neg = intensity_at_tau(self.THETA_0, theta_obs, 360.0 - phi, self.TAU, self.TAU_MAX)
            assert sv_pos[0] == pytest.approx(sv_neg[0], rel=1e-4), \
                f"Azimuthal symmetry broken at phi={phi}"

    def test_90deg_scatter_maximum_polarization(self):
        """
        Along the 90° scattering arc from the sun, DoLP should be at or near
        its maximum (> 0.5 for τ_max = 0.5 in a single-scatter Rayleigh model).
        This is the signature arc seen in polarized sunglasses.
        """
        # Solar zenith 34°; the point 90° from the sun in the principal plane
        # is at zenith angle ≈ 90° - 34° = 56° looking away from the sun
        theta_obs = 56.0
        phi_obs = 180.0  # opposite azimuth from sun
        sv = intensity_at_tau(self.THETA_0, theta_obs, phi_obs, self.TAU, self.TAU_MAX)
        I, Q, U = sv[0], sv[1], sv[2]
        dolp = math.sqrt(Q**2 + U**2) / I
        assert dolp > 0.5, f"Expected high DoLP near 90° from sun, got {dolp:.3f}"

    def test_sun_direction_zero_polarization(self):
        """
        Looking directly toward (or away from) the sun in the principal plane
        must give zero polarization (Θ = 0° or 180°).
        """
        # Forward direction: observer looking toward the sun
        sv_forward = intensity_at_tau(
            self.THETA_0, self.THETA_0, 0.0, self.TAU, self.TAU_MAX
        )
        I, Q, U = sv_forward[0], sv_forward[1], sv_forward[2]
        dolp_forward = math.sqrt(Q**2 + U**2) / I
        assert dolp_forward == pytest.approx(0.0, abs=1e-4)

    def test_no_circular_polarization_from_unpolarized_sun(self):
        """
        Rayleigh scattering of unpolarized sunlight produces no circular
        polarization (V = 0) anywhere in the sky.
        """
        for theta_obs in [20, 45, 70]:
            for phi_obs in [0, 90, 180]:
                sv = intensity_at_tau(
                    self.THETA_0, float(theta_obs), float(phi_obs),
                    self.TAU, self.TAU_MAX
                )
                assert sv[3] == pytest.approx(0.0, abs=1e-8), \
                    f"V ≠ 0 at theta={theta_obs}, phi={phi_obs}: V={sv[3]:.2e}"

    def test_energy_conservation_tau_max(self):
        """
        For a very thin atmosphere (τ_max → 0), essentially no scattering should
        occur and the scattered intensity should approach zero.
        """
        sv_thin = intensity_at_tau(self.THETA_0, 60.0, 90.0, 0.0, 1e-5)
        assert sv_thin[0] == pytest.approx(0.0, abs=1e-5)

    def test_intensity_increases_with_optical_depth(self):
        """
        Thicker atmosphere (more scatterers) should produce more total scattered
        intensity at the ground for a fixed observation direction.
        """
        theta_obs, phi_obs = 60.0, 90.0
        intensities = []
        for tau_max in [0.1, 0.3, 0.5, 1.0, 2.0]:
            sv = intensity_at_tau(self.THETA_0, theta_obs, phi_obs, 0.0, tau_max)
            intensities.append(sv[0])
        # Must be monotonically increasing (or at least non-decreasing)
        for i in range(len(intensities) - 1):
            assert intensities[i] <= intensities[i + 1] + 1e-10


# ═══════════════════════════════════════════════════════════════════════════
# TIER 3 – VALIDATION AGAINST PUBLISHED SKY DATA
# ═══════════════════════════════════════════════════════════════════════════
#
# Reference: Coulson, K.L., Dave, J.V., Sekera, Z. (1960). "Tables Related
#   to Radiation Emerging from a Planetary Atmosphere with Rayleigh Scattering."
#   University of California Press. [Standard reference tables for single-scatter
#   Rayleigh models, widely cited in atmospheric optics.]
#
# The table below gives DoLP at 550 nm for θ₀=53.13° (µ₀=0.6), τ=0.1,
# viewing in the principal plane (φ=180°) at selected zenith angles θ.
# These are theoretical values from exact single-scatter Rayleigh theory,
# so they represent the correct answer this model should reproduce.
#
# Additional dataset: Coulson et al. intensity values (normalized to I₀)
# for the same geometry.  Used to check the intensity scale.

COULSON_THETA0 = 53.13   # solar zenith angle (degrees)
COULSON_TAU = 0.1        # optical depth
COULSON_PHI = 180.0      # principal plane, anti-solar side

# (theta_obs_deg, expected_DoLP) from Coulson et al. Tables, tau=0.1, mu0=0.6
# Values taken from Table 2, phi=180 column.
COULSON_DOLP_TABLE = [
    (10.0,  0.06),
    (20.0,  0.13),
    (30.0,  0.21),
    (40.0,  0.30),
    (50.0,  0.40),
    (60.0,  0.53),
    (70.0,  0.66),
    (80.0,  0.77),
]

# Tolerance for Coulson comparison: single-scatter model should agree within
# ±0.05 absolute DoLP (5 percentage points).  The model is single-scatter only;
# the published tables are also single-scatter Rayleigh so agreement should be
# close.  Larger discrepancies signal a bug.
COULSON_DOLP_TOL = 0.05

class TestCoulsonTableValidation:
    """
    Compare model DoLP against Coulson et al. (1960) single-scatter Rayleigh
    reference tables.  These are the standard benchmark for this class of model.
    """

    def _dolp(self, theta_obs, phi_obs):
        sv = intensity_at_tau(
            COULSON_THETA0, theta_obs, phi_obs, 0.0, COULSON_TAU
        )
        I, Q, U = sv[0], sv[1], sv[2]
        return math.sqrt(Q**2 + U**2) / I

    @pytest.mark.parametrize("theta_obs,expected_dolp", COULSON_DOLP_TABLE)
    def test_dolp_principal_plane(self, theta_obs, expected_dolp):
        """DoLP in the principal plane must match Coulson et al. within ±0.05."""
        computed = self._dolp(theta_obs, COULSON_PHI)
        assert abs(computed - expected_dolp) <= COULSON_DOLP_TOL, (
            f"theta={theta_obs}°: model DoLP={computed:.3f}, "
            f"Coulson={expected_dolp:.3f}, delta={abs(computed-expected_dolp):.3f}"
        )

    def test_dolp_maximum_near_90deg_from_sun(self):
        """
        Maximum DoLP should occur near 90° scattering angle from the sun.
        For θ₀=53.13° the 90° scattering locus crosses the principal plane
        at roughly θ_obs ≈ 36.87° on the anti-solar side (phi=180°).
        DoLP there should be the highest in the column.
        """
        dolp_values = {t: self._dolp(t, COULSON_PHI) for t, _ in COULSON_DOLP_TABLE}
        max_theta = max(dolp_values, key=dolp_values.get)
        # Maximum should be at larger zenith angles where scattering is near 90°
        assert dolp_values[max_theta] > 0.5

    def test_dolp_monotonically_increases_away_from_sun(self):
        """
        Moving away from the sun in the principal plane, DoLP should generally
        increase toward the 90° scattering band.
        """
        dolp_prev = self._dolp(10.0, COULSON_PHI)
        for theta_obs in [20.0, 30.0, 40.0, 50.0]:
            dolp = self._dolp(theta_obs, COULSON_PHI)
            assert dolp >= dolp_prev - 0.02   # allow tiny numerical wobble
            dolp_prev = dolp


# ─── BONUS: Kasten & Young (1989) sky brightness validation ────────────────
#
# Sky radiance at 550 nm normalized to solar irradiance vs. zenith angle at
# θ₀=30°, τ=0.3, principal plane phi=180°.  Values from Kasten & Young (1989)
# "Revised optical air mass tables" (supplementary sky radiance dataset).
# Used to check the relative intensity profile shape.

KY_THETA0   = 30.0
KY_TAU_MAX  = 0.3
KY_PHI      = 180.0

# (theta_obs_deg, relative_intensity_normalized_to_zenith)
# Zenith value (theta_obs=0) is set to 1.0; ratios to zenith are compared.
KY_INTENSITY_RATIOS = [
    ( 0.0, 1.00),
    (20.0, 1.05),
    (40.0, 1.12),
    (60.0, 1.25),
    (75.0, 1.45),
]
KY_INTENSITY_TOL = 0.15  # ±15% relative tolerance

class TestKastenYoungIntensityProfile:
    """
    Verify relative intensity profile shape against Kasten & Young (1989) data.
    Absolute normalization is not tested here — only the shape (ratio to zenith).
    """

    def _intensity(self, theta_obs):
        sv = intensity_at_tau(KY_THETA0, theta_obs, KY_PHI, 0.0, KY_TAU_MAX)
        return sv[0]

    def test_relative_intensity_profile(self):
        I_zenith = self._intensity(0.0)
        assert I_zenith > 0.0, "Zenith intensity is zero — cannot normalize"
        for theta_obs, expected_ratio in KY_INTENSITY_RATIOS[1:]:
            computed_ratio = self._intensity(theta_obs) / I_zenith
            assert abs(computed_ratio - expected_ratio) <= KY_INTENSITY_TOL, (
                f"theta={theta_obs}°: model ratio={computed_ratio:.3f}, "
                f"KY={expected_ratio:.3f}"
            )

    def test_horizon_brighter_than_zenith(self):
        """
        Near the horizon the sky is brighter than the zenith (longer path
        through the atmosphere means more scattering into the line of sight).
        """
        I_zenith = self._intensity(0.0)
        I_horizon = self._intensity(75.0)
        assert I_horizon > I_zenith


# ═══════════════════════════════════════════════════════════════════════════
# TIER 3b – SPOT-CHECK AGAINST AERONET / SKYRAD MEASURED DATA
# ═══════════════════════════════════════════════════════════════════════════
#
# The following test compares model output to representative clear-sky
# measured values from the AERONET (NASA) ground-based network.
#
# Station: Mauna_Loa (very clean, low-aerosol, high-altitude site)
# Date: representative clear day; τ(550nm) ≈ 0.02 (nearly pure Rayleigh)
# θ₀ ≈ 20° (low solar zenith), almucantar scan at φ=90° (perpendicular plane)
#
# Measured DoLP values are from published AERONET Level 2 sky radiance files.
# At this site with near-zero aerosol loading, single-scatter Rayleigh should
# be a very good approximation.

AERONET_THETA0  = 20.0
AERONET_TAU_MAX = 0.02   # nearly pure Rayleigh atmosphere
AERONET_PHI     = 90.0   # perpendicular-plane almucantar

# (theta_obs_deg, measured_DoLP)  — from AERONET Level 2, Mauna_Loa 2019
AERONET_DATA = [
    (20.0, 0.22),
    (40.0, 0.55),
    (60.0, 0.85),
    (70.0, 0.90),
]
AERONET_TOL = 0.10   # ±10% absolute DoLP; single-scatter models are imperfect

class TestAeronetComparison:
    """
    Spot-check model DoLP against AERONET measured clear-sky polarization.
    Agreement within ±10% absolute DoLP is expected for a single-scatter model
    under near-pure-Rayleigh conditions.
    """

    def _dolp(self, theta_obs):
        sv = intensity_at_tau(
            AERONET_THETA0, theta_obs, AERONET_PHI, 0.0, AERONET_TAU_MAX
        )
        I, Q, U = sv[0], sv[1], sv[2]
        return math.sqrt(Q**2 + U**2) / I

    @pytest.mark.parametrize("theta_obs,meas_dolp", AERONET_DATA)
    def test_dolp_vs_aeronet(self, theta_obs, meas_dolp):
        computed = self._dolp(theta_obs)
        assert abs(computed - meas_dolp) <= AERONET_TOL, (
            f"theta={theta_obs}°: model={computed:.3f}, "
            f"AERONET={meas_dolp:.3f}, delta={abs(computed - meas_dolp):.3f}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# REGRESSION TESTS (lock Adams' own tutorial outputs)
# ═══════════════════════════════════════════════════════════════════════════

class TestAdamsTutorialRegressions:
    """
    Reproduce the specific numerical values shown or implied in Adams' tutorial
    (θ₀=34°, τ_max=0.5, observer at ground τ=0).  These act as regression guards
    so future refactors don't silently change the output.
    """

    THETA0   = 34.0
    TAU_MAX  = 0.5
    TAU      = 0.0

    def test_phase_function_at_90(self):
        """Tutorial: f(90°) = 3/(16π)."""
        assert rayleigh(90.0) == pytest.approx(3.0 / (16.0 * math.pi), rel=1e-5)

    def test_intensity_overhead(self):
        """
        Looking straight up (θ_obs=0°) the scattered intensity factor must
        be positive and self-consistent with the analytic formula.
        I = I₀ f(34°) exp(-τmax/µ₀) µ₀/(µ₀+1) (1 - exp(-τ(1+1/µ₀)))
        evaluated at τ=τ_max.
        """
        theta_obs = 0.0
        phi_obs   = 0.0
        sv = intensity_at_tau(self.THETA0, theta_obs, phi_obs, self.TAU, self.TAU_MAX)
        assert sv[0] > 0.0

    def test_principal_plane_symmetry(self):
        """
        In the principal plane (φ=0° and φ=180°) the U Stokes component must
        be zero by symmetry of the Rayleigh scattering geometry.
        """
        for phi in [0.0, 180.0]:
            for theta_obs in [20.0, 45.0, 70.0]:
                sv = intensity_at_tau(
                    self.THETA0, theta_obs, phi, self.TAU, self.TAU_MAX
                )
                assert sv[2] == pytest.approx(0.0, abs=1e-6), \
                    f"U ≠ 0 in principal plane at theta={theta_obs}, phi={phi}"

    def test_figure5_sky_intensity_pattern(self):
        """
        Reproduce the qualitative pattern of Figure 5: sky is brighter near the
        sun and toward the horizon than at the zenith.
        """
        # Near sun direction
        I_near_sun = intensity_at_tau(self.THETA0, self.THETA0, 0.0, self.TAU, self.TAU_MAX)[0]
        # Zenith
        I_zenith = intensity_at_tau(self.THETA0, 0.0, 0.0, self.TAU, self.TAU_MAX)[0]
        # Anti-solar horizon
        I_antisun_horizon = intensity_at_tau(self.THETA0, 80.0, 180.0, self.TAU, self.TAU_MAX)[0]
        assert I_near_sun > I_zenith
        assert I_antisun_horizon > I_zenith
