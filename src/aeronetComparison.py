"""
aeronet_comparison.py
=====================
Downloads AERONET almucantar sky-scan data and compares it to the
Adams single-scatter Rayleigh sky model.

USAGE
-----
    # Quick demo with bundled synthetic data (no network needed):
    python aeronet_comparison.py --demo

    # Real AERONET data from Mauna_Loa, a specific date:
    python aeronet_comparison.py --station Mauna_Loa --date 2019-03-15

    # Any AERONET station and date range:
    python aeronet_comparison.py --station GSFC --start 2022-06-01 --end 2022-06-30

    # Save plots to disk instead of showing interactively:
    python aeronet_comparison.py --demo --save

DEPENDENCIES
------------
    pip install requests numpy matplotlib scipy pandas

AERONET API
-----------
    Uses the AERONET Web Service v3 REST API (no login required for Level 1.5/2.0).
    https://aeronet.gsfc.nasa.gov/print_web_data_help_v3_new.html

NOTES
-----
  - The comparison focuses on DEGREE OF LINEAR POLARIZATION (DoLP) because it
    is a normalized quantity (0–1) that is insensitive to absolute radiometric
    calibration.  Intensity ratios relative to zenith are also compared.
  - The model uses your sky_model.intensity_at_tau(); edit the import below.
  - On clean days (AOD < 0.05 at 500 nm) single-scatter Rayleigh should agree
    to within ~10% DoLP.  Larger deviations near the horizon or under hazy
    conditions are physically expected (multiple scattering, aerosol phase fn).
"""

import argparse
import math
import sys
import textwrap
from datetime import datetime, timedelta
from io import StringIO

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import requests
import pandas as pd

# ── Edit this import to match your module ────────────────────────────────────
try:
    from sky_model import intensity_at_tau
    MODEL_AVAILABLE = True
except ImportError:
    MODEL_AVAILABLE = False
    print("WARNING: sky_model not found.  Running in demo / geometry-only mode.")
# ─────────────────────────────────────────────────────────────────────────────


# ═══════════════════════════════════════════════════════════════════════════
# 1.  MODEL WRAPPER
# ═══════════════════════════════════════════════════════════════════════════

def model_dolp(theta0_deg, theta_obs_deg, phi_obs_deg, tau_max):
    """
    Return degree of linear polarization (DoLP) from the Adams model.

    Parameters
    ----------
    theta0_deg   : solar zenith angle (degrees)
    theta_obs_deg: observer zenith angle (degrees)
    phi_obs_deg  : observer azimuth relative to sun (degrees, 0=toward sun)
    tau_max      : total optical depth of atmosphere
    """
    if not MODEL_AVAILABLE:
        return _analytic_rayleigh_dolp(theta0_deg, theta_obs_deg, phi_obs_deg)

    sv = intensity_at_tau(theta0_deg, theta_obs_deg, phi_obs_deg, 0.0, tau_max)
    I, Q, U = sv[0], sv[1], sv[2]
    if I <= 0:
        return 0.0
    return math.sqrt(Q**2 + U**2) / I


def model_intensity(theta0_deg, theta_obs_deg, phi_obs_deg, tau_max):
    """Return the I component of the Stokes vector from the Adams model."""
    if not MODEL_AVAILABLE:
        return _analytic_rayleigh_intensity(theta0_deg, theta_obs_deg, phi_obs_deg, tau_max)

    sv = intensity_at_tau(theta0_deg, theta_obs_deg, phi_obs_deg, 0.0, tau_max)
    return sv[0]


# ── Fallback analytic Rayleigh implementation (used when sky_model is absent) ─

def _rayleigh_phase(psi_deg):
    psi = math.radians(psi_deg)
    return (3.0 / (16.0 * math.pi)) * (1.0 + math.cos(psi) ** 2)


def _scattering_angle(theta0, theta_obs, phi_obs):
    """Cosine of scattering angle via dot product of unit vectors."""
    t0, p0     = math.radians(theta0),     0.0
    t1, p1     = math.radians(theta_obs),  math.radians(phi_obs)
    ki = np.array([math.sin(t0)*math.cos(p0),
                   math.sin(t0)*math.sin(p0),
                   math.cos(t0)])
    kf = np.array([math.sin(t1)*math.cos(p1),
                   math.sin(t1)*math.sin(p1),
                   math.cos(t1)])
    return math.degrees(math.acos(np.clip(np.dot(ki, kf), -1, 1)))


def _analytic_rayleigh_dolp(theta0, theta_obs, phi_obs):
    """
    Exact single-scatter Rayleigh DoLP from the reduced Mueller matrix.
    M[0,0] = (1 + cos²Θ)/2,  M[1,0] = -(sin²Θ)/2  (unnormalized elements).
    DoLP = sin²Θ / (1 + cos²Θ).
    """
    Theta = math.radians(_scattering_angle(theta0, theta_obs, phi_obs))
    sin2  = math.sin(Theta) ** 2
    cos2  = math.cos(Theta) ** 2
    denom = 1.0 + cos2
    return sin2 / denom if denom > 0 else 0.0


def _analytic_rayleigh_intensity(theta0, theta_obs, phi_obs, tau_max):
    mu0  = abs(math.cos(math.radians(theta0)))
    mu   = abs(math.cos(math.radians(theta_obs)))
    Theta = _scattering_angle(theta0, theta_obs, phi_obs)
    f     = _rayleigh_phase(Theta)
    if abs(mu0 - mu) < 1e-9:
        return f * tau_max * math.exp(-tau_max / mu) / mu
    factor = math.exp(-tau_max / mu) * mu0 / (mu0 - mu)
    bracket = 1.0 - math.exp(-tau_max * (1.0/mu - 1.0/mu0))
    return f * factor * bracket


# ═══════════════════════════════════════════════════════════════════════════
# 2.  AERONET DATA DOWNLOAD
# ═══════════════════════════════════════════════════════════════════════════

AERONET_BASE = "https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3"

def download_aeronet_almucantar(station: str, start_date: str, end_date: str,
                                 level: int = 15) -> pd.DataFrame:
    """
    Download AERONET Level 1.5 or 2.0 almucantar polarization data.

    Parameters
    ----------
    station    : AERONET station name (e.g. 'Mauna_Loa', 'GSFC')
    start_date : 'YYYY-MM-DD'
    end_date   : 'YYYY-MM-DD'
    level      : 15 (Level 1.5) or 20 (Level 2.0)

    Returns
    -------
    pd.DataFrame with columns including Date, Time, Solar_Zenith_Angle,
    Almucantar angles, and polarization/radiance values.
    """
    sd = datetime.strptime(start_date, "%Y-%m-%d")
    ed = datetime.strptime(end_date,   "%Y-%m-%d")

    params = {
        "site":        station,
        "year":        sd.year,
        "month":       sd.month,
        "day":         sd.day,
        "year2":       ed.year,
        "month2":      ed.month,
        "day2":        ed.day,
        "ALM15":       1 if level == 15 else 0,
        "ALM20":       1 if level == 20 else 0,
        "if_no_html":  1,
    }

    print(f"  Contacting AERONET for {station} ({start_date} → {end_date}) ...")
    try:
        resp = requests.get(AERONET_BASE, params=params, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"AERONET download failed: {e}") from e

    text = resp.text
    # Find the data block (skip header lines starting with '<')
    lines = [l for l in text.splitlines() if not l.startswith("<") and l.strip()]
    if len(lines) < 3:
        raise ValueError(
            f"No almucantar data returned for {station}. "
            "Try a different date or check the station name at aeronet.gsfc.nasa.gov"
        )

    # The AERONET almucantar format has variable columns; parse generically
    header_idx = next(i for i, l in enumerate(lines) if "Date" in l or "date" in l)
    header = lines[header_idx].strip()
    data_lines = lines[header_idx + 1:]

    df = pd.read_csv(
        StringIO(header + "\n" + "\n".join(data_lines)),
        sep=",",
        low_memory=False,
        na_values=["N/A", "-999", ""],
    )
    df.columns = [c.strip() for c in df.columns]
    print(f"  Downloaded {len(df)} almucantar scan rows.")
    return df


def parse_almucantar_row(row, df_columns):
    """
    Extract geometry and polarization arrays from one AERONET almucantar row.

    AERONET almucantar files store one scan per row with columns like:
        Scattering_Angle[i], P/Total_440nm[i], P/Total_675nm[i], ...
    for i = 1..N angles.

    Returns dict with keys: theta0, phi_angles, dolp_440, dolp_675, aod_500
    """
    result = {}

    # Solar zenith angle
    for col in ["Solar_Zenith_Angle(Degrees)", "Solar_Zenith_Angle", "SZA"]:
        if col in df_columns:
            result["theta0"] = float(row[col])
            break

    # AOD at 500 nm (proxy for τ_max in the visible)
    for col in ["AOD_500nm", "AOD_500", "Optical_Depth_500"]:
        if col in df_columns:
            result["aod_500"] = float(row[col]) if not pd.isna(row[col]) else 0.1
            break
    else:
        result["aod_500"] = 0.1  # fallback

    # Scattering angles and polarization ratios
    scat_cols = sorted([c for c in df_columns if c.startswith("Scattering_Angle")],
                       key=lambda c: int(''.join(filter(str.isdigit, c)) or '0'))
    pol_cols_440 = sorted([c for c in df_columns if "P/Total_440" in c or "Polarized_Radiance440" in c],
                          key=lambda c: int(''.join(filter(str.isdigit, c.split("[")[-1])) or '0'))
    pol_cols_675 = sorted([c for c in df_columns if "P/Total_675" in c or "Polarized_Radiance675" in c],
                          key=lambda c: int(''.join(filter(str.isdigit, c.split("[")[-1])) or '0'))

    if scat_cols:
        result["scat_angles"] = [float(row[c]) for c in scat_cols if not pd.isna(row[c])]
    if pol_cols_440:
        result["dolp_440"] = [float(row[c]) for c in pol_cols_440 if not pd.isna(row[c])]
    if pol_cols_675:
        result["dolp_675"] = [float(row[c]) for c in pol_cols_675 if not pd.isna(row[c])]

    return result


# ═══════════════════════════════════════════════════════════════════════════
# 3.  GEOMETRY HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def scattering_to_zenith_azimuth(theta0_deg, scat_angle_deg):
    """
    In an almucantar scan the observer stays at fixed zenith = theta0 (same
    elevation as the sun) while sweeping in azimuth.  The scattering angle Θ
    varies with azimuth φ as:

        cos Θ = cos²θ₀ + sin²θ₀ cos φ

    Given Θ, invert to find φ.  Returns phi in degrees (0=toward sun).
    """
    theta0 = math.radians(theta0_deg)
    Theta  = math.radians(scat_angle_deg)
    cos_phi = (math.cos(Theta) - math.cos(theta0)**2) / math.sin(theta0)**2
    cos_phi = np.clip(cos_phi, -1.0, 1.0)
    return math.degrees(math.acos(cos_phi))   # 0..180°


def rayleigh_tau_from_aod(aod_500, wavelength_nm=550):
    """
    Estimate total optical depth τ_max including Rayleigh contribution.
    Rayleigh optical depth at sea level: τ_R ≈ 0.0094 (λ/µm)^{-4.05}
    Total: τ = τ_aerosol + τ_Rayleigh
    """
    lam_um = wavelength_nm / 1000.0
    tau_rayleigh = 0.0094 * lam_um**(-4.05)
    # Angstrom exponent assumed ~1.3 (typical fine-mode aerosol)
    tau_aer = aod_500 * (500.0 / wavelength_nm) ** 1.3
    return tau_rayleigh + tau_aer


# ═══════════════════════════════════════════════════════════════════════════
# 4.  DEMO DATA (synthetic Rayleigh + noise; no network needed)
# ═══════════════════════════════════════════════════════════════════════════

def make_demo_scan(theta0_deg=34.0, tau_max=0.08, noise=0.03):
    """
    Generate a synthetic almucantar scan using the analytic Rayleigh DoLP
    plus Gaussian noise to simulate real measurement scatter.
    """
    np.random.seed(42)
    # Scattering angles for a typical AERONET almucantar scan
    scat_angles = np.array([5, 10, 15, 20, 25, 30, 40, 50, 60,
                             70, 80, 90, 100, 110, 120, 130, 140,
                             150, 160, 170], dtype=float)

    dolp_true   = []
    phi_angles  = []
    intensities = []

    for sa in scat_angles:
        try:
            phi = scattering_to_zenith_azimuth(theta0_deg, sa)
        except Exception:
            phi = sa
        phi_angles.append(phi)
        d = _analytic_rayleigh_dolp(theta0_deg, theta0_deg, phi)
        dolp_true.append(d)
        I = _analytic_rayleigh_intensity(theta0_deg, theta0_deg, phi, tau_max)
        intensities.append(I)

    dolp_meas = np.clip(
        np.array(dolp_true) + np.random.normal(0, noise, len(dolp_true)), 0, 1
    )

    return {
        "theta0":      theta0_deg,
        "tau_max":     tau_max,
        "scat_angles": scat_angles,
        "phi_angles":  np.array(phi_angles),
        "dolp_true":   np.array(dolp_true),
        "dolp_meas":   dolp_meas,
        "intensities": np.array(intensities),
        "label":       f"Synthetic Rayleigh scan (θ₀={theta0_deg}°, τ={tau_max})",
    }


# ═══════════════════════════════════════════════════════════════════════════
# 5.  COMPARISON ENGINE
# ═══════════════════════════════════════════════════════════════════════════

def run_model_comparison(theta0_deg, tau_max, scat_angles):
    """
    Run the Adams model for a list of scattering angles along an almucantar
    (observer zenith = theta0, azimuth varies).

    Returns arrays of model DoLP and model intensity.
    """
    model_dolps = []
    model_ints  = []
    for sa in scat_angles:
        try:
            phi = scattering_to_zenith_azimuth(theta0_deg, float(sa))
        except Exception:
            phi = float(sa)
        d = model_dolp(theta0_deg, theta0_deg, phi, tau_max)
        I = model_intensity(theta0_deg, theta0_deg, phi, tau_max)
        model_dolps.append(d)
        model_ints.append(I)
    return np.array(model_dolps), np.array(model_ints)


def compute_statistics(meas, model):
    """Return dict of comparison statistics."""
    diff = np.array(meas) - np.array(model)
    return {
        "bias":  float(np.mean(diff)),
        "rmse":  float(np.sqrt(np.mean(diff**2))),
        "mae":   float(np.mean(np.abs(diff))),
        "r":     float(np.corrcoef(meas, model)[0, 1]) if len(meas) > 2 else float('nan'),
        "n":     len(meas),
    }


# ═══════════════════════════════════════════════════════════════════════════
# 6.  PLOTTING
# ═══════════════════════════════════════════════════════════════════════════

STYLE = {
    "bg":       "#0d1117",
    "fg":       "#e6edf3",
    "accent1":  "#58a6ff",   # model — blue
    "accent2":  "#f78166",   # measured — orange-red
    "accent3":  "#3fb950",   # residuals — green
    "grid":     "#21262d",
    "font":     "DejaVu Sans",
}


def setup_style():
    plt.rcParams.update({
        "figure.facecolor":  STYLE["bg"],
        "axes.facecolor":    STYLE["bg"],
        "axes.edgecolor":    STYLE["grid"],
        "axes.labelcolor":   STYLE["fg"],
        "axes.titlecolor":   STYLE["fg"],
        "xtick.color":       STYLE["fg"],
        "ytick.color":       STYLE["fg"],
        "grid.color":        STYLE["grid"],
        "grid.linestyle":    "--",
        "grid.alpha":        0.6,
        "text.color":        STYLE["fg"],
        "legend.facecolor":  "#161b22",
        "legend.edgecolor":  STYLE["grid"],
        "font.family":       STYLE["font"],
        "font.size":         10,
    })


def plot_comparison(scan_data, model_dolps, model_ints, stats, save=False):
    """
    Four-panel comparison figure:
      1. DoLP vs scattering angle (main comparison)
      2. Residuals (measured – model)
      3. Intensity vs scattering angle
      4. 1:1 scatter plot (measured vs model DoLP)
    """
    setup_style()
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(
        "Adams Single-Scatter Rayleigh Model  ×  AERONET Almucantar Scan",
        fontsize=14, fontweight="bold", y=0.98, color=STYLE["fg"]
    )

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.38, wspace=0.32,
                           left=0.07, right=0.97, top=0.92, bottom=0.08)

    ax_main  = fig.add_subplot(gs[0, :2])   # DoLP comparison (wide)
    ax_resid = fig.add_subplot(gs[1, :2])   # Residuals (wide)
    ax_int   = fig.add_subplot(gs[0, 2])    # Intensity profile
    ax_11    = fig.add_subplot(gs[1, 2])    # 1:1 scatter

    sa   = scan_data["scat_angles"]
    meas = scan_data.get("dolp_meas", scan_data.get("dolp_true"))

    # ── Panel 1: DoLP vs scattering angle ────────────────────────────────
    ax_main.plot(sa, model_dolps, color=STYLE["accent1"], lw=2.2,
                 label="Adams single-scatter model", zorder=3)
    ax_main.scatter(sa, meas, color=STYLE["accent2"], s=40, zorder=4,
                    label="AERONET measured (DoLP)", edgecolors="white", linewidths=0.4)
    if "dolp_true" in scan_data and "dolp_meas" in scan_data:
        ax_main.plot(sa, scan_data["dolp_true"], color=STYLE["accent1"],
                     lw=1, ls=":", alpha=0.4, label="True Rayleigh (no noise)")

    ax_main.set_xlabel("Scattering Angle Θ (degrees)")
    ax_main.set_ylabel("Degree of Linear Polarization")
    ax_main.set_title(scan_data.get("label", "Almucantar Scan"), fontsize=10)
    ax_main.set_ylim(-0.05, 1.05)
    ax_main.axhline(0, color=STYLE["grid"], lw=0.8)
    ax_main.axvline(90, color="#8b949e", lw=1, ls="--", alpha=0.5,
                    label="90° scattering (max polarization)")
    ax_main.grid(True)
    ax_main.legend(fontsize=8, loc="upper left")

    # Stat box
    stat_txt = (f"Bias = {stats['bias']:+.3f}\n"
                f"RMSE = {stats['rmse']:.3f}\n"
                f"MAE  = {stats['mae']:.3f}\n"
                f"r    = {stats['r']:.3f}   n={stats['n']}")
    ax_main.text(0.98, 0.97, stat_txt, transform=ax_main.transAxes,
                 fontsize=8, va="top", ha="right", family="monospace",
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#161b22",
                           edgecolor=STYLE["grid"], alpha=0.9))

    # ── Panel 2: Residuals ────────────────────────────────────────────────
    resid = meas - model_dolps
    colors = [STYLE["accent3"] if r >= 0 else STYLE["accent2"] for r in resid]
    ax_resid.bar(sa, resid, color=colors, alpha=0.8, width=3.5)
    ax_resid.axhline(0, color=STYLE["fg"], lw=1)
    ax_resid.axhline( 0.05, color=STYLE["grid"], lw=0.8, ls="--")
    ax_resid.axhline(-0.05, color=STYLE["grid"], lw=0.8, ls="--",
                     label="±0.05 tolerance band")
    ax_resid.set_xlabel("Scattering Angle Θ (degrees)")
    ax_resid.set_ylabel("Residual (meas – model)")
    ax_resid.set_title("Residuals", fontsize=10)
    ax_resid.grid(True, axis="y")
    ax_resid.legend(fontsize=8)

    # ── Panel 3: Intensity profile ────────────────────────────────────────
    ref_I = max(model_ints) if max(model_ints) > 0 else 1.0
    norm_model = np.array(model_ints) / ref_I
    ax_int.plot(sa, norm_model, color=STYLE["accent1"], lw=2, label="Model (normalized)")
    if "intensities" in scan_data:
        ref_m = max(scan_data["intensities"])
        norm_meas_I = np.array(scan_data["intensities"]) / (ref_m if ref_m > 0 else 1.0)
        ax_int.plot(sa, norm_meas_I, color=STYLE["accent2"], lw=1.5,
                    ls="--", label="Measured (normalized)")
    ax_int.set_xlabel("Scattering Angle Θ (degrees)")
    ax_int.set_ylabel("Relative Intensity (norm. to peak)")
    ax_int.set_title("Intensity Profile", fontsize=10)
    ax_int.grid(True)
    ax_int.legend(fontsize=8)

    # ── Panel 4: 1:1 scatter ──────────────────────────────────────────────
    # Color points by scattering angle
    cmap = plt.cm.plasma
    norm = Normalize(vmin=sa.min(), vmax=sa.max())
    sc = ax_11.scatter(model_dolps, meas, c=sa, cmap=cmap, norm=norm,
                       s=45, edgecolors="white", linewidths=0.4, zorder=3)
    lims = [0, 1.05]
    ax_11.plot(lims, lims, color="#8b949e", lw=1, ls="--", label="1:1 line")
    ax_11.set_xlim(lims); ax_11.set_ylim(lims)
    ax_11.set_xlabel("Model DoLP")
    ax_11.set_ylabel("Measured DoLP")
    ax_11.set_title("Model vs. Measured (1:1)", fontsize=10)
    ax_11.grid(True)
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax_11,
                        fraction=0.046, pad=0.04)
    cbar.set_label("Scattering Angle (°)", fontsize=8)
    cbar.ax.yaxis.set_tick_params(color=STYLE["fg"])

    if save:
        fname = "aeronet_comparison.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight",
                    facecolor=STYLE["bg"])
        print(f"  Saved plot to {fname}")
    else:
        plt.show()

    return fig


def plot_sky_map(theta0_deg, tau_max, save=False):
    """
    Bonus: full-sky DoLP map (fish-eye projection) from the Adams model.
    This is the analogue of Figure 9 in the tutorial.
    """
    setup_style()
    N = 100
    theta_arr = np.linspace(0, 89, N)
    phi_arr   = np.linspace(0, 360, N)
    TH, PH    = np.meshgrid(theta_arr, phi_arr)
    DOLP      = np.zeros_like(TH)

    for i in range(N):
        for j in range(N):
            DOLP[i, j] = model_dolp(theta0_deg, TH[i, j], PH[i, j], tau_max)

    # Convert to cartesian for fish-eye (r = sin(theta))
    R  = np.sin(np.radians(TH))
    X  = R * np.sin(np.radians(PH))
    Y  = R * np.cos(np.radians(PH))

    fig, ax = plt.subplots(figsize=(7, 7), facecolor=STYLE["bg"])
    ax.set_facecolor(STYLE["bg"])
    pcm = ax.pcolormesh(X, Y, DOLP, cmap="plasma", shading="auto",
                        vmin=0, vmax=1)
    # Mark the sun
    sx = math.sin(math.radians(theta0_deg)) * math.sin(0)
    sy = math.sin(math.radians(theta0_deg)) * math.cos(0)
    ax.plot(sx, sy, "*", color="yellow", markersize=18, zorder=5, label="Sun")
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    cbar = fig.colorbar(pcm, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Degree of Linear Polarization", color=STYLE["fg"], fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=STYLE["fg"])
    ax.set_title(
        f"Adams Model: Full-Sky DoLP  (θ₀={theta0_deg}°, τ={tau_max})",
        color=STYLE["fg"], fontsize=12, pad=12
    )
    ax.legend(loc="lower right", fontsize=9,
              facecolor="#161b22", edgecolor=STYLE["grid"])

    if save:
        fname = "sky_dolp_map.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight", facecolor=STYLE["bg"])
        print(f"  Saved sky map to {fname}")
    else:
        plt.show()
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 7.  CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            Compare the Adams single-scatter sky model to AERONET data.

            Examples
            --------
            # Demo (no network):
            python aeronet_comparison.py --demo

            # Real data from Mauna Loa:
            python aeronet_comparison.py --station Mauna_Loa --date 2019-03-15

            # Save plots:
            python aeronet_comparison.py --demo --save
        """),
    )
    parser.add_argument("--demo",    action="store_true",
                        help="Run with synthetic Rayleigh data (no network needed)")
    parser.add_argument("--station", default="Mauna_Loa",
                        help="AERONET station name (default: Mauna_Loa)")
    parser.add_argument("--date",    default=None,
                        help="Single date YYYY-MM-DD (sets a 3-day window)")
    parser.add_argument("--start",   default=None, help="Start date YYYY-MM-DD")
    parser.add_argument("--end",     default=None, help="End date YYYY-MM-DD")
    parser.add_argument("--theta0",  type=float, default=34.0,
                        help="Solar zenith angle for demo (default: 34°)")
    parser.add_argument("--tau",     type=float, default=0.08,
                        help="Optical depth for demo (default: 0.08)")
    parser.add_argument("--save",    action="store_true",
                        help="Save plots to PNG instead of displaying")
    parser.add_argument("--skymap",  action="store_true",
                        help="Also generate a full-sky DoLP map")
    args = parser.parse_args()

    print("\n── Adams Sky Model × AERONET Comparison ─────────────────────────")

    if args.demo:
        print(f"  Running DEMO mode  (θ₀={args.theta0}°, τ={args.tau})")
        scan = make_demo_scan(theta0_deg=args.theta0, tau_max=args.tau)
        meas = scan["dolp_meas"]

    else:
        # Determine date range
        if args.date:
            sd = args.date
            ed = (datetime.strptime(args.date, "%Y-%m-%d") + timedelta(days=3)
                  ).strftime("%Y-%m-%d")
        elif args.start and args.end:
            sd, ed = args.start, args.end
        else:
            parser.error("Provide --demo, --date, or --start and --end")

        print(f"  Downloading AERONET almucantar data for {args.station}...")
        df = download_aeronet_almucantar(args.station, sd, ed, level=15)

        if df.empty:
            print("  No data returned. Try --demo or a different date/station.")
            sys.exit(1)

        # Use the first clean scan row
        row = df.iloc[0]
        parsed = parse_almucantar_row(row, df.columns.tolist())

        theta0  = parsed.get("theta0", args.theta0)
        aod_500 = parsed.get("aod_500", 0.05)
        tau_max = rayleigh_tau_from_aod(aod_500, wavelength_nm=550)

        scat_angles = np.array(parsed.get("scat_angles",
                                          np.linspace(10, 170, 20)))
        dolp_data   = parsed.get("dolp_440",
                      parsed.get("dolp_675", [None]*len(scat_angles)))

        # Filter out NaN / bad values
        valid = [(sa, d) for sa, d in zip(scat_angles, dolp_data)
                 if d is not None and not math.isnan(float(d)) and float(d) >= 0]
        if not valid:
            print("  WARNING: No valid polarization values found; "
                  "falling back to demo data.")
            scan = make_demo_scan(theta0_deg=theta0, tau_max=tau_max)
            meas = scan["dolp_meas"]
        else:
            scat_angles = np.array([v[0] for v in valid])
            meas        = np.array([float(v[1]) for v in valid])
            scan = {
                "theta0":      theta0,
                "tau_max":     tau_max,
                "scat_angles": scat_angles,
                "label":       (f"AERONET {args.station}  |  "
                                f"θ₀={theta0:.1f}°  AOD₅₀₀={aod_500:.3f}  "
                                f"τ_eff={tau_max:.3f}"),
            }

    # Run model
    theta0_use = scan["theta0"]
    tau_use    = scan["tau_max"]
    scat_use   = scan["scat_angles"]
    meas_use   = scan.get("dolp_meas", meas)

    print(f"  Running Adams model (θ₀={theta0_use}°, τ={tau_use:.3f}) "
          f"for {len(scat_use)} scattering angles...")
    model_dolps, model_ints = run_model_comparison(theta0_use, tau_use, scat_use)

    # Statistics
    stats = compute_statistics(meas_use, model_dolps)
    print(f"\n  ── Comparison Statistics (DoLP) ──────────────────────────────")
    print(f"     N points : {stats['n']}")
    print(f"     Bias     : {stats['bias']:+.4f}  (meas – model)")
    print(f"     RMSE     : {stats['rmse']:.4f}")
    print(f"     MAE      : {stats['mae']:.4f}")
    print(f"     Pearson r: {stats['r']:.4f}")

    if stats["rmse"] < 0.05:
        verdict = "EXCELLENT – within single-scatter Rayleigh noise floor"
    elif stats["rmse"] < 0.10:
        verdict = "GOOD – consistent with clean-sky single-scatter model"
    elif stats["rmse"] < 0.20:
        verdict = "FAIR – aerosol or multiple-scatter effects likely present"
    else:
        verdict = "POOR – check geometry, optical depth, or model correctness"
    print(f"     Verdict  : {verdict}\n")

    # Plots
    print("  Generating comparison plots...")
    plot_comparison(scan, model_dolps, model_ints, stats, save=args.save)

    if args.skymap:
        print("  Generating full-sky DoLP map...")
        plot_sky_map(theta0_use, tau_use, save=args.save)

    print("  Done.\n")


if __name__ == "__main__":
    main()
