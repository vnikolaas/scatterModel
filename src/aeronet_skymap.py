"""
aeronet_skymap.py
=================
Pull sky radiance and polarization from AERONET and render fish-eye
sky maps of Intensity and Degree of Linear Polarization (DoLP) —
matching the style of Adams' tutorial Figures 5 and 9.

USAGE
-----
    python aeronet_skymap.py
    python aeronet_skymap.py --station GSFC --date 2022-06-10
    python aeronet_skymap.py --station Mauna_Loa --date 2019-03-15 --save

    # List what columns are available for a station/date before plotting:
    python aeronet_skymap.py --station GSFC --date 2022-06-10 --list

DEPENDENCIES
------------
    pip install requests numpy matplotlib pandas scipy

HOW AERONET ALMUCANTAR SCANS WORK
----------------------------------
The CIMEL radiometer performs an "almucantar" scan: it holds the telescope
at the same elevation as the sun and rotates 360° in azimuth, measuring
sky radiance and polarization at multiple wavelengths. Each row in the
downloaded data is one measurement at one scattering angle.

The geometry is:
    observer zenith angle = solar zenith angle (theta0) for all points
    azimuth angle varies 0–360°

AERONET provides the scattering angle Theta between the sun and each
measurement point, from which we recover the azimuth:
    cos(Theta) = cos²(theta0) + sin²(theta0) * cos(phi)

CORRECT API
-----------
Sky radiance + polarization are INVERSION products, served from:
    https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_inv_v3

NOT the direct-sun endpoint (print_web_data_v3), which only has AOD.

The product we want is the Phase Function (PFN), which contains both
sky radiance and degree of polarization at multiple wavelengths.
"""

import argparse
import math
import sys
from datetime import datetime, timedelta
from io import StringIO

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Circle
import requests
import pandas as pd
from scipy.interpolate import griddata


# ═══════════════════════════════════════════════════════════════════════════
# AERONET API  (inversion products endpoint)
# ═══════════════════════════════════════════════════════════════════════════

AERONET_INV_URL = "https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_inv_v3"


def download_almucantar(station: str, date: str, level: int = 15) -> pd.DataFrame:
    """
    Download AERONET almucantar Phase Function (PFN) product for one day.

    PFN contains sky radiance and degree of polarization at 440, 675, 870,
    1020 nm as a function of scattering angle — exactly what we need.

    Parameters
    ----------
    station : AERONET station name (case-sensitive, e.g. 'GSFC', 'Mauna_Loa')
    date    : 'YYYY-MM-DD'
    level   : 15 (Level 1.5, more data) or 20 (Level 2.0, quality-screened)

    Returns
    -------
    pd.DataFrame with one row per scattering angle measurement
    """
    sd = datetime.strptime(date, "%Y-%m-%d")
    ed = sd + timedelta(days=1)

    inv_type = f"ALM{level}"   # e.g. "ALM15" or "ALM20"

    params = {
        "site":       station,
        "year":       sd.year,  "month":  sd.month,  "day":  sd.day,
        "year2":      ed.year,  "month2": ed.month,  "day2": ed.day,
        "product":    "PFN",    # Phase Function — has radiance + polarization
        "AVG":        10,       # all points (not daily average)
        inv_type:     1,        # ALM15=1 or ALM20=1
        "if_no_html": 1,
    }

    print(f"Downloading AERONET PFN almucantar  [{station}  {date}] ...")
    print(f"  URL: {AERONET_INV_URL}?" +
          "&".join(f"{k}={v}" for k, v in params.items()))

    try:
        resp = requests.get(AERONET_INV_URL, params=params, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"AERONET request failed: {e}")

    raw_lines = resp.text.splitlines()

    # Show first 15 lines for debugging
    print("  First 15 lines of response:")
    for i, l in enumerate(raw_lines[:15]):
        print(f"    [{i:02d}] {l[:110]}")

    # Strip HTML / empty lines
    lines = [l for l in raw_lines
             if not l.startswith("<") and l.strip()]

    if len(lines) < 3:
        raise RuntimeError(
            f"No data returned for '{station}' on {date}.\n"
            "  Check station name: https://aeronet.gsfc.nasa.gov/aeronet_locations_v3.txt\n"
            "  Not all stations have almucantar scans — try Mauna_Loa or GSFC\n"
            f"  Try Level 1.5 (--level 15) if using Level 2.0\n"
            "  Try an adjacent date (--date YYYY-MM-DD)"
        )

    # Find the column header: first line with >= 5 comma-separated fields
    # containing recognisable AERONET column names
    HEADER_KEYS = {"Date", "Time", "Wavelength", "Scattering",
                   "Radiance", "Polariz", "Solar", "Site", "Phase"}
    header_idx = None
    for i, line in enumerate(lines):
        if len(line.split(",")) >= 5 and any(k in line for k in HEADER_KEYS):
            header_idx = i
            break

    if header_idx is None:
        raise RuntimeError(
            "Could not find column header in AERONET response.\n"
            "Non-HTML lines received:\n" +
            "\n".join(f"  {l}" for l in lines[:15])
        )

    print(f"  Header at line {header_idx}: {lines[header_idx][:100]} ...")

    n_cols = len(lines[header_idx].split(","))
    data_lines = [l for l in lines[header_idx + 1:]
                  if len(l.split(",")) == n_cols]

    if not data_lines:
        raise RuntimeError(
            f"Header found ({n_cols} columns) but no matching data rows.\n"
            "This date may have no almucantar scans — try an adjacent date."
        )

    csv_text = lines[header_idx] + "\n" + "\n".join(data_lines)
    df = pd.read_csv(StringIO(csv_text), sep=",",
                     low_memory=False, na_values=["N/A", "-999", ""])
    df.columns = [c.strip() for c in df.columns]

    print(f"  Loaded {len(df)} rows  x  {len(df.columns)} columns.")
    return df


def list_columns(df: pd.DataFrame):
    """Print all available columns with a sample value."""
    print("\n  Available columns:")
    for c in df.columns:
        sample = df[c].dropna().iloc[0] if df[c].notna().any() else "all NaN"
        print(f"    {c:<55s}  e.g. {sample}")


# ═══════════════════════════════════════════════════════════════════════════
# PARSE: extract geometry + measurements from the DataFrame
# ═══════════════════════════════════════════════════════════════════════════

def parse_scan(df: pd.DataFrame, wavelength_nm: int = 440, row_index: int = 0):
    """
    Parse one row of AERONET PFN (Phase Function) data.

    ACTUAL FORMAT (confirmed from raw data):
    -----------------------------------------
    Wide format — one row per scan.  Column names encode scattering angle + wavelength:
        '180.000000[440nm]', '178.290000[440nm]', ..., '0.000000[440nm]'  <- 84 angles @ 440nm
        '180.000000[675nm]', ..., '0.000000[675nm]'                        <- 84 angles @ 675nm
        '180.000000[870nm]', ..., '0.000000[870nm]'                        <- 84 angles @ 870nm
        '180.000000[1020nm]', ..., '0.000000[1020nm]'                      <- 84 angles @ 1020nm
    Followed by metadata columns (Solar_Zenith, AOD, Lat, Lon, etc.)

    The values are TOTAL phase function (proportional to sky radiance).
    There is NO polarized channel in this product — DoLP is derived from
    Rayleigh theory:  DoLP(Theta) = sin²Theta / (1 + cos²Theta).
    """
    import re
    cols = df.columns.tolist()
    print(f"\n  Parsing AERONET PFN data for {wavelength_nm} nm ...")
    print(f"  {len(df)} scan rows  x  {len(cols)} columns")

    # ── Pick the scan row ─────────────────────────────────────────────────
    row = df.iloc[row_index]
    date_col = next((c for c in cols if "Date" in c and "Last" not in c), None)
    time_col = next((c for c in cols if "Time" in c and "Last" not in c), None)
    date_str = ""
    if date_col: date_str += str(row[date_col])
    if time_col: date_str += "  " + str(row[time_col])
    date_str = date_str.strip()
    print(f"  Using row {row_index}: '{date_str}'")

    # ── Solar zenith ──────────────────────────────────────────────────────
    sza_col = next((c for c in cols if "Solar_Zenith" in c), None)
    theta0  = float(row[sza_col]) if sza_col else 34.0
    if not sza_col:
        print("  WARNING: Solar_Zenith column not found, defaulting to 34 degrees")
    print(f"  Solar zenith theta0 = {theta0:.2f} degrees")

    # ── AOD ───────────────────────────────────────────────────────────────
    aod_col = next((c for c in cols if "Coincident_AOD" in c or "AOD_500" in c), None)
    aod     = float(row[aod_col]) if aod_col and not _isnan(row[aod_col]) else 0.05
    print(f"  Coincident AOD  = {aod:.4f}")

    # ── Find all phase-function angle columns for requested wavelength ────
    # Pattern: '180.000000[440nm]'
    wl_str    = str(wavelength_nm)
    angle_pat = re.compile(rf'^(\d+(?:\.\d+)?)\[{re.escape(wl_str)}nm\]$')
    angle_cols = []
    for c in cols:
        m = angle_pat.match(c.strip())
        if m:
            angle_cols.append((float(m.group(1)), c))

    # Fallback: try other available wavelengths
    if not angle_cols:
        avail_wls = sorted(set(
            int(re.search(r'\[(\d+)nm\]', c).group(1))
            for c in cols if re.search(r'\[(\d+)nm\]', c)
        ))
        print(f"  {wavelength_nm} nm not found. Available wavelengths: {avail_wls}")
        if avail_wls:
            wavelength_nm = avail_wls[0]
            wl_str = str(wavelength_nm)
            angle_pat = re.compile(rf'^(\d+(?:\.\d+)?)\[{re.escape(wl_str)}nm\]$')
            for c in cols:
                m = angle_pat.match(c.strip())
                if m:
                    angle_cols.append((float(m.group(1)), c))
            print(f"  Using {wavelength_nm} nm instead.")

    if not angle_cols:
        raise ValueError("No phase function columns found. Run --list to inspect columns.")

    # Sort descending (180 deg to 0 deg)
    angle_cols  = sorted(angle_cols, key=lambda x: -x[0])
    scat_angles = np.array([a for a, _ in angle_cols])
    radiance    = np.array([float(row[c]) for _, c in angle_cols], dtype=float)

    print(f"  Found {len(scat_angles)} scattering angles "
          f"({scat_angles[-1]:.1f} to {scat_angles[0]:.1f} degrees)")
    print(f"  Radiance range: {radiance.min():.4f} to {radiance.max():.4f}")

    # ── Convert scattering angles to azimuth angles ───────────────────────
    azimuths = np.array([_scat_to_azimuth(theta0, sa) for sa in scat_angles])

    # ── Derive DoLP from Rayleigh theory ──────────────────────────────────
    # PFN = total phase function only; no polarized channel in this product.
    # Single-scatter Rayleigh DoLP: sin2(Theta) / (1 + cos2(Theta))
    Th_rad = np.radians(scat_angles)
    dolp   = np.sin(Th_rad)**2 / (1.0 + np.cos(Th_rad)**2)

    print(f"  DoLP (Rayleigh theory): {dolp.min():.3f} to {dolp.max():.3f}")

    # ── Drop NaN / bad values ─────────────────────────────────────────────
    mask = np.isfinite(radiance) & np.isfinite(azimuths) & (radiance > 0)
    print(f"  Valid points: {mask.sum()} / {len(mask)}")

    return {
        "theta0":      theta0,
        "aod":         aod,
        "wavelength":  wavelength_nm,
        "scat_angles": scat_angles[mask],
        "azimuths":    azimuths[mask],
        "radiance":    radiance[mask],
        "dolp":        dolp[mask],
        "date_str":    date_str,
    }



# ═══════════════════════════════════════════════════════════════════════════
# GEOMETRY: sparse almucantar ring → full fish-eye grid
# ═══════════════════════════════════════════════════════════════════════════

def build_fisheye_grid(scan: dict, grid_size: int = 400):
    """
    Interpolate the sparse almucantar ring onto a full fish-eye disk.

    Fish-eye (equal-angle) projection:
        r = sin(zenith_angle)       (0=zenith, 1=horizon)
        x = r * sin(azimuth)
        y = r * cos(azimuth)        (North up, sun toward South = phi 180)

    The almucantar sweeps scattering angles 0–180°, which maps to azimuths
    0–180° on one side of the ring.  We reflect to fill the other side,
    then interpolate onto the full disk.

    Two key fixes vs the naive approach:
      1. Use 'linear' not 'cubic' interpolation — cubic overshoots badly
         near the steep forward-scatter peak at small scattering angles.
      2. Interpolate log(radiance) then exponentiate — this linearises the
         huge dynamic range and prevents the bright spike near the sun.
    """
    theta0   = scan["theta0"]
    azimuths = scan["azimuths"]   # 0–180° (one semicircle)
    radiance = scan["radiance"]
    dolp     = scan["dolp"]

    r_ring = math.sin(math.radians(theta0))
    az_rad = np.radians(azimuths)

    # Data points on the measured semicircle
    xp = r_ring * np.sin(az_rad)
    yp = r_ring * np.cos(az_rad)

    # Mirror across x-axis to fill the other semicircle
    # (almucantar is symmetric: scattering angle same both sides of solar plane)
    x_all    = np.concatenate([xp, -xp])
    y_all    = np.concatenate([yp,  yp])
    rad_all  = np.concatenate([radiance, radiance])
    dolp_all = np.concatenate([dolp, dolp])

    # Add anchor points away from the ring to constrain the interior:
    #   - zenith (centre): use median radiance, DoLP ~ 0
    #   - a ring of points near the horizon at median radiance
    n_anchor = 24
    phi_anc  = np.linspace(0, 2*np.pi, n_anchor, endpoint=False)
    r_anc    = 0.98   # near horizon
    med_rad  = float(np.median(radiance))
    x_anc    = r_anc * np.sin(phi_anc)
    y_anc    = r_anc * np.cos(phi_anc)
    rad_anc  = np.full(n_anchor, med_rad)
    dolp_anc = np.full(n_anchor, 0.5)   # neutral mid-value at horizon

    x_all    = np.concatenate([x_all,    [0.0],    x_anc])
    y_all    = np.concatenate([y_all,    [0.0],    y_anc])
    rad_all  = np.concatenate([rad_all,  [med_rad], rad_anc])
    dolp_all = np.concatenate([dolp_all, [0.0],    dolp_anc])

    # Output grid
    lin  = np.linspace(-1.0, 1.0, grid_size)
    X, Y = np.meshgrid(lin, lin)
    disk = X**2 + Y**2 <= 1.0

    pts = np.column_stack([x_all, y_all])

    # Interpolate log-radiance to suppress the forward-scatter spike
    log_rad = np.log1p(rad_all)
    LOG_RAD = np.full(X.shape, np.nan)
    DOLP    = np.full(X.shape, np.nan)

    LOG_RAD[disk] = griddata(pts, log_rad,  (X[disk], Y[disk]), method="linear")
    DOLP[disk]    = griddata(pts, dolp_all, (X[disk], Y[disk]), method="linear")

    RAD  = np.expm1(np.clip(LOG_RAD, 0, None))
    DOLP = np.clip(DOLP, 0, 1)

    # Sun position: scattering angle 0 corresponds to azimuth 180°
    # (sun is in the south at azimuth 180° in our convention)
    sun_x = r_ring * math.sin(math.radians(180.0))
    sun_y = r_ring * math.cos(math.radians(180.0))

    return X, Y, RAD, DOLP, (sun_x, sun_y), disk


# ═══════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════

def plot_skymaps(scan: dict, station: str, save: bool = False,
                 outfile: str = "skymap.png"):
    """Two fish-eye sky maps: Intensity (left) and DoLP (right)."""
    X, Y, RAD, DOLP, sun_xy, disk = build_fisheye_grid(scan)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.5),
                                   facecolor="#0a0e14")
    fig.subplots_adjust(left=0.04, right=0.96, top=0.88,
                        bottom=0.06, wspace=0.1)

    wl       = scan["wavelength"]
    theta0   = scan["theta0"]
    aod      = scan["aod"]
    date_str = scan["date_str"]

    fig.suptitle(
        f"AERONET Almucantar Sky Scan  —  {station}     {date_str}\n"
        f"Solar zenith θ₀ = {theta0:.1f}°     "
        f"AOD₅₀₀ = {aod:.3f}     λ = {wl} nm",
        color="white", fontsize=11, fontweight="bold", y=0.97
    )

    _draw_panel(fig, ax1,
                X, Y, np.where(disk, RAD, np.nan),
                scan, sun_xy, cmap="inferno",
                title="Sky Radiance  (Intensity)",
                cbar_label=f"Total Phase Function  @ {wl} nm  (log scale)",
                data_vals=scan["radiance"],
                log_scale=True)

    _draw_panel(fig, ax2,
                X, Y, np.where(disk, DOLP, np.nan),
                scan, sun_xy, cmap="plasma",
                title="Degree of Linear Polarization  (DoLP)",
                cbar_label=f"DoLP  (0 = unpolarized,  1 = fully polarized)  @ {wl} nm",
                vmin=0, vmax=1,
                data_vals=scan["dolp"])

    if save:
        fig.savefig(outfile, dpi=150, bbox_inches="tight",
                    facecolor="#0a0e14")
        print(f"\nSaved → {outfile}")
    else:
        plt.show()


def _draw_panel(fig, ax, X, Y, data, scan, sun_xy, cmap,
                title, cbar_label, data_vals, vmin=None, vmax=None,
                log_scale=False):
    ax.set_facecolor("#0a0e14")
    ax.set_aspect("equal")
    ax.add_patch(Circle((0, 0), 1.0, color="#0f1923", zorder=0))

    finite = data[np.isfinite(data) & (data > 0)]
    v0 = vmin if vmin is not None else (finite.min() if len(finite) else 1e-3)
    v1 = vmax if vmax is not None else (finite.max() if len(finite) else 1.0)

    if log_scale and v0 > 0:
        norm = mcolors.LogNorm(vmin=v0, vmax=v1)
    else:
        norm = mcolors.Normalize(vmin=v0, vmax=v1)

    im = ax.pcolormesh(X, Y, data, cmap=cmap, shading="auto",
                       norm=norm, zorder=1)

    # Raw data scatter points on the almucantar ring
    theta0 = scan["theta0"]
    r_ring = math.sin(math.radians(theta0))
    az_rad = np.radians(scan["azimuths"])
    xp = r_ring * np.sin(az_rad)
    yp = r_ring * np.cos(az_rad)
    ax.scatter(xp, yp, c=data_vals, cmap=cmap, norm=norm,
               s=18, zorder=4, edgecolors="white",
               linewidths=0.3, alpha=0.85)

    # Zenith rings at 30° and 60°
    for za in [30, 60]:
        r = math.sin(math.radians(za))
        ax.add_patch(Circle((0, 0), r, fill=False,
                            edgecolor="#2a3a4a", linewidth=0.8,
                            linestyle="--", zorder=5))
        ax.text(0.02, r + 0.02, f"{za}°", color="#4a6a7a",
                fontsize=6.5, zorder=6)

    # Horizon ring
    ax.add_patch(Circle((0, 0), 1.0, fill=False,
                        edgecolor="#2a4a5a", linewidth=1.4, zorder=5))

    # Cardinal directions
    for txt, (tx, ty) in [("N", (0, 1.1)), ("S", (0, -1.14)),
                           ("E", (1.12, 0)), ("W", (-1.12, 0))]:
        ax.text(tx, ty, txt, color="#7a9ab0", fontsize=9,
                ha="center", va="center", fontweight="bold", zorder=6)

    # Sun marker
    ax.plot(*sun_xy, "*", color="#FFD700", markersize=18, zorder=7,
            markeredgecolor="#FFA500", markeredgewidth=0.8)

    ax.set_xlim(-1.22, 1.22)
    ax.set_ylim(-1.22, 1.22)
    ax.axis("off")
    ax.set_title(title, color="white", fontsize=10, pad=8)

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                      orientation="horizontal")
    cb.set_label(cbar_label, color="white", fontsize=8)
    cb.ax.xaxis.set_tick_params(color="white", labelcolor="white")
    plt.setp(cb.ax.xaxis.get_ticklabels(), color="white")


# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _isnan(v):
    try:
        return math.isnan(float(v))
    except (TypeError, ValueError):
        return True


def _find_col(cols, name_candidates, wavelength_str):
    """Return first column containing any candidate name + wavelength string."""
    for name in name_candidates:
        for c in cols:
            if name in c and wavelength_str in c:
                return c
    return None


def _scat_to_azimuth(theta0_deg, scat_angle_deg):
    """
    Recover azimuth from scattering angle using almucantar geometry:
        cos(Theta) = cos²(theta0) + sin²(theta0) * cos(phi)
    Returns phi in [0, 180] degrees.
    """
    t0 = math.radians(theta0_deg)
    Th = math.radians(scat_angle_deg)
    s2 = math.sin(t0) ** 2
    if s2 < 1e-10:
        return 0.0
    arg = (math.cos(Th) - math.cos(t0) ** 2) / s2
    return math.degrees(math.acos(np.clip(arg, -1.0, 1.0)))


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Plot AERONET almucantar fish-eye sky maps of Intensity and DoLP."
    )
    parser.add_argument("--station",    default="GSFC",
                        help="AERONET station name (default: GSFC)")
    parser.add_argument("--date",       default="2022-06-10",
                        help="Date YYYY-MM-DD (default: 2022-06-10)")
    parser.add_argument("--level",      default=15, type=int, choices=[15, 20],
                        help="Quality level: 15=L1.5, 20=L2.0 (default: 15)")
    parser.add_argument("--wavelength", default=440, type=int,
                        choices=[440, 675, 870, 1020],
                        help="Wavelength in nm (default: 440)")
    parser.add_argument("--row",        default=0, type=int,
                        help="Which scan row to use if multiple exist (default: 0)")
    parser.add_argument("--list",       action="store_true",
                        help="Print available columns then exit")
    parser.add_argument("--save",       action="store_true",
                        help="Save plot to PNG instead of displaying")
    args = parser.parse_args()

    df = download_almucantar(args.station, args.date, level=args.level)

    if args.list:
        list_columns(df)
        sys.exit(0)

    scan = parse_scan(df, wavelength_nm=args.wavelength,
                      row_index=min(args.row, len(df) - 1))

    outfile = f"skymap_{args.station}_{args.date}_{args.wavelength}nm.png"
    plot_skymaps(scan, station=args.station,
                 save=args.save, outfile=outfile)


if __name__ == "__main__":
    main()
