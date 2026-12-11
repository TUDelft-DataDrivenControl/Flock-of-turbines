# Copyright (C) <2024>, M Becker (TUDelft), M Lejeune (UCLouvain)

# List of the contributors to the development of OFF: see LICENSE file.
# Description and complete License: see LICENSE file.

# This program (OFF) is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program (see COPYING file).  If not, see <https://www.gnu.org/licenses/>.

"""
Self-contained dynamic (phase-resolved) Helix wake model (T. Dammann, TU Delft).

Ported from the standalone helix_model.py of the dynamic-model study; the model
math is unchanged and the calibration is shipped as helix_master_model.json
next to this module. The OFF coupling lives in off.wake_model.HelixDynamicWake.

Model chain (all lengths in rotor diameters D, velocities in U_inf):

  1. Meta level   : SW coefficients as functions of helix amplitude beta [deg]
                    (St-independence of the shape parameters is validated in
                    the calibration; St only sets rotation rate & pitch).
  2. SW level     : sigma(k), r0(k), gamma(k), r_core(k), r_h(k)
                    analytic streamwise functions (fitted on ALL k-planes).
  3. Field level  : double-Gaussian ring profile (radius r0, thickness
                    sigma; reduces to a single Gaussian at r0=0) + Lamb-Oseen
                    CVP, momentum-conserving amplitude F(sigma, r0) with
                    C_T_eff = C_T * helix_ct_loss(beta).

Dynamics:
  phase at plane k and nondim time t~ = t * U_inf / D (integrated from the
  rotor plane; phi(0, t) is the actuation phase):
      phi(k, t) = phi0 + omega*t - kx*k - c_lag*(1 - exp(-k/k_lag))
      omega     = 2*pi*St          [rad per t~]
      kx        = 2*pi*St / U_c    [rad/D],  U_c = U_c(beta) ~ 0.86 U_inf
      c_lag,k_lag : near-wake phase lag (slower initial convection)

Calibrated for beta in [1, 5] deg, St in [0.25, 0.30], k in [3, 10] D;
outside this range the analytic forms extrapolate smoothly.

Usage:
    from off.helix_dynamic import HelixWakeModel
    m = HelixWakeModel(beta=3.0, St=0.28)         # loads helix_master_model.json
    u = m.field(Y, Z, k=5.0, phase=0.0)           # deficit on a yz grid
    yc, zc = m.centerline(k_array, phase=0.0)     # helix spiral
"""

import json
import math
import os
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MASTER_JSON = os.path.join(_HERE, 'helix_master_model.json')

C_T = 0.87          # baseline thrust coefficient (no helix actuation)
D_V_FIXED = 0.05   # fixed CVP vortex half-separation [D]
N_SUB_CVP = 1      # substeps of the CVP displacement map (must match
                   # the calibration fit)


def helix_ct_loss(amp):
    """
    Helix Ct loss function according to LAR Robust third-order polynomial fit.
    Returns the relative C_T at helix amplitude `amp` [deg] (=1 at amp=0).
    Must match the calibration fit (identical to off.pywake_helix.helix_ct_loss).
    """
    p1 = -0.0004731
    p2 = 0.0009575
    p3 = -0.003233
    p4 = 1
    return p1 * amp**3 + p2 * amp**2 + p3 * amp + p4


# ══════════════════════════════════════════════════════════════════════════════
# Level 3: field model  -- MUST MATCH the calibration fit
# ══════════════════════════════════════════════════════════════════════════════

def compute_F(sigma, ct=C_T):
    """Momentum-based peak deficit for a single Gaussian wake: the r0 = 0
    limit of the Qian & Ishihara (2025) Eq. (8) expansion (M = 2 sigma^2,
    N = sigma^2)."""
    s2 = np.asarray(sigma, dtype=float)**2
    M = 2.0 * s2
    N = s2
    return (ct / (8.0 * M)
            + N * ct**2 / (64.0 * M**3)
            + N**2 * ct**3 / (128.0 * M**5))


def dg_profile(r, sigma, r0):
    """Double-Gaussian ring profile: symmetric Gaussian pair in the radial
    coordinate.  r0 = 0 -> exp(-r^2 / 2 sigma^2) exactly."""
    return 0.5 * (np.exp(-(r - r0)**2 / (2 * sigma**2))
                  + np.exp(-(r + r0)**2 / (2 * sigma**2)))


def dg_F(sigma, r0, ct=C_T):
    """Momentum-based amplitude for the double-Gaussian profile: Qian &
    Ishihara (2025, Appl. Energy 391:125859) Eq. (8), third-order expansion
    of the momentum root with analytic DG integrals (their Eqs. 6-7).
    Note: peak deficit = F * max(g) < F for r0 > 0."""
    s  = float(sigma)
    s2 = s * s
    M = (2.0 * s2 * math.exp(-r0**2 / (2.0 * s2))
         + math.sqrt(2.0 * math.pi) * r0 * s * math.erf(r0 / (math.sqrt(2.0) * s)))
    N = (s2 * math.exp(-r0**2 / s2)
         + 0.5 * math.sqrt(math.pi) * r0 * s * math.erf(r0 / s))
    return float(ct / (8.0 * M)
                 + N * ct**2 / (64.0 * M**3)
                 + N**2 * ct**3 / (128.0 * M**5))


def _vortex_lamb_oseen(y, z, yv, zv, g, rc):
    """Lamb-Oseen: v_theta = Gamma/(2 pi r) * [1 - exp(-r^2/r_c^2)]"""
    dy, dz = y - yv, z - zv
    rsq = dy**2 + dz**2 + 1e-16
    r   = np.sqrt(rsq)
    vt  = g / (2 * np.pi * r) * (1 - np.exp(-rsq / rc**2))
    return -vt * dz / r, vt * dy / r


def model_field(Y, Z, p):
    """DG (ring) + CVP deficit on a yz grid.

    p : dict with sigma, r0, gamma, r_core, r_h, phi_h, F
    """
    sigma  = float(p['sigma'])
    r0     = float(p.get('r0', 0.0))
    gamma  = float(p['gamma'])
    r_core = float(p['r_core'])
    r_h    = float(p['r_h'])
    phi_h  = float(p['phi_h'])
    F      = float(p['F'])

    yc, zc = r_h * np.cos(phi_h), r_h * np.sin(phi_h)
    yp, zp = Y - yc, Z - zc

    pv = phi_h                  # CVP axis aligned with displacement
    y1 = D_V_FIXED * np.cos(pv + np.pi / 2)
    z1 = D_V_FIXED * np.sin(pv + np.pi / 2)
    y2 = D_V_FIXED * np.cos(pv - np.pi / 2)
    z2 = D_V_FIXED * np.sin(pv - np.pi / 2)

    # streamline-integrated (area-preserving) displacement map; must match
    # the calibration fit
    ye = np.asarray(yp, dtype=float).copy()
    ze = np.asarray(zp, dtype=float).copy()
    for _ in range(N_SUB_CVP):
        vy1, vz1 = _vortex_lamb_oseen(ye, ze, y1, z1,  gamma, r_core)
        vy2, vz2 = _vortex_lamb_oseen(ye, ze, y2, z2, -gamma, r_core)
        ye = ye - (vy1 + vy2) / N_SUB_CVP
        ze = ze - (vz1 + vz2) / N_SUB_CVP
    r_eff = np.sqrt(ye**2 + ze**2)

    return np.maximum(F, 0.0) * dg_profile(r_eff, sigma, r0)

# ══════════════════════════════════════════════════════════════════════════════
# Level 2: streamwise functions  (identical forms to the calibration fit)
# ══════════════════════════════════════════════════════════════════════════════

SIGMA_A0 = 0.080       # growth-law offset [D]      -- must match SIGMA_A0,
SIGMA_C0 = 0.30        # growth-law transition      -- SIGMA_C0 and
SIGMA_SHOULDER = 0.70  # near-wake bump width [D]   -- SIGMA_SHOULDER in
                       # the calibration fit


def sw_sigma(k, b, e):
    """sigma(k) = a0 + b*k/sqrt(1+c0*k) + e*exp(-(k/ks)^2)  -- wake-width
    growth law (linear near the rotor, square-root far downstream) plus a
    narrow near-wake bump for the rotor-plane shear layer (must match the
    calibration fit)"""
    kk = np.maximum(np.asarray(k, dtype=float), 0.0)
    return (SIGMA_A0
            + b * kk / np.sqrt(1.0 + SIGMA_C0 * kk)
            + e * np.exp(-(kk / SIGMA_SHOULDER)**2))

R0_A0 = 0.12       # growth-law offset [D]        -- must match R0_A0,
R0_C0 = 0.22       # growth-law transition        -- R0_C0 and
R0_SHOULDER = 2.0  # near-wake bump width [D]     -- R0_SHOULDER in
                   # the calibration fit


def sw_r0(k, b, e):
    """r0(k) = a0 + b*k/sqrt(1+c0*k) + e*exp(-(k/ks)^2)  -- the same growth law
    + near-wake bump used for sigma(k), applied to the ring radius (must match
    the calibration fit)"""
    k = np.maximum(np.asarray(k, dtype=float), 0.0)
    return (R0_A0
            + b * k / np.sqrt(1.0 + R0_C0 * k)
            + e * np.exp(-(k / R0_SHOULDER)**2))

def sw_gamma(k, L, a, k0):
    """gamma(k) = L * (s(k) - s(0)) / (1 - s(0)),  s(k) = 1/(1+exp(-a(k-k0)))
    -- increasing sigmoid anchored at gamma(0) = 0, gamma(inf) = L (must match
    the calibration fit)"""
    k = np.asarray(k, dtype=float)
    s = 1.0 / (1.0 + np.exp(-a * (k - k0)))
    s0 = 1.0 / (1.0 + np.exp(a * k0))
    return L * (s - s0) / (1.0 - s0)

def sw_rcore(k, a):
    """r_core(k) = a  -- CONSTANT CVP core radius (pinned; must match the
    calibration fit)"""
    return a + 0.0 * np.asarray(k, dtype=float)

def sw_rh(k, a, c):
    """r_h(k) = c + a*k  -- helix spiral radius: linear growth from a finite
    rotor-plane offset (must match the calibration fit)"""
    return c + a * np.maximum(np.asarray(k, dtype=float), 0.0)

# name -> (coefficient names, function)
SW_FORMS = {
    'sigma':  (['b', 'e'],           sw_sigma),
    'r0':     (['b', 'e'],           sw_r0),
    'gamma':  (['L', 'a', 'k0'],     sw_gamma),
    'r_core': (['a'],                sw_rcore),
    'r_h':    (['a', 'c'],           sw_rh),
}

# ══════════════════════════════════════════════════════════════════════════════
# Level 1: meta functions of amplitude beta [deg]
# ══════════════════════════════════════════════════════════════════════════════

def meta_linear(beta, c0, c1):
    """c(beta) = c0 + c1*beta"""
    return c0 + c1 * beta

def meta_power(beta, c0, c1):
    """c(beta) = c0 * beta^c1"""
    return c0 * np.power(np.maximum(beta, 1e-9), c1)

def meta_anchored_power(beta, base, c1, c2):
    """c(beta) = base + c1*beta^c2  -- baseline (A=0) value plus a Helix
    contribution that vanishes at beta=0 (cf. Dammann et al. 2026, Eq. 6).
    Defaults exactly to the baseline coefficient at A=0 and rises smoothly."""
    beta = np.asarray(beta, dtype=float)
    return base + c1 * np.power(np.maximum(beta, 0.0), c2)

META_FUNCS = {'linear': meta_linear, 'power': meta_power,
              'anchored_power': meta_anchored_power}

# Amplitude (deg) below which a turbine counts as "not actuating". Since the
# baseline-anchored calibration (00_baseline case) the model reproduces the
# unactuated wake natively at beta=0 - the CVP strength vanishes and the spiral
# radius is negligible - so this is only used for bookkeeping (e.g. deciding
# whether to draw a helix wake boundary), not to modify the model.
HELIX_AMP_EPS = 1e-3


# ══════════════════════════════════════════════════════════════════════════════
# Vectorized evaluators (used by the OFF couplings; beta may be an array so that
# a whole wind farm with per-turbine amplitudes is evaluated in one call)
# ══════════════════════════════════════════════════════════════════════════════

def dg_F_vec(sigma, r0, ct):
    """Vectorized double-Gaussian momentum amplitude F(sigma, r0, ct); elementwise
    equivalent of dg_F (math.erf -> scipy erf). All arguments broadcast."""
    from scipy.special import erf as _erf
    s = np.asarray(sigma, dtype=float)
    r0 = np.asarray(r0, dtype=float)
    s2 = s * s
    M = (2.0 * s2 * np.exp(-r0**2 / (2.0 * s2))
         + np.sqrt(2.0 * np.pi) * r0 * s * _erf(r0 / (np.sqrt(2.0) * s)))
    N = (s2 * np.exp(-r0**2 / s2)
         + 0.5 * np.sqrt(np.pi) * r0 * s * _erf(r0 / s))
    return (ct / (8.0 * M)
            + N * ct**2 / (64.0 * M**3)
            + N**2 * ct**3 / (128.0 * M**5))


def eval_sw_coeffs(master, beta):
    """Streamwise-function coefficients evaluated at amplitude(s) beta.

    Parameters
    ----------
    master : dict
        Loaded master-model calibration
    beta : float or np.ndarray
        Helix amplitude(s) [deg]

    Returns
    -------
    dict : parameter name -> list of coefficient arrays (each shaped like beta),
    ready to feed into the sw_* functions.
    """
    out = {}
    for pn, entry in master['meta'].items():
        cnames, _ = SW_FORMS[pn]
        out[pn] = [META_FUNCS[entry[cn]['fit']](beta, *entry[cn]['popt'])
                   for cn in cnames]
    return out


def eval_phase_consts(master, beta, St):
    """Phase-model constants at amplitude(s) beta and Strouhal number St.

    Returns (kx, omega, c_lag, k_lag), each broadcasting with beta, for the
    phase law phi(k, t~) = phi0 + omega*t~ - kx*k - c_lag*(1 - exp(-k/k_lag)).
    """
    uc = master['phase']['U_c']
    U_c = META_FUNCS[uc['fit']](beta, *uc['popt'])
    kx = 2.0 * np.pi * St / U_c
    omega = 2.0 * np.pi * St
    lag = master['phase'].get('lag_tau')
    if lag is None:
        c_lag = np.zeros_like(np.asarray(beta, dtype=float))
    else:
        c_lag = St * META_FUNCS[lag['fit']](beta, *lag['popt'])
    return kx, omega, c_lag, 2.0


# ══════════════════════════════════════════════════════════════════════════════
# Model class
# ══════════════════════════════════════════════════════════════════════════════

class HelixWakeModel:
    """Dynamic Helix wake model parameterised by (beta, St).

    Parameters
    ----------
    beta : float
        Helix pitch/yaw actuation amplitude in degrees (calibrated 1-5).
    St : float
        Actuation Strouhal number f_e * D / U_inf (calibrated 0.25-0.30).
    phi0 : float
        Helix phase at the rotor plane at t=0 [rad] (actuation phase
        reference; purely a phase offset).
    master_json : str or dict
        Path to the master model json produced by the calibration, or the
        already-loaded master dict (avoids re-reading the file when many
        model instances are created).
    """

    def __init__(self, beta, St, phi0=0.0, master_json=DEFAULT_MASTER_JSON):
        self.beta = float(beta)
        self.St   = float(St)
        self.phi0 = float(phi0)

        if isinstance(master_json, dict):
            self.master = master_json
        else:
            with open(master_json) as f:
                self.master = json.load(f)

        # Evaluate all SW coefficients at this amplitude
        self.sw_popt = {}
        for pn, entry in self.master['meta'].items():
            cnames, _ = SW_FORMS[pn]
            self.sw_popt[pn] = [
                float(META_FUNCS[entry[cn]['fit']](self.beta, *entry[cn]['popt']))
                for cn in cnames
            ]

        # Amplitude-dependent effective thrust coefficient (helix Ct loss)
        self.ct = C_T * helix_ct_loss(self.beta)

        uc_meta   = self.master['phase']['U_c']
        self.U_c  = float(META_FUNCS[uc_meta['fit']](self.beta, *uc_meta['popt']))
        self.kx   = 2.0 * np.pi * self.St / self.U_c     # rad/D
        self.omega = 2.0 * np.pi * self.St               # rad per (t*U_inf/D)

        # near-wake phase lag (0 if absent for backward compatibility);
        # phase lag c = St * tau(beta): the time lag is St-independent.
        # Development length ku is a global constant (pinned at 2.0 D in
        # every case by the free fit).
        def _lag(name, default):
            e = self.master['phase'].get(name)
            if e is None:
                return default
            return float(META_FUNCS[e['fit']](self.beta, *e['popt']))
        self.c_lag = self.St * _lag('lag_tau', 0.0)
        self.k_lag = 2.0

    # ── parameter access ─────────────────────────────────────────────────────
    def sw_params(self, k):
        """All SW shape parameters at downstream position k [D]."""
        p = {pn: float(fn(k, *self.sw_popt[pn]))
             for pn, (_, fn) in SW_FORMS.items()}
        p['r0'] = max(p['r0'], 0.0)
        p['F']  = dg_F(p['sigma'], p['r0'], ct=self.ct)
        return p

    def phase_at(self, k, t=0.0, phase=None):
        """Helix phase angle at plane k (integrated from the rotor; at k=0
        this is exactly the actuation phase).  Give either nondim time t or
        a direct rotor phase (phase = omega*t)."""
        ph = self.omega * t if phase is None else phase
        k = np.asarray(k, dtype=float)
        return (self.phi0 + ph - self.kx * k
                - self.c_lag * (1.0 - np.exp(-k / self.k_lag)))

    # ── evaluation ───────────────────────────────────────────────────────────
    def params(self, k, t=0.0, phase=None):
        """Full parameter dict (incl. instantaneous phi_h) at plane k."""
        p = self.sw_params(k)
        p['phi_h'] = self.phase_at(k, t=t, phase=phase)
        return p

    def field(self, Y, Z, k, t=0.0, phase=None):
        """Velocity deficit u/U_inf on a yz grid at plane k, time t."""
        return model_field(Y, Z, self.params(k, t=t, phase=phase))

    def centerline(self, k, t=0.0, phase=None):
        """Wake centre (yc, zc) at plane(s) k. r_h(0)=0 anchors the spiral
        to the rotor centre."""
        k = np.asarray(k, dtype=float)
        rh = sw_rh(k, *self.sw_popt['r_h'])
        ph = self.phase_at(k, t=t, phase=phase)
        return rh * np.cos(ph), rh * np.sin(ph)

    def wake_boundary(self, k):
        """Overall double-Gaussian wake boundary radius (D) at plane(s) k,
        measured from the (instantaneous) helix centreline:
            r0(k) + 2*sqrt(2 ln 2)*sigma(k)
        where r_1/2 = sqrt(2 ln 2)*sigma is the Gaussian half-width of the
        outer, single-Gaussian tails of the ring profile. This is the
        definition used in the double-Gaussian wake literature (e.g. Qian &
        Ishihara-type models) for the overall wake edge, +/- (r0 + 2 r_1/2)."""
        k = np.asarray(k, dtype=float)
        r0 = np.maximum(sw_r0(k, *self.sw_popt['r0']), 0.0)
        sigma = sw_sigma(k, *self.sw_popt['sigma'])
        return r0 + 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma

    def field_line(self, y, k, z=0.0, t=0.0, phase=None):
        """Deficit along a lateral line (hub height by default) at plane k.
        Convenience for top-view sampling."""
        Y = np.asarray(y, dtype=float)
        Z = np.full_like(Y, z)
        return self.field(Y, Z, k, t=t, phase=phase)

    def mean_field(self, Y, Z, k, n_phase=24):
        """Phase-averaged (time-mean) deficit at plane k."""
        acc = np.zeros_like(np.asarray(Y), dtype=float)
        for ph in np.linspace(0, 2 * np.pi, n_phase, endpoint=False):
            acc += self.field(Y, Z, k, phase=ph)
        return acc / n_phase

    def __repr__(self):
        return (f"HelixWakeModel(beta={self.beta:g} deg, St={self.St:g}, "
                f"U_c={self.U_c:.3f} U_inf, lambda={2*np.pi/self.kx:.2f} D)")

    # ── vectorized evaluation (OFF coupling) ─────────────────────────────────
    def field_points(self, Y, Z, k, t=0.0, phase=None):
        """Velocity deficit u/U_inf at scattered points where every point has
        its own downstream distance k [D] (vectorized variant of field(),
        which evaluates a yz plane at a single k).

        Same math as sw_params/dg_F/model_field, evaluated elementwise;
        equivalence with field() is asserted in the OFF test suite.

        Parameters
        ----------
        Y, Z, k : array_like of identical shape
            Lateral / vertical / downstream position in the rotor frame [D]
        t : float
            Nondimensional time t * U_inf / D
        phase : float, optional
            Direct rotor phase (overrides t)

        Returns
        -------
        np.ndarray
            Velocity deficit u/U_inf, 0 for k <= 0 (upstream)
        """
        Y = np.asarray(Y, dtype=float)
        Z = np.asarray(Z, dtype=float)
        k = np.asarray(k, dtype=float)

        # evaluate the streamwise functions at a small positive floor for
        # upstream points; those are masked to 0 below (original k)
        k_safe = np.maximum(k, 1e-3)

        # SW shape parameters, elementwise in k (sw_* are numpy expressions)
        sigma  = sw_sigma(k_safe, *self.sw_popt['sigma'])
        r0     = np.maximum(sw_r0(k_safe, *self.sw_popt['r0']), 0.0)
        gam    = sw_gamma(k_safe, *self.sw_popt['gamma'])
        r_core = sw_rcore(k_safe, *self.sw_popt['r_core'])
        r_h    = sw_rh(k_safe, *self.sw_popt['r_h'])
        phi_h  = self.phase_at(k_safe, t=t, phase=phase)

        F = dg_F_vec(sigma, r0, self.ct)

        # model_field elementwise
        yc, zc = r_h * np.cos(phi_h), r_h * np.sin(phi_h)
        yp, zp = Y - yc, Z - zc

        y1 = D_V_FIXED * np.cos(phi_h + np.pi / 2)
        z1 = D_V_FIXED * np.sin(phi_h + np.pi / 2)
        y2 = D_V_FIXED * np.cos(phi_h - np.pi / 2)
        z2 = D_V_FIXED * np.sin(phi_h - np.pi / 2)

        ye = yp.copy()
        ze = zp.copy()
        for _ in range(N_SUB_CVP):
            vy1, vz1 = _vortex_lamb_oseen(ye, ze, y1, z1,  gam, r_core)
            vy2, vz2 = _vortex_lamb_oseen(ye, ze, y2, z2, -gam, r_core)
            ye = ye - (vy1 + vy2) / N_SUB_CVP
            ze = ze - (vz1 + vz2) / N_SUB_CVP
        r_eff = np.sqrt(ye**2 + ze**2)

        deficit = np.maximum(F, 0.0) * dg_profile(r_eff, sigma, r0)
        return np.where(k > 0.0, deficit, 0.0)
