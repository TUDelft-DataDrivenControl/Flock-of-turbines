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
PyWake models for the Helix active wake mixing strategy (T. Dammann, TU Delft).

The helix strategy excites the wake with an individual-pitch-control signal of
amplitude ``helix_amp`` (deg), which increases wake recovery at the cost of a
small power/thrust penalty on the actuating turbine. This module provides all
PyWake components needed to simulate it:

- :func:`helix_power_loss` / :func:`helix_ct_loss`: power/thrust penalty fits
- :func:`make_helix_power_ct_function` / :func:`make_helix_wind_turbine`:
  build a ``WindTurbine`` whose power/Ct curves depend on ``helix_amp``
- :class:`DoubleGaussianHelixDeficit`: helix-aware double-Gaussian wake deficit
  (Qian & Ishihara 2018 base model, helix extension by T. Dammann)
- :class:`SuperGaussianHelixDeficit`: helix-aware super-Gaussian wake deficit
  (Blondel & Cathelain 2020 base model, amplitude-dependent coefficient fits)
- :class:`HelixTurbulenceModel`: helix-aware added-turbulence model
  (Frandsen/IEC 61400-1 base formulation with amplitude-dependent coefficients)
- :class:`PropagateDownwindHelix` / :class:`PropagateUpDownIterativeHelix` /
  :class:`All2AllIterativeHelix`: thin wind farm model wrappers kept for
  naming compatibility with earlier helix scripts

The turbine-dependent helix amplitude enters a simulation as a regular PyWake
input, e.g.::

    wfm = All2AllIterativeHelix(site, make_helix_wind_turbine(...),
                                wake_deficitModel=DoubleGaussianHelixDeficit(),
                                superpositionModel=LinearSum(),
                                deflectionModel=JimenezWakeDeflection(),
                                turbulenceModel=HelixTurbulenceModel(),
                                blockage_deficitModel=Rathmann(use_effective_ws=True))
    sim_res = wfm(x, y, wd=wd, ws=ws, yaw=yaw_ilk, tilt=tilt_ilk, helix_amp=amp_ilk)

PyWake (>= 2.6) automatically forwards the ``helix_amp`` argument as
``helix_amp_ilk`` to every model that declares it in its ``calc_deficit`` /
``calc_added_turbulence`` signature, and as ``helix_amp`` to the power/Ct
function. No modified wind farm models are required for the plumbing.
"""
import warnings

import numpy as np
from numpy import newaxis as na
from scipy.special import erf

from py_wake.deficit_models.deficit_model import DeficitModel, WakeDeficitModel
from py_wake.superposition_models import LinearSum, SqrMaxSum
from py_wake.turbulence_models.turbulence_model import TurbulenceModel
from py_wake.utils.gradients import cabs, gamma, hypot
from py_wake.wind_farm_models import All2AllIterative, PropagateDownwind, PropagateUpDownIterative
from py_wake.wind_farm_models.all2alliterative import FixedPointSolver
from py_wake.wind_turbines import WindTurbine
from py_wake.wind_turbines.power_ct_functions import PowerCtFunction

import logging
lg = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Power / thrust penalty of the actuating turbine
# ---------------------------------------------------------------------------

def helix_power_loss(amp):
    """Relative power of a helix-actuated turbine (LAR robust third-order fit).

    Parameters
    ----------
    amp : float or np.ndarray
        Helix (IPC) amplitude in deg

    Returns
    -------
    float or np.ndarray
        Power multiplier (1.0 at amp=0)
    """
    p1 = 0.000227
    p2 = -0.003156
    p3 = 0.000381
    p4 = 1
    return p1 * amp**3 + p2 * amp**2 + p3 * amp + p4


def helix_ct_loss(amp):
    """Relative thrust coefficient of a helix-actuated turbine (LAR robust third-order fit).

    Parameters
    ----------
    amp : float or np.ndarray
        Helix (IPC) amplitude in deg

    Returns
    -------
    float or np.ndarray
        Ct multiplier (1.0 at amp=0)
    """
    p1 = -0.0004731
    p2 = 0.0009575
    p3 = -0.003233
    p4 = 1
    return p1 * amp**3 + p2 * amp**2 + p3 * amp + p4


# Baseline IEA 22MW-class curves used by the original helix study
IEA22MW_WS = np.array([0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                       17, 18, 19, 20, 21, 22, 23, 24, 25], dtype=float)
IEA22MW_POWER_KW = np.array([0, 0, 466, 1103, 2158, 3722, 5878, 8657, 12110, 16910,
                             22000, 22000, 22000, 22000, 22000, 22000, 22000, 22000,
                             22000, 22000, 22000, 22000, 22000, 22000, 22000], dtype=float)
IEA22MW_CT = np.array([0, 0, 0.8234, 0.8298, 0.8459, 0.8646, 0.8767, 0.8866, 0.8861,
                       0.8099, 0.7569, 0.45, 0.34, 0.27, 0.24, 0.2, 0.17, 0.13, 0.10,
                       0.09, 0.075, 0.065, 0.06, 0.05, 0.046], dtype=float)


def make_helix_power_ct_function(ws_curve, power_curve, ct_curve):
    """Create a power/ct function(u, run_only, helix_amp) from baseline curves.

    The helix amplitude scales the whole baseline curve with the
    :func:`helix_power_loss` / :func:`helix_ct_loss` penalty fits.

    Parameters
    ----------
    ws_curve : array_like
        Wind speeds of the baseline curve (m/s)
    power_curve : array_like
        Baseline power at ws_curve. The unit is defined by the
        ``power_unit`` handed to :class:`PowerCtFunction`.
    ct_curve : array_like
        Baseline thrust coefficient at ws_curve

    Returns
    -------
    function
        function(u, run_only, helix_amp=0) as expected by PowerCtFunction
    """
    ws_curve = np.asarray(ws_curve, dtype=float)
    power_curve = np.asarray(power_curve, dtype=float)
    ct_curve = np.asarray(ct_curve, dtype=float)

    def helix_power_ct(u, run_only, helix_amp=0):
        u = np.asarray(u)
        if helix_amp is None:  # optional input not provided
            helix_amp = 0
        amp = np.broadcast_to(np.asarray(helix_amp, dtype=float), u.shape)

        # Outside the curve the power/ct is 0 (parked turbine)
        if run_only == 0:
            base = np.interp(u, ws_curve, power_curve, left=0, right=0)
            return base * helix_power_loss(amp)
        else:
            base = np.interp(u, ws_curve, ct_curve, left=0, right=0)
            return base * helix_ct_loss(amp)

    return helix_power_ct


# Backwards-compatible module-level function with the IEA 22MW baseline curves
helix_power_ct_function = make_helix_power_ct_function(IEA22MW_WS, IEA22MW_POWER_KW, IEA22MW_CT)


def make_helix_wind_turbine(name, diameter, hub_height, ws_curve, power_curve, ct_curve,
                            power_unit='kW'):
    """Create a PyWake WindTurbine whose power/Ct depend on the helix amplitude.

    ``helix_amp`` is registered as an optional input: without it the turbine
    behaves like its baseline curves.

    Parameters
    ----------
    name : str
        Turbine name
    diameter : float
        Rotor diameter (m)
    hub_height : float
        Hub height (m)
    ws_curve, power_curve, ct_curve : array_like
        Baseline curves, see :func:`make_helix_power_ct_function`
    power_unit : str
        Unit of power_curve ('W', 'kW', 'MW', 'GW')

    Returns
    -------
    py_wake.wind_turbines.WindTurbine
    """
    power_ct_function = PowerCtFunction(
        input_keys=['ws', 'helix_amp'],
        power_ct_func=make_helix_power_ct_function(ws_curve, power_curve, ct_curve),
        power_unit=power_unit,
        optional_inputs=['helix_amp'])
    return WindTurbine(name=name, diameter=diameter, hub_height=hub_height,
                       powerCtFunction=power_ct_function)


def IEA22MW_helix_turbine():
    """IEA 22MW-class reference turbine with helix-dependent power/Ct curves."""
    return make_helix_wind_turbine('IEA22MW_helix', diameter=284.0, hub_height=170.0,
                                   ws_curve=IEA22MW_WS, power_curve=IEA22MW_POWER_KW,
                                   ct_curve=IEA22MW_CT, power_unit='kW')


# ---------------------------------------------------------------------------
# Wake deficit models
# ---------------------------------------------------------------------------

class DoubleGaussianHelixDeficit(WakeDeficitModel):
    """Helix-aware double-Gaussian wake deficit model.

    Base model according to:
        Qian, G. & Ishihara, T. (2018). A new analytical wake model for a
        single wind turbine. Journal of Wind Engineering and Industrial
        Aerodynamics, 177, 263-273. https://doi.org/10.1016/j.jweia.2018.04.013

    Helix extensions (amplitude-dependent inner-Gaussian radius and wake
    width) based on work by T. Dammann (TU Delft).

    Requires a turbulence model in the wind farm model (uses TI_eff) and the
    ``helix_amp`` input in the wind farm model call.
    """

    def __init__(self, ctlim=0.999, use_effective_ws=True, use_effective_ti=True,
                 rotorAvgModel=None, groundModel=None,
                 a1=0.085, a2=0.57, a3=0.18,
                 b1=2.52, b2=0.53, b3=0.001,
                 c1=34.4, c2=1.25, c3=0.25,
                 k1=0.031, k2=0.71, k3=0.01,
                 eps1=0.19, eps2=-0.018, eps3=0.14,
                 psi1=0.004, psi2=0.7718, psi3=-0.4621,
                 omega1=-0.0435, omega2=0.1368, omega3=-0.0357,
                 xi1=1.1642, xi2=1.1588, xi3=-0.3913,
                 gamma1_1=0.0662, gamma1_2=0.0416, gamma1_3=-0.1834,
                 gamma2_1=2.874, gamma2_2=0.0456, gamma2_3=-0.1647):

        DeficitModel.__init__(self, rotorAvgModel=rotorAvgModel,
                              groundModel=groundModel,
                              use_effective_ws=use_effective_ws,
                              use_effective_ti=use_effective_ti)

        self._ctlim = ctlim
        self.a1, self.a2, self.a3 = a1, a2, a3
        self.b1, self.b2, self.b3 = b1, b2, b3
        self.c1, self.c2, self.c3 = c1, c2, c3
        self.k1, self.k2, self.k3 = k1, k2, k3
        self.eps1, self.eps2, self.eps3 = eps1, eps2, eps3
        self.psi1, self.psi2, self.psi3 = psi1, psi2, psi3
        self.omega1, self.omega2, self.omega3 = omega1, omega2, omega3
        self.xi1, self.xi2, self.xi3 = xi1, xi2, xi3
        self.gamma1_1, self.gamma1_2, self.gamma1_3 = gamma1_1, gamma1_2, gamma1_3
        self.gamma2_1, self.gamma2_2, self.gamma2_3 = gamma2_1, gamma2_2, gamma2_3

    def _calculate_params(self, ct_ilk, TI_eff_ilk, helix_amp_ilk):
        """Calculate intermediate model parameters based on operational conditions."""

        # The helix Ct penalty is already included in the wind turbine object
        ct_eff_ilk = ct_ilk

        # Baseline parameters (Qian & Ishihara 2018)
        a_param = self.a1 * ct_eff_ilk**self.a2 * TI_eff_ilk**self.a3
        b_param = self.b1 * ct_eff_ilk**self.b2 * TI_eff_ilk**self.b3
        c_param = self.c1 * ct_eff_ilk**self.c2 * TI_eff_ilk**self.c3

        # Helix-specific modifications
        helix_a = self.psi1 * helix_amp_ilk**self.psi2 * TI_eff_ilk**self.psi3
        helix_b = self.omega1 * helix_amp_ilk**self.omega2 * TI_eff_ilk**self.omega3
        helix_c = self.xi1 * helix_amp_ilk**self.xi2 * TI_eff_ilk**self.xi3
        gamma1 = self.gamma1_1 * helix_amp_ilk**self.gamma1_2 * TI_eff_ilk**self.gamma1_3
        gamma2 = self.gamma2_1 * helix_amp_ilk**self.gamma2_2 * TI_eff_ilk**self.gamma2_3

        # Add helix contribution only if helix is active
        is_helix_active = helix_amp_ilk > 0
        a_param = np.where(is_helix_active, a_param + helix_a, a_param)
        b_param = np.where(is_helix_active, b_param + helix_b, b_param)
        c_param = np.where(is_helix_active, c_param + helix_c, c_param)

        k_star_coeff = self.k1 * ct_eff_ilk**self.k2 * TI_eff_ilk**self.k3
        epsilon_coeff = self.eps1 * ct_eff_ilk**self.eps2 * TI_eff_ilk**self.eps3

        return a_param, b_param, c_param, k_star_coeff, epsilon_coeff, gamma1, gamma2, ct_eff_ilk

    def get_rmin(self, dw_ijlk, D_src_il, a_param_ilk, b_param_ilk, c_param_ilk):
        """Characteristic radius of the inner Gaussian profile (m)."""
        x_over_D = np.maximum(0, dw_ijlk / D_src_il[:, na, :, na])

        a_param = a_param_ilk[:, na, :, :]
        b_param = b_param_ilk[:, na, :, :]
        c_param = c_param_ilk[:, na, :, :]

        term1 = a_param * x_over_D
        factor_term2_base = 1 + c_param * x_over_D
        term2 = b_param * (factor_term2_base)**-0.5
        r_min_over_R = term1 + term2

        # Near wake correction
        cond = (x_over_D < .6)
        r_min_over_R = np.where(cond, np.minimum(0.75, r_min_over_R), r_min_over_R)

        return r_min_over_R * (D_src_il[:, na, :, na] / 2.0)

    def get_sigma(self, dw_ijlk, D_src_il, k_star_ilk, eps_ilk, gamma1_ilk, gamma2_ilk,
                  helix_amp_ilk):
        """Wake width sigma (m), blending the linear baseline growth with the
        logarithmic helix growth."""
        x_over_D = np.maximum(0, dw_ijlk / D_src_il[:, na, :, na])

        k_star = k_star_ilk[:, na, :, :]
        eps = eps_ilk[:, na, :, :]
        gamma1 = gamma1_ilk[:, na, :, :]
        gamma2 = gamma2_ilk[:, na, :, :]
        amp = helix_amp_ilk[:, na, :, :]

        sigma_D_linear = k_star * x_over_D + eps

        # Helix contribution
        log_func = gamma1 * np.log(x_over_D + 1)

        alpha = amp / (np.maximum(amp, 1e-9) + np.maximum(gamma2, 1e-9))
        alpha = np.round(alpha, 5)  # step function behavior
        sigma_over_D = (1 - alpha) * sigma_D_linear + alpha * log_func + eps

        return sigma_over_D * D_src_il[:, na, :, na]

    def _get_M_and_N(self, r_min_ijlk, sigma_ijlk):
        """Intermediate terms M and N of the double-Gaussian deficit."""
        sigma_sq = sigma_ijlk**2
        r_min_sq = r_min_ijlk**2

        # Avoid division by zero at the rotor plane
        sigma_safe = np.where(sigma_ijlk == 0, 1e-9, sigma_ijlk)
        sigma_sq_safe = sigma_safe**2

        exp_term_M = np.exp(-r_min_sq / (2 * sigma_sq_safe))
        erf_arg_M = r_min_ijlk / (np.sqrt(2) * sigma_safe)
        erf_val_M = erf(erf_arg_M)
        M_val = 2 * sigma_sq * exp_term_M + np.sqrt(2 * np.pi) * r_min_ijlk * sigma_safe * erf_val_M
        M_val = np.where(M_val == 0, 1e-9, M_val)

        exp_term_N = np.exp(-r_min_sq / sigma_sq_safe)
        erf_arg_N = r_min_ijlk / sigma_safe
        erf_val_N = erf(erf_arg_N)
        N_val = sigma_sq * exp_term_N + (np.sqrt(np.pi) / 2.0) * r_min_ijlk * sigma_safe * erf_val_N

        return M_val, N_val

    def _get_F_x(self, M_ijlk, N_ijlk, ct_eff_ilk, D_src_il):
        """Centerline velocity deficit factor F(x)."""
        CTD2 = ct_eff_ilk[:, na, :, :] * D_src_il[:, na, :, na]**2
        M_cubed = M_ijlk**3
        M_fifth = M_ijlk**5

        term1_F = CTD2 / (8 * M_ijlk)
        term2_F = (N_ijlk * CTD2**2) / (64 * M_cubed)
        term3_F = (N_ijlk**2 * CTD2**3) / (128 * M_fifth)

        return term1_F + term2_F + term3_F

    def _get_phi_r(self, cw_ijlk, r_min_ijlk, sigma_ijlk):
        """Radial distribution function phi(r) of the double-Gaussian profile."""
        r_abs = np.abs(cw_ijlk)
        sigma_sq = sigma_ijlk**2
        sigma_sq_safe = np.where(sigma_sq < 1e-9, 1e-9, sigma_sq)

        term_r_plus_rmin_sq = (r_abs + r_min_ijlk)**2
        term_r_minus_rmin_sq = (r_abs - r_min_ijlk)**2

        exp1 = np.exp(-term_r_plus_rmin_sq / (2 * sigma_sq_safe))
        exp2 = np.exp(-term_r_minus_rmin_sq / (2 * sigma_sq_safe))

        return 0.5 * (exp1 + exp2)

    def calc_deficit(self, ct_ilk, dw_ijlk, cw_ijlk, D_src_il, TI_eff_ilk, helix_amp_ilk,
                     **kwargs):
        """Main deficit calculation."""

        WS_ref_ijlk = kwargs[self.WS_key][:, na]

        # Step 1: model parameters based on turbine state
        a_param_ilk, b_param_ilk, c_param_ilk, k_star_ilk, eps_ilk, gamma1_ilk, gamma2_ilk, \
            ct_eff_ilk = self._calculate_params(ct_ilk, TI_eff_ilk, helix_amp_ilk)

        # Step 2: r_min and sigma
        r_min_ijlk = self.get_rmin(dw_ijlk, D_src_il, a_param_ilk, b_param_ilk, c_param_ilk)
        sigma_ijlk = self.get_sigma(dw_ijlk, D_src_il, k_star_ilk, eps_ilk,
                                    gamma1_ilk, gamma2_ilk, helix_amp_ilk)

        # Step 3: M and N
        M_ijlk, N_ijlk = self._get_M_and_N(r_min_ijlk, sigma_ijlk)

        # Step 4: centerline deficit factor F(x)
        F_x_ijlk = self._get_F_x(M_ijlk, N_ijlk, ct_eff_ilk, D_src_il)

        # Step 5: radial shape phi(r)
        phi_r_ijlk = self._get_phi_r(cw_ijlk, r_min_ijlk, sigma_ijlk)

        # Step 6: normalized deficit scaled by the reference wind speed
        # (the wind farm model masks the deficit to downstream points)
        normalized_deficit_ijlk = F_x_ijlk * phi_r_ijlk
        deficit_ijlk = WS_ref_ijlk * normalized_deficit_ijlk

        return deficit_ijlk

    def wake_radius(self, D_src_il, dw_ijlk, ct_ilk, TI_eff_ilk, helix_amp_ilk, **kwargs):
        """Overall double-Gaussian wake boundary (m): r0 + 2*sqrt(2 ln 2)*sigma,
        where r_1/2 = sqrt(2 ln 2)*sigma is the Gaussian half-width (i.e. two
        half-widths beyond the ring radius r0, matching the definition used in
        the Qian & Ishihara-type double-Gaussian literature)."""
        a_param_ilk, b_param_ilk, c_param_ilk, k_star_ilk, eps_ilk, gamma1_ilk, gamma2_ilk, _ = \
            self._calculate_params(ct_ilk, TI_eff_ilk, helix_amp_ilk)

        sigma_ijlk = self.get_sigma(dw_ijlk, D_src_il, k_star_ilk, eps_ilk,
                                    gamma1_ilk, gamma2_ilk, helix_amp_ilk)
        r_min_ijlk = self.get_rmin(dw_ijlk, D_src_il, a_param_ilk, b_param_ilk, c_param_ilk)

        return r_min_ijlk + 2.0 * np.sqrt(2.0 * np.log(2.0)) * cabs(sigma_ijlk)


class SuperGaussianHelixDeficit(WakeDeficitModel):
    """Helix-aware super-Gaussian wake deficit model.

    Base model according to:
        Blondel and Cathelain (2020). An alternative form of the super-Gaussian
        wind turbine wake model. Wind Energ. Sci., 5, 1225-1236.
        https://doi.org/10.5194/wes-5-1225-2020

    The constant calibration parameters a_s..c_f of the original model are
    replaced by polynomial fits in the helix amplitude (T. Dammann, TU Delft).

    Note: like the original helix implementation, the wake scaling uses the
    farm-mean rotor diameter, i.e. the model assumes a homogeneous farm.
    """

    def __init__(self, ctlim=0.999, use_effective_ws=True, use_effective_ti=True,
                 rotorAvgModel=None, groundModel=None):

        DeficitModel.__init__(self, rotorAvgModel=rotorAvgModel,
                              groundModel=groundModel,
                              use_effective_ws=use_effective_ws,
                              use_effective_ti=use_effective_ti)

        self._ctlim = ctlim

    # Amplitude-dependent calibration parameters
    def a_s_fit(self, amp):
        """Linear fit"""
        p1 = -0.0403
        p2 = 0.159
        return p1 * amp + p2

    def b_s_fit(self, amp):
        """Quadratic fit"""
        p1 = -0.00107
        p2 = 0.01214
        p3 = 0.02029
        return p1 * amp**2 + p2 * amp + p3

    def c_s_fit(self, amp):
        """Quadratic fit"""
        p1 = 0.003475
        p2 = -0.01464
        p3 = 0.2018
        return p1 * amp**2 + p2 * amp + p3

    def b_f_fit(self, amp):
        """Cubic fit"""
        p1 = -0.05548
        p2 = 0.7106
        p3 = -2.095
        p4 = -1.13
        return p1 * amp**3 + p2 * amp**2 + p3 * amp + p4

    def c_f_fit(self, amp):
        """Cubic fit"""
        p1 = -0.008837
        p2 = -0.01268
        p3 = 0.2382
        p4 = 2.767
        return p1 * amp**3 + p2 * amp**2 + p3 * amp + p4

    def a_f(self, ct_ilk, **kwargs):
        return 3.11

    def beta_ilk(self, ct_ilk, **_):
        # not valid for CT >= 1.
        sqrt1ct_ilk = np.sqrt(1 - np.minimum(self._ctlim, ct_ilk))
        beta_ilk = 1 / 2 * (1 + sqrt1ct_ilk) / sqrt1ct_ilk
        return beta_ilk

    def _D_src_ilk(self, D_src_il, ct_ilk):
        # farm-mean diameter, broadcast to ilk (homogeneous farm assumption)
        return np.mean(D_src_il) * np.ones_like(ct_ilk)

    def sigma_ijlk(self, dw_ijlk, ct_ilk, D_src_il, helix_amp_ilk, **kwargs):
        """Normalized characteristic wake width (sigma/D)."""
        a_s_ilk = self.a_s_fit(helix_amp_ilk)
        b_s_ilk = self.b_s_fit(helix_amp_ilk)
        c_s_ilk = self.c_s_fit(helix_amp_ilk)

        TI_ref_ijlk = kwargs[self.TI_key][:, na, :, :]
        beta_ilk = self.beta_ilk(ct_ilk)

        D_src_ilk = self._D_src_ilk(D_src_il, ct_ilk)

        sigma_ijlk = (a_s_ilk[:, na, :, :] * TI_ref_ijlk + b_s_ilk[:, na, :, :]) * \
            (np.maximum(dw_ijlk, 0) / D_src_ilk[:, na, :, :]) + \
            c_s_ilk[:, na, :, :] * np.sqrt(beta_ilk)[:, na, :, :]

        return sigma_ijlk

    def ct_func(self, ct_ilk, **_):
        return ct_ilk[:, na]

    def supG_n(self, dw_ijlk, D_src_il, ct_ilk, b_f_ilk, c_f_ilk, **kwargs):
        """Super-Gaussian order n."""
        ctx_ijlk = self.ct_func(ct_ilk=ct_ilk, dw_ijlk=dw_ijlk, D_src_il=D_src_il)
        D_src_ilk = self._D_src_ilk(D_src_il, ct_ilk)
        exp_TI_ijlk = b_f_ilk[:, na, :, :] * (np.maximum(dw_ijlk, 0) / D_src_ilk[:, na, :, :])

        n = self.a_f(ctx_ijlk, **kwargs) * np.exp(exp_TI_ijlk) + c_f_ilk[:, na, :, :]
        return n

    def _calc_deficit(self, ct_ilk, dw_ijlk, D_src_il, b_f_ilk, c_f_ilk, **kwargs):
        """Normalized deficit at the wake center."""
        n = self.supG_n(dw_ijlk=dw_ijlk, D_src_il=D_src_il, ct_ilk=ct_ilk,
                        b_f_ilk=b_f_ilk, c_f_ilk=c_f_ilk, **kwargs)
        sigma_ijlk = self.sigma_ijlk(dw_ijlk, ct_ilk, D_src_il, **kwargs)
        ctx_ijlk = self.ct_func(ct_ilk=ct_ilk, dw_ijlk=dw_ijlk, D_src_il=D_src_il)
        a1 = 2 ** (2 / n - 1)
        a2 = 2 ** (4 / n - 2)

        deficit_center_ijlk = a1 - np.sqrt(a2 - ((n * ctx_ijlk) /
                                                 (16.0 * gamma(2 / n) * np.sign(sigma_ijlk) *
                                                  (cabs(sigma_ijlk) ** (4 / n)))))

        return deficit_center_ijlk

    def calc_deficit(self, ct_ilk, dw_ijlk, cw_ijlk, D_src_il, helix_amp_ilk, **kwargs):
        b_f_ilk = self.b_f_fit(helix_amp_ilk)
        c_f_ilk = self.c_f_fit(helix_amp_ilk)

        WS_ref_ijlk = kwargs[self.WS_key][:, na]

        n = self.supG_n(dw_ijlk=dw_ijlk, D_src_il=D_src_il, ct_ilk=ct_ilk,
                        b_f_ilk=b_f_ilk, c_f_ilk=c_f_ilk, **kwargs)
        sigma_sqr_ijlk = (self.sigma_ijlk(dw_ijlk=dw_ijlk, ct_ilk=ct_ilk, D_src_il=D_src_il,
                                          helix_amp_ilk=helix_amp_ilk, **kwargs))**2
        deficit_center_ijlk = self._calc_deficit(ct_ilk, dw_ijlk, D_src_il,
                                                 b_f_ilk=b_f_ilk, c_f_ilk=c_f_ilk,
                                                 helix_amp_ilk=helix_amp_ilk, **kwargs)

        D_src_ilk = self._D_src_ilk(D_src_il, ct_ilk)

        exponent_factor_ijlk = -1 / (2 * sigma_sqr_ijlk) * (cw_ijlk / D_src_ilk[:, na, :, :]) ** n
        shape_factor_ijlk = np.exp(exponent_factor_ijlk)

        # rescaling with (effective) wind speed
        # (the wind farm model masks the deficit to downstream points)
        deficit_ijlk = WS_ref_ijlk * deficit_center_ijlk * shape_factor_ijlk
        return deficit_ijlk

    def wake_radius(self, D_src_il, dw_ijlk, ct_ilk, helix_amp_ilk, **kwargs):
        # according to Niayifar, the wake radius is twice sigma;
        # sigma_ijlk is normalized with D, so scale back to meters
        sigma_ijlk = self.sigma_ijlk(D_src_il=D_src_il, dw_ijlk=dw_ijlk, ct_ilk=ct_ilk,
                                     helix_amp_ilk=helix_amp_ilk, **kwargs)
        return 2. * sigma_ijlk * np.mean(D_src_il)


# ---------------------------------------------------------------------------
# Added turbulence model
# ---------------------------------------------------------------------------

class HelixFrandsenWeight():
    """Bell-shaped weight according to S. T. Frandsen's thesis with a
    helix-amplitude-dependent spread of the characteristic view angle.

    https://orbit.dtu.dk/en/publications/turbulence-and-turbulence-generated-structural-loading-in-wind-tu
    The weight is given by the exponential term in Eq 3.16 and accounts
    for the lateral offset between the wake and the affected turbine.
    """

    def apply_weight(self, dw_ijlk, cw_ijlk, D_src_il, TI_ilk, TI_add_ijlk, helix_spread):
        dw_ijlk = np.where(dw_ijlk == 0, 1e-20, dw_ijlk)
        s_ijlk = dw_ijlk / D_src_il[:, na, :, na]
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', r'divide by zero encountered')
            warnings.filterwarnings('ignore', r'invalid value encountered')

            # theta_w is the characteristic view angle defined in Eq. (3.18),
            # widened by the helix spread factor
            theta_w = (180.0 / np.pi * np.arctan(1 / s_ijlk) + 10) / 2
            theta_w = theta_w * helix_spread[:, na, :, :]

            # theta denotes the actual view angles
            theta = np.where(dw_ijlk > 0, np.arctan(cw_ijlk / dw_ijlk) * 180.0 / np.pi, 0)
        weights_ijlk = np.where(theta < theta_w, np.exp(-(theta / theta_w)**2), 0) * (dw_ijlk > 1e-10)

        # In Frandsen's thesis, the weight is multiplied to I0 * alpha:
        # eq 3.16: I = I0 + I0 * alpha * weight
        # I0 is added in the TurbulenceSuperpositionModel
        # so we need to multiply the weight to I0 * alpha
        # 3.17: I0 * alpha = sqrt(Iadd^2 + I0^2) - I0
        return weights_ijlk * (hypot(TI_add_ijlk, TI_ilk[:, na]) - TI_ilk[:, na])


class HelixTurbulenceModel(TurbulenceModel):
    """Helix-aware added turbulence model.

    Frandsen / IEC 61400-1 (2017) formulation in which the constants of the
    maximum center-wake turbulence, TI_add = 1/(c1 + c2*d/sqrt(Ct)), and the
    wake spread are polynomial fits in the helix amplitude (T. Dammann,
    TU Delft). The c1/c2 fits return TI_add in percent, hence the /100.
    """

    def __init__(self, addedTurbulenceSuperpositionModel=None,
                 weight_function=None, rotorAvgModel=None, groundModel=None):
        TurbulenceModel.__init__(self, addedTurbulenceSuperpositionModel or SqrMaxSum(),
                                 rotorAvgModel=rotorAvgModel, groundModel=groundModel)

        self.apply_weight = (weight_function or HelixFrandsenWeight()).apply_weight

    def c1_fit(self, amp):
        p1 = 1.63129597e-03
        p2 = -1.41078465e-02
        p3 = 4.28662412e-02
        return p1 * amp**2 + p2 * amp + p3

    def c2_fit(self, amp):
        p1 = -1.58423897e-04
        p2 = 1.42226686e-03
        p3 = 5.97561194e-03
        return p1 * amp**2 + p2 * amp + p3

    def c3_fit(self, amp):
        p1 = -2.93317146e-03
        p2 = 5.07019767e-02
        p3 = 1.11422017e+00
        return p1 * amp**2 + p2 * amp + p3

    def max_centre_wake_turbulence(self, dw_ijlk, cw_ijlk, D_src_il, ct_ilk, helix_amp_ilk, **_):
        dist_ijlk = hypot(dw_ijlk, cw_ijlk) / D_src_il[:, na, :, na]

        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', r'divide by zero encountered')
            warnings.filterwarnings('ignore', r'invalid value encountered')

            c1_ilk = self.c1_fit(helix_amp_ilk)
            c2_ilk = self.c2_fit(helix_amp_ilk)

            return 1 / (c1_ilk[:, na] + c2_ilk[:, na] * dist_ijlk / np.sqrt(ct_ilk)[:, na])

    def calc_added_turbulence(self, WS_ilk, dw_ijlk, cw_ijlk, D_src_il, TI_ilk, ct_ilk,
                              helix_amp_ilk, **kwargs):
        """Added turbulence intensity caused by the wake of an (optionally
        helix-actuated) turbine at downstream/crosswind distances dw/cw.

        Returns
        -------
        TI_add_ijlk: array:float
            Added turbulence intensity [-]
        """
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', r'divide by zero encountered')
            warnings.filterwarnings('ignore', r'invalid value encountered')

            TI_add_ijlk = self.max_centre_wake_turbulence(
                WS_ilk=WS_ilk, dw_ijlk=dw_ijlk, cw_ijlk=cw_ijlk,
                D_src_il=D_src_il, ct_ilk=ct_ilk, helix_amp_ilk=helix_amp_ilk, **kwargs)

        TI_add_ijlk = TI_add_ijlk / 100  # c1/c2 fits are calibrated in percent
        TI_add_ijlk = np.where(np.isnan(TI_add_ijlk), 0, TI_add_ijlk)

        c3_ilk = self.c3_fit(helix_amp_ilk)

        return self.apply_weight(dw_ijlk, cw_ijlk, D_src_il, TI_ilk=TI_ilk,
                                 TI_add_ijlk=TI_add_ijlk, helix_spread=c3_ilk)


# ---------------------------------------------------------------------------
# Wind farm models
# ---------------------------------------------------------------------------
# PyWake >= 2.6 forwards the helix_amp input to all models natively, so the
# native wind farm models work as-is with the helix models above. The thin
# subclasses below are kept so that configurations and scripts can refer to
# explicit helix wind farm model names.

class PropagateDownwindHelix(PropagateDownwind):
    """PropagateDownwind for helix simulations (native model, kept for naming
    compatibility - the helix_amp plumbing is handled by PyWake itself)."""


class PropagateUpDownIterativeHelix(PropagateUpDownIterative):
    """PropagateUpDownIterative for helix simulations (native model, kept for
    naming compatibility - the helix_amp plumbing is handled by PyWake itself)."""


class All2AllIterativeHelix(All2AllIterative):
    """All2AllIterative for helix simulations (native model, kept for naming
    compatibility - the helix_amp plumbing is handled by PyWake itself).

    Accepts the legacy ``convergence_tolerance`` argument and maps it to the
    PyWake >= 2.6 ``solver`` argument.
    """

    def __init__(self, *args, convergence_tolerance=None, solver=None, **kwargs):
        if convergence_tolerance is not None and solver is None:
            solver = FixedPointSolver(tolerance=convergence_tolerance)
        All2AllIterative.__init__(self, *args, solver=solver, **kwargs)


# Aliases matching the class names used in the original helix scripts
PropagateDownwind_helix = PropagateDownwindHelix


# ---------------------------------------------------------------------------
# Dynamic (phase-resolved) helix deficit as a PyWake WakeDeficitModel
# ---------------------------------------------------------------------------

class HelixDynamicDeficit(WakeDeficitModel):
    """Phase-resolved dynamic helix wake as a PyWake wake-deficit model.

    Wraps the dynamic helix model (T. Dammann, off.helix_dynamic) - a
    double-Gaussian ring profile displaced by a counter-rotating vortex pair
    and carried around a rotating spiral centreline - as a standard PyWake
    ``WakeDeficitModel``. This lets the dynamic model be combined with the
    PyWake engineering framework: any superposition model (LinearSum,
    SquaredSum, MaxSum, ...), deflection, added-turbulence and blockage models,
    the iterative solvers (PropagateDownwind / All2AllIterative) and PyWake's
    own rotor-averaging - instead of the bespoke linear superposition of
    off.wake_model.HelixDynamicWake.

    The instantaneous field depends on the simulation time via the helix phase;
    set it with :meth:`set_time` before each wind-farm-model evaluation (the
    OFF PyWakeModel does this automatically). The nondimensional time uses the
    ambient wind speed WS_ilk; the deficit is scaled by the effective wind
    speed (use_effective_ws=True) so deep-array wakes are handled by the solver.
    The thrust coefficient ct_ilk comes from the (helix-aware) wind turbine, so
    the helix Ct penalty must NOT be re-applied here.

    The per-turbine actuation phase at t=0 is a wind-farm-model INPUT, not a
    constructor argument: pass ``helix_phase=`` (rad, one value per turbine)
    alongside ``helix_amp=`` on every call; see :meth:`calc_deficit` for why.

    Parameters
    ----------
    St : float
        Actuation Strouhal number f*D/U (calibrated 0.25-0.30).
    master_json : str, dict or None
        Calibration; path, already-loaded dict, or None for the bundled default.

    Limitations: WeightedSum / CumulativeWakeSum superposition are not
    supported (the model is not a ConvectionDeficitModel); the spiral is not
    sheared (single calibrated convection speed); no yaw-deflection of the
    helix itself (a PyWake deflectionModel still deflects the wake centre).
    """

    def __init__(self, St=0.28, master_json=None,
                 use_effective_ws=True, use_effective_ti=False,
                 rotorAvgModel=None, groundModel=None):
        import json as _json
        from off.helix_dynamic import DEFAULT_MASTER_JSON

        DeficitModel.__init__(self, rotorAvgModel=rotorAvgModel,
                              groundModel=groundModel,
                              use_effective_ws=use_effective_ws,
                              use_effective_ti=use_effective_ti)

        self.St = float(St)
        self.time = 0.0

        if master_json is None:
            master_json = DEFAULT_MASTER_JSON
        if isinstance(master_json, dict):
            self.master = master_json
        else:
            with open(master_json) as f:
                self.master = _json.load(f)

    def set_time(self, t):
        """Set the current simulation time (s); drives the helix phase."""
        self.time = float(t)

    def calc_deficit(self, dw_ijlk, hcw_ijlk, dh_ijlk, D_src_il, ct_ilk,
                     helix_amp_ilk, helix_phase_ilk, WS_ilk, **kwargs):
        """Instantaneous helix velocity deficit (m/s) on the PyWake ijlk grid.

        ``helix_phase_ilk`` is the per-source actuation phase offset at t=0. It is a
        PyWake INPUT rather than a constructor attribute because the wind farm models
        evaluate the deficit one source turbine at a time, so a constructor-held
        vector could not be resolved to the source being evaluated; as an input it is
        sliced per source by PyWake exactly like the helix amplitude.
        """
        from off.helix_dynamic import (sw_sigma, sw_r0, sw_gamma, sw_rcore, sw_rh,
                                       dg_profile, dg_F_vec, _vortex_lamb_oseen,
                                       eval_sw_coeffs, eval_phase_consts,
                                       D_V_FIXED, N_SUB_CVP)

        beta_ilk = np.asarray(helix_amp_ilk, dtype=float)
        D = D_src_il[:, na, :, na]

        # streamwise-function coefficients and phase constants per source (ilk),
        # broadcast to ijlk with [:, na]
        coeffs = eval_sw_coeffs(self.master, beta_ilk)
        kx_ilk, omega, c_lag_ilk, k_lag = eval_phase_consts(self.master, beta_ilk, self.St)

        def bc(arr):  # ilk -> (I,1,L,K)
            return np.asarray(arr)[:, na]

        # downwind position in D; evaluate shape functions at a positive floor
        # and mask the upstream side of the deficit at the end
        k_ijlk = dw_ijlk / D
        k_safe = np.maximum(k_ijlk, 1e-3)

        sigma_ijlk = sw_sigma(k_safe, *[bc(c) for c in coeffs['sigma']])
        r0_ijlk = np.maximum(sw_r0(k_safe, *[bc(c) for c in coeffs['r0']]), 0.0)
        gam_ijlk = sw_gamma(k_safe, *[bc(c) for c in coeffs['gamma']])
        rcore_ijlk = sw_rcore(k_safe, *[bc(c) for c in coeffs['r_core']])
        # baseline-anchored calibration: at beta=0 the CVP strength vanishes and
        # the spiral radius is negligible, so no special-casing is needed
        r_h_ijlk = sw_rh(k_safe, *[bc(c) for c in coeffs['r_h']])

        # helix phase phi(k, t): nondim time uses the ambient wind speed
        tnd_ilk = self.time * np.asarray(WS_ilk, dtype=float) / D_src_il[:, :, na]
        phi_ijlk = (bc(helix_phase_ilk) + omega * bc(tnd_ilk) - bc(kx_ilk) * k_safe
                    - bc(c_lag_ilk) * (1.0 - np.exp(-k_safe / k_lag)))

        # momentum amplitude (ct already includes the helix penalty via the turbine)
        F_ijlk = dg_F_vec(sigma_ijlk, r0_ijlk, bc(ct_ilk))

        # double-Gaussian ring displaced by the CVP, centred on the spiral
        yc = r_h_ijlk * np.cos(phi_ijlk)
        zc = r_h_ijlk * np.sin(phi_ijlk)
        yp = hcw_ijlk / D - yc
        zp = dh_ijlk / D - zc

        y1 = D_V_FIXED * np.cos(phi_ijlk + np.pi / 2)
        z1 = D_V_FIXED * np.sin(phi_ijlk + np.pi / 2)
        y2 = D_V_FIXED * np.cos(phi_ijlk - np.pi / 2)
        z2 = D_V_FIXED * np.sin(phi_ijlk - np.pi / 2)

        ye, ze = yp, zp
        for _ in range(N_SUB_CVP):
            vy1, vz1 = _vortex_lamb_oseen(ye, ze, y1, z1, gam_ijlk, rcore_ijlk)
            vy2, vz2 = _vortex_lamb_oseen(ye, ze, y2, z2, -gam_ijlk, rcore_ijlk)
            ye = ye - (vy1 + vy2) / N_SUB_CVP
            ze = ze - (vz1 + vz2) / N_SUB_CVP
        r_eff = np.sqrt(ye**2 + ze**2)

        deficit_norm = np.maximum(F_ijlk, 0.0) * dg_profile(r_eff, sigma_ijlk, r0_ijlk)
        WS_ref_ijlk = kwargs[self.WS_key][:, na]
        return WS_ref_ijlk * deficit_norm * (dw_ijlk > 1e-10)

    def wake_radius(self, D_src_il, dw_ijlk, ct_ilk, helix_amp_ilk, **kwargs):
        """Overall wake boundary radius (m): r0 + 2*sqrt(2 ln2)*sigma of the
        double-Gaussian ring (matches off.helix_dynamic.HelixWakeModel
        .wake_boundary)."""
        from off.helix_dynamic import sw_sigma, sw_r0, eval_sw_coeffs
        beta_ilk = np.asarray(helix_amp_ilk, dtype=float)
        coeffs = eval_sw_coeffs(self.master, beta_ilk)
        D = D_src_il[:, na, :, na]
        k_safe = np.maximum(dw_ijlk / D, 1e-3)

        def bc(arr):
            return np.asarray(arr)[:, na]

        sigma = sw_sigma(k_safe, *[bc(c) for c in coeffs['sigma']])
        r0 = np.maximum(sw_r0(k_safe, *[bc(c) for c in coeffs['r0']]), 0.0)
        return (r0 + 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma) * D
