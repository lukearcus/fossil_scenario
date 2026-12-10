# Copyright (c) 2021, Alessandro Abate, Daniele Ahmed, Alec Edwards, Mirco Giacobbe, Andrea Peruffo
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Literal

import torch
import numpy as np
import sympy as sp


class ActivationType(Enum):
    IDENTITY = auto()
    RELU = auto()
    LINEAR = auto()
    SQUARE = auto()
    POLY_2 = auto()
    RELU_SQUARE = auto()
    REQU = auto()
    POLY_3 = auto()
    POLY_4 = auto()
    POLY_5 = auto()
    POLY_6 = auto()
    POLY_7 = auto()
    POLY_8 = auto()
    EVEN_POLY_4 = auto()
    EVEN_POLY_6 = auto()
    EVEN_POLY_8 = auto()
    EVEN_POLY_10 = auto()
    RATIONAL = auto()
    # dReal only from here
    TANH = auto()
    SIGMOID = auto()
    SOFTPLUS = auto()
    COSH = auto()


class LearnerType(Enum):
    CONTINUOUS = auto()
    DISCRETE = auto()


class VerifierType(Enum):
    Z3 = auto()
    DREAL = auto()
    CVC5 = auto()
    MARABOU = auto()
    SCENAPPNONCONVEX = auto()
    SCENAPPCONVEX = auto()

class ConsolidatorType(Enum):
    NONE = auto()
    DEFAULT = auto()


class TranslatorType(Enum):
    DISCRETE = auto()
    CONTINUOUS = auto()
    DOUBLE = auto()


class LearningFactors(Enum):
    QUADRATIC = auto()
    NONE = auto()


class TimeDomain(Enum):
    CONTINUOUS = auto()
    DISCRETE = auto()


class PrimerMode(Enum):
    BARRIER = auto()
    LYAPUNOV = auto()


class DomainNames(Enum):
    XD = "lie"
    XD1 = "lie1"
    XD2 = "lie2"
    XU = "unsafe"
    XI = "init"
    XG = "goal"
    XG1 = "goal1"
    XG2 = "goal2"
    XG_BORDER = "goal_border"
    XG1_BORDER = "goal_border1"
    XG2_BORDER = "goal_border2"
    XF = "final"
    XS = "safe"
    XS_BORDER = "safe_border"
    XNF = "not_final"
    XR = "region"

    @classmethod
    def border_sets(cls):
        return {
            cls.XS: cls.XS_BORDER,
            cls.XG: cls.XG_BORDER,
        }


class CertificateType(Enum):
    DISSIPATIVITY = auto()
    DIRECTCONTROL = auto()
    DIRECTCONTROLBARR = auto()
    DIRECTCONTROLRWA = auto()
    BARRIER = auto()
    BARRIERALT = auto()
    LYAPUNOV = auto()
    PRACTICALLYAPUNOV = auto()
    SEQUENTIALREACH=auto()
    ROA = auto()
    RWA = auto()
    RSWA = auto()
    RWS = auto()
    RSWS = auto()
    STABLESAFE = auto()
    RAR = auto()
    CUSTOM = auto()

    @classmethod
    def get_certificate_sets(
        cls, certificate_type
    ) -> tuple[list[DomainNames], list[DomainNames]]:
        dn = DomainNames
        if certificate_type == CertificateType.LYAPUNOV:
            domains = [dn.XD]
            data = [dn.XD]
        elif certificate_type == CertificateType.PRACTICALLYAPUNOV:
            domains = [dn.XD, dn.XG]
            data = [dn.XD, dn.XG]
        elif certificate_type == CertificateType.BARRIER:
            domains = [dn.XD, dn.XI, dn.XU]
            data = [dn.XD, dn.XI, dn.XU]
        elif certificate_type == CertificateType.BARRIERALT:
            domains = [dn.XD, dn.XI, dn.XU]
            data = [dn.XD, dn.XI, dn.XU]
        elif certificate_type == CertificateType.ROA:
            domains = [dn.XD, dn.XI]
            data = [dn.XD, dn.XI]
        elif certificate_type in (CertificateType.RWS, CertificateType.RWA):
            domains = [dn.XD, dn.XI, dn.XS, dn.XS_BORDER, dn.XG]
            data = [dn.XD, dn.XI, dn.XU]
        elif certificate_type in (CertificateType.RSWS, CertificateType.RSWA):
            domains = [dn.XD, dn.XI, dn.XS, dn.XS_BORDER, dn.XG, dn.XG_BORDER]
            data = [dn.XD, dn.XI, dn.XU, dn.XS, dn.XG, dn.XG_BORDER]
        elif certificate_type == CertificateType.STABLESAFE:
            domains = [dn.XD, dn.XI, dn.XU]
            data = [dn.XD, dn.XI, dn.XU]
        elif certificate_type == CertificateType.RAR:
            domains = [dn.XD, dn.XI, dn.XS, dn.XS_BORDER, dn.XG, dn.XF]
            data = [dn.XD, dn.XI, dn.XU, dn.XG, dn.XF, dn.XNF]
        return domains, data

    @classmethod
    def get_required_borders(cls, certificate_type) -> dict[DomainNames, DomainNames]:
        if certificate_type in (CertificateType.RWS, CertificateType.RWA):
            return {DomainNames.XS: DomainNames.XS_BORDER}
        elif certificate_type in (CertificateType.RSWS, CertificateType.RSWA):
            return {
                DomainNames.XS: DomainNames.XS_BORDER,
                DomainNames.XG: DomainNames.XG_BORDER,
            }
        elif certificate_type == CertificateType.RAR:
            return {
                DomainNames.XS: DomainNames.XS_BORDER,
            }
        else:
            return {}


@dataclass
class ScenAppConfig:
    SYSTEM: Any = None
    CERTIFICATE: CertificateType = CertificateType.LYAPUNOV
    DOMAINS: dict[str, Any] = None
    DATA: dict[str : torch.Tensor] = None
    SYMMETRIC_BELT: bool = False
    SCENAPP_MAX_ITERS: int = 10
    SCENAPP_MAX_TIME_S: float = math.inf  # in sec
    LEARN_LOOPS: int = 1000  # inner gradient steps per ScenApp outer iteration (Direct_control / Direct_control_RWA)
    CONVERGE_TOL: float = 1e-3  # relative L2 tolerance for best-net convergence between outer iters
    TIME_DOMAIN: TimeDomain = TimeDomain.CONTINUOUS
    LEARNER: LearnerType = LearnerType.CONTINUOUS
    VERIFIER: VerifierType = VerifierType.SCENAPPNONCONVEX
    CONVEX_NET: bool = False
    CALC_DISC_GAP: bool = False
    #CONSOLIDATOR: ConsolidatorType = ConsolidatorType.DEFAULT
    #TRANSLATOR: TranslatorType = TranslatorType.CONTINUOUS
    N_DATA: int = 500
    N_TEST_DATA: int = 5000
    BETA: float = 1e-5,
    EPS: float = 0.1
    LEARNING_RATE: tuple[float] = (0.01, 0.01)
    SUPPORT_TOL: float = 1e-1
    FACTORS: Literal = LearningFactors.NONE
    LLO: bool = False  # last layer of ones
    ROUNDING: int = 3
    N_VARS: int = 0
    CONTROL_VARS: int = 0
    N_HIDDEN_NEURONS: tuple[int] = (10,)
    ACTIVATION: tuple[ActivationType, ...] = (ActivationType.SQUARE,)
    VERBOSE: int = 0
    ENET: Any = None
    CTRLAYER: tuple[int] = None  # not None means control certificate
    CTRLACTIVATION: tuple[ActivationType, ...] = None
    N_HIDDEN_NEURONS_ALT: tuple[int] = (10,)  # For DoubleCegis
    ACTIVATION_ALT: tuple[ActivationType, ...] = (
        ActivationType.SQUARE,
    )  # For DoubleCegis
    SEED: int = 0
    CUSTOM_CERTIFICATE: Any = None
    MARGIN: float = 1e-5
    V3_ZERO_TOL: float = 1e-6  # V3 loss threshold for controller freeze (CERTIFY_FROZEN)
    V3_MARGIN: float = None  # V3 (frozen-controller certificate) margin; defaults to MARGIN when unset
    REQ_DIFF_SCALE: float = 1.0  # multiplier on V1's required decrease (>1 trains a faster controller); V3 certifies the unscaled rate
    RESET_V3: bool = False  # on resume: re-initialise V3 (weights + optimizer state) for fixed-controller training
    PD_CONTROLLER: bool = False  # DIRECTCONTROL: state-dependent PD feedback controller + single certificate (2 nets)
    PD_GAP_ANCHOR: float = 1.0  # pinned V-level gap (V_I.max>=0, beta<=-G, goal<=-1.5G); 0 disables
    PARALLEL: bool = True
    N_THREADS: int = 4  # torch CPU threads; raises utilization across cores (malloc_trim handles fragmentation)
    # Min-controller (controlled-Lyapunov) settings for Direct_control / Direct_control_RWA.
    # The certificate V-loss is evaluated at the best control from a discretised grid over
    # [u_min, u_max]; a tracking loss trains the NN controller u1 to reproduce that control.
    # Model f, g are used during training only; the deployed controller is the NN u1.
    CONTROL_GRID_STEP: float = 0.01  # grid step for min-controller (was 0.01 in working runs)
    TRACK_WEIGHT: float = 1.0  # weight of the u1-tracking loss
    TRACK_TOL: float = 1e-3  # tolerance: u1 is penalised only when worse than grid-min by > TRACK_TOL
    CONTROL_EFFORT_WEIGHT: float = 0.0  # LQR-style effort penalty in grid search argmin (0 = disabled)
    TEMPORAL_SMOOTH_WEIGHT: float = 0.0  # penalty on ||u(x_{t+1}) - u(x_t)||^2 along trajectories (0 = disabled)
    CONTROL_SMOOTH_TEMP: float = 0.0  # softmin temperature for controller tracking target (0 = hard argmin)
    CONTROL_GRAD_STEPS: int = 0  # gradient descent steps for u optimization (0 = use grid search)
    CONTROL_GRAD_LR: float = 0.01  # learning rate for u gradient descent
    CONTROLLER_LIPSCHITZ: float = 0.0  # spectral norm bound per layer for controller NN (0 = disabled)
    CERTIFY_FROZEN: bool = False  # Enable V3: simultaneous certificate for the NN controller

    # Checkpointing / resume. Defaults preserve existing behaviour (no checkpointing).
    # Set RESUME_PATH to continue from a prior checkpoint; set CHECKPOINT_DIR/NAME to write one.
    CHECKPOINT_DIR: str = None  # directory to write checkpoints into (None => no periodic save)
    CHECKPOINT_NAME: str = None  # base name; defaults to a slug of SYSTEM/CERTIFICATE
    CHECKPOINT_EVERY: int = 50  # write a checkpoint every N outer iterations
    RESUME_PATH: str = None  # path to a checkpoint file to resume from

    def __getitem__(self, item):
        return getattr(self, item)


class ScenAppStateKeys:
    x_v = "x_v"
    x_v_dot = "x_v_dot"
    x_v_map = "x_v_map"
    S = "S"
    S_dot = "S_dot"
    S_inds= "S_ind"
    S_traj = "S_traj"
    S_traj_dot = "S_traj_dot"
    times = "times"
    f = "f"
    g = "g"
    B = "B"
    B_dot = "B_dot"
    optimizer = "optimizer"
    V = "V"
    V_dot = "V_dot"
    net = "net"
    net_dot = "net_dot"
    trajectory = "trajectory"
    factors = "factors"
    found = "found"
    bounds = "bounds"
    loss = "loss"
    verification_timed_out = "verification_timed_out"
    verifier_fun = "verifier_fun"
    components_times = "components_times"
    ENet = "ENet"
    xdot = "xdot"
    xdot_func = "xdot_func"
    margin = "margin"
    supps = "supps"
    supp_len = "supp_len"
    best_loss = "best_loss"
    v1_best_loss = "v1_best_loss"
    best_net = "best_net"
    discarded = "discarded"
    convex = "convex"
    discrete = "discrete"
    parallel = "parallel"

class ScenAppComponentsState:
    name = "name"
    instance = "instance"
    to_next_component = "to_next_component"


ACTIVATION_NAMES = {
    ActivationType.IDENTITY: "identity",
    ActivationType.RELU: "$ReLU$",
    ActivationType.LINEAR: "$\\varphi_{1}$",
    ActivationType.SQUARE: "$\\varphi_{2}$",
    ActivationType.POLY_2: "$\\varphi_{2}$",
    ActivationType.RELU_SQUARE: "$ReLU\\varphi_{2}$",
    ActivationType.REQU: "$ReLU\\varphi_{2}$",
    ActivationType.POLY_3: "$\\varphi_{3}$",
    ActivationType.POLY_4: "$\\varphi_{4}$",
    ActivationType.POLY_5: "$\\varphi_{5}$",
    ActivationType.POLY_6: "$\\varphi_{6}$",
    ActivationType.POLY_7: "$\\varphi_{7}$",
    ActivationType.POLY_8: "$\\varphi_{8}$",
    ActivationType.EVEN_POLY_4: "$\\varphi_{4}$",
    ActivationType.EVEN_POLY_6: "$\\varphi_{6}$",
    ActivationType.EVEN_POLY_8: "$\\varphi_{8}$",
    ActivationType.EVEN_POLY_10: "$\\varphi_{10}$",
    ActivationType.RATIONAL: "$\\varphi_{rat}$",
    ActivationType.TANH: "$\\sigma_{\\mathrm{t}}$",
    ActivationType.SIGMOID: "$\\sigma_{\\mathrm{sig}}$",
    ActivationType.SOFTPLUS: "$\\sigma_{\\mathrm{soft}}$",
    ActivationType.COSH: "$cosh$",
}

PROPERTIES = {
    CertificateType.LYAPUNOV: "Stability",
    CertificateType.PRACTICALLYAPUNOV: "Reachability",
    CertificateType.BARRIER: "Safety",
    CertificateType.BARRIERALT: "Safety",
    CertificateType.RAR: "RAR",
    CertificateType.RWA: "RWA",
    CertificateType.RSWA: "RSWA",
    CertificateType.RWS: "RWA",
    CertificateType.RSWS: "RSWA",
    CertificateType.STABLESAFE: "SWA",
}

MATH_FNCS = {
    "sin": np.sin,
    "cos": np.cos,
    "exp": np.exp,
}

SP_FNCS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "exp": sp.exp,
}
