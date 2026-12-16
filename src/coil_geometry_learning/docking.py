"""Two-satellite docking with AC magnetic actuation (Sec. V-B).

From the paper:
- relative orbit: Hill (Clohessy–Wiltshire) equations, ω_o ≈ 1.1e-3 rad/s (Appendix B);
- satellite 1 (target) keeps its attitude with reaction wheels; satellite 2 (chaser)
  turns with the magnetic torque (Assumption 2);
- the target's currents follow Assumption 3 (``allocation.target_amplitudes``), the
  chaser solves eq. (7) for its own;
- PD control with cubic-spline references, controller updated every 0.1 s;
- the plant uses the exact model; coil radius a = 0.15 m (the learned model for
  a_NN = 0.3 m is used through eq. 13, γ = 0.5).

Our choices (the paper defers them to its ref. [8], which we could not read): see
``DockingConfig``. Further simplifications:
- the plant uses the period-averaged wrench of eq. (6) (Assumption 1), not the
  instantaneous AC wrench;
- the reference is one cubic Hermite spline in position from the initial state to the
  docking point, and a cubic time scaling of the attitude error; it is not re-planned to
  respect the current limit. Instead the chaser's amplitudes are scaled down as a whole
  when one exceeds c_max (this keeps the direction of the commanded wrench);
- coils sit at the centers of mass (r_off = 0); the torque on the target follows from
  angular-momentum conservation (``allocation.reaction``).

Frames: H = Hill frame (x radial, y along-track, z orbit normal), rotating at ω_o about
z relative to the inertial frame I. Attitudes are quaternions q_i (body i → I, scalar
first). The relative position r = r_{2<-1} (chaser minus target) is in H.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from .allocation import allocate, averaged_wrench, reaction, target_amplitudes

GFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]  # (r in body 1, C^{1/2}) → G


@dataclass
class DockingConfig:
    a: float = 0.15  # coil radius [m] (paper, Remark 1)
    n_turns: int = 200  # N_t (ours)
    mass: float = 10.0  # each satellite [kg] (ours)
    inertia: float = 0.15  # J = inertia * I [kg m^2] (ours, a 0.3 m cube of 10 kg)
    omega_o: float = 1.1e-3  # orbital rate [rad/s] (paper)
    c_amp0: float = 3.0  # target amplitude scale [A] (paper)
    c_max: float = 10.0  # chaser amplitude limit [A] (ours)
    d_final: float = 0.31  # docking distance between coil centers [m] (ours, 1.033 · 2a)
    approach_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)  # docking direction in H
    d0_range: tuple[float, float] = (0.9, 1.1)  # initial distance [m] (ours)
    cone_deg: float = 30.0  # initial direction within this angle of the axis (ours)
    att0_deg: float = 20.0  # initial attitude error of the chaser (ours)
    att0_target_deg: float = 5.0  # of the target (ours)
    rate0: float = 1e-3  # initial angular rate per axis, uniform ± [rad/s] (ours)
    t_ref: float = 240.0  # duration of the reference [s] (ours)
    t_end: float = 300.0  # simulated time [s] (paper's figures end at 300 s)
    dt: float = 0.1  # control period = integration step (RK4) [s] (paper: 0.1 s)
    wn_pos: float = 0.05  # PD natural frequency, position [rad/s] (ours, ζ = 1)
    wn_att: float = 0.1  # PD natural frequency, attitude [rad/s] (ours, ζ = 1)
    tol_pos: float = 5e-3  # success: final position error [m] (ours)
    tol_att_deg: float = 1.0  # success: final attitude error [deg] (ours)
    extra: dict = field(default_factory=dict)

    @property
    def area(self) -> float:
        return math.pi * self.a**2

    @property
    def mu_per_amp(self) -> float:  # μ = N_t A c
        return self.n_turns * self.area


# ---------------------------------------------------------------- rotations


def quat_mul(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    pw, pv = p[..., :1], p[..., 1:]
    qw, qv = q[..., :1], q[..., 1:]
    return torch.cat(
        [pw * qw - (pv * qv).sum(-1, keepdim=True),
         pw * qv + qw * pv + torch.linalg.cross(pv, qv)], -1
    )  # fmt: skip


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def axis_angle_quat(v: torch.Tensor) -> torch.Tensor:
    """Quaternion of the rotation vector v (..., 3)."""
    ang = v.norm(dim=-1, keepdim=True)
    axis = v / ang.clamp(min=1e-15)
    return torch.cat([torch.cos(ang / 2), axis * torch.sin(ang / 2)], -1)


def rot_log(R: torch.Tensor) -> torch.Tensor:
    """Rotation vector of R (..., 3, 3) (angles below π)."""
    c = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    ang = torch.arccos(c)
    w = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0],
                     R[..., 1, 0] - R[..., 0, 1]], -1)  # fmt: skip
    k = torch.where(ang > 1e-8, ang / (2 * torch.sin(ang).clamp(min=1e-15)), 0.5)
    return w * k[..., None]


def rot_exp(v: torch.Tensor) -> torch.Tensor:
    return quat_to_mat(axis_angle_quat(v))


def R_IH(t: float, omega_o: float, B: int) -> torch.Tensor:
    c, s = math.cos(omega_o * t), math.sin(omega_o * t)
    R = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    return R.expand(B, 3, 3)


# ---------------------------------------------------------------- state

# state (B, 23): r (3), v (3) in H; q1 (4), w1 (3), h1 (3); q2 (4), w2 (3)
SL = {"r": slice(0, 3), "v": slice(3, 6), "q1": slice(6, 10), "w1": slice(10, 13),
      "h1": slice(13, 16), "q2": slice(16, 20), "w2": slice(20, 23)}  # fmt: skip


def random_initial_states(n: int, cfg: DockingConfig, gen: torch.Generator) -> torch.Tensor:
    def u(*shape):
        return torch.rand(*shape, generator=gen, dtype=torch.float64)

    axis = torch.tensor(cfg.approach_axis, dtype=torch.float64)
    # direction uniform in a cone around the axis
    cos_max = math.cos(math.radians(cfg.cone_deg))
    ct = 1 - u(n) * (1 - cos_max)
    ph = 2 * math.pi * u(n)
    st = torch.sqrt(1 - ct**2)
    e1 = torch.linalg.cross(axis, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))
    if e1.norm() < 1e-9:
        e1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    e1 = e1 / e1.norm()
    e2 = torch.linalg.cross(axis, e1)
    d = cfg.d0_range[0] + (cfg.d0_range[1] - cfg.d0_range[0]) * u(n)
    side = torch.cos(ph)[:, None] * e1 + torch.sin(ph)[:, None] * e2
    r = d[:, None] * (ct[:, None] * axis + st[:, None] * side)

    def rand_rot(max_deg):
        v = torch.randn(n, 3, generator=gen, dtype=torch.float64)
        v = v / v.norm(dim=-1, keepdim=True) * math.radians(max_deg) * u(n)[:, None]
        return axis_angle_quat(v)

    x = torch.zeros(n, 23, dtype=torch.float64)
    x[:, SL["r"]] = r
    x[:, SL["q1"]] = rand_rot(cfg.att0_target_deg)
    x[:, SL["q2"]] = rand_rot(cfg.att0_deg)
    x[:, SL["w1"]] = cfg.omega_o * torch.tensor([0.0, 0.0, 1.0]) + cfg.rate0 * (2 * u(n, 3) - 1)
    x[:, SL["w2"]] = cfg.omega_o * torch.tensor([0.0, 0.0, 1.0]) + cfg.rate0 * (2 * u(n, 3) - 1)
    return x


# ---------------------------------------------------------------- dynamics


def _cw_accel(r: torch.Tensor, v: torch.Tensor, w: float) -> torch.Tensor:
    """Hill/CW accelerations without the control input (Appendix B)."""
    return torch.stack([2 * w * v[:, 1] + 3 * w * w * r[:, 0], -2 * w * v[:, 0],
                        -w * w * r[:, 2]], -1)  # fmt: skip


def _relative_pose(x: torch.Tensor, t: float, cfg: DockingConfig):
    R1, R2 = quat_to_mat(x[:, SL["q1"]]), quat_to_mat(x[:, SL["q2"]])
    RIH = R_IH(t, cfg.omega_o, x.shape[0])
    r_b1 = torch.einsum("bqp,bqs,bs->bp", R1, RIH, x[:, SL["r"]])  # R1ᵀ R_IH r
    C = R1.transpose(1, 2) @ R2  # C^{1/2}
    return R1, R2, RIH, r_b1, C


def rhs(x, t, cfg: DockingConfig, plant_G: GFn, amps, tau_rw):
    """Time derivative of the state for fixed amplitudes amps = (s1, c1, s2, c2) [A·m²]
    and reaction-wheel torque tau_rw (body 1)."""
    R1, R2, RIH, r_b1, C = _relative_pose(x, t, cfg)
    u2 = averaged_wrench(plant_G(r_b1, C), *amps)  # on the chaser, frame 1
    u1 = reaction(u2, r_b1)  # on the target, frame 1
    f_H = torch.einsum("bqp,bqs,bs->bp", RIH, R1, u2[:, :3])  # R_IHᵀ R1 f
    J = cfg.inertia
    w1, w2, h1 = x[:, SL["w1"]], x[:, SL["w2"]], x[:, SL["h1"]]
    tau2 = torch.einsum("bqp,bq->bp", C, u2[:, 3:])  # to body 2
    dx = torch.zeros_like(x)
    dx[:, SL["r"]] = x[:, SL["v"]]
    dx[:, SL["v"]] = _cw_accel(x[:, SL["r"]], x[:, SL["v"]], cfg.omega_o) + 2 * f_H / cfg.mass
    dx[:, SL["w1"]] = (u1[:, 3:] - tau_rw - torch.linalg.cross(w1, J * w1 + h1)) / J
    dx[:, SL["h1"]] = tau_rw
    dx[:, SL["w2"]] = (tau2 - torch.linalg.cross(w2, J * w2)) / J
    zero = torch.zeros_like(w1[:, :1])
    dx[:, SL["q1"]] = 0.5 * quat_mul(x[:, SL["q1"]], torch.cat([zero, w1], -1))
    dx[:, SL["q2"]] = 0.5 * quat_mul(x[:, SL["q2"]], torch.cat([zero, w2], -1))
    return dx


# ---------------------------------------------------------------- reference and control


def _hermite(p0, v0, p1, T, t):
    """Cubic Hermite from (p0, v0) at 0 to (p1, 0) at T: position, velocity, accel."""
    if t >= T:
        return p1, torch.zeros_like(p1), torch.zeros_like(p1)
    s = t / T
    h00, h10, h01 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2
    d00, d10, d01 = (6 * s**2 - 6 * s) / T, (3 * s**2 - 4 * s + 1) / T, (-6 * s**2 + 6 * s) / T
    a00, a10, a01 = (12 * s - 6) / T**2, (6 * s - 4) / T**2, (-12 * s + 6) / T**2
    p = h00 * p0 + h10 * T * v0 + h01 * p1
    v = d00 * p0 + d10 * T * v0 + d01 * p1
    a = a00 * p0 + a10 * T * v0 + a01 * p1
    return p, v, a


def _smooth(t, T):
    """Cubic time scaling s(t) from 0 to 1 and its derivative."""
    if t >= T:
        return 1.0, 0.0
    s = t / T
    return 3 * s**2 - 2 * s**3, (6 * s - 6 * s**2) / T


def _att_torque(R, w, R_ref, w_ref_I, wn, J):
    """PD attitude torque (body): J(−k_p e_R − k_d (ω − Rᵀ ω_ref)) + ω × Jω."""
    e = 0.5 * _vee(R_ref.transpose(1, 2) @ R - R.transpose(1, 2) @ R_ref)
    w_ref_b = torch.einsum("bqp,bq->bp", R, w_ref_I)
    return J * (-(wn**2) * e - 2 * wn * (w - w_ref_b)) + torch.linalg.cross(w, J * w)


def _vee(S):
    return torch.stack([S[:, 2, 1], S[:, 0, 2], S[:, 1, 0]], -1)


@dataclass
class Result:
    t: torch.Tensor
    dist: torch.Tensor  # (steps+1, B) distance between coil centers
    pos_err: torch.Tensor  # (steps+1, B) ‖r − r_final‖
    att_err_deg: torch.Tensor  # (steps+1, B) chaser attitude error w.r.t. its final goal
    amp_max: torch.Tensor  # (steps, B) largest chaser amplitude before scaling [A]
    wrench_err: torch.Tensor  # (steps, B) ‖u_plant − u_cmd‖ / ‖u_cmd‖ at the control instant
    ctrl_time: float  # seconds spent in the controller's model of G
    summary: dict


def simulate(init: torch.Tensor, cfg: DockingConfig, ctrl_G: GFn, plant_G: GFn, log=None) -> Result:
    """Simulate a batch of initial states. ctrl_G is the controller's model of G
    (far-field, exact or learned), plant_G the model used to integrate (exact)."""
    B = init.shape[0]
    x = init.clone()
    J, w_o = cfg.inertia, cfg.omega_o
    axis = torch.tensor(cfg.approach_axis, dtype=torch.float64)
    r_final = (cfg.d_final * axis).expand(B, 3)
    r0, v0 = x[:, SL["r"]].clone(), x[:, SL["v"]].clone()
    d0 = r0.norm(dim=-1)
    # chaser attitude goal: aligned with H (same as the target's goal)
    phi0 = rot_log(R_IH(0.0, w_o, B).transpose(1, 2) @ quat_to_mat(x[:, SL["q2"]]))
    z = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    steps = int(round(cfg.t_end / cfg.dt))
    dist, pos_err, att_err, amp_max, werr = [], [], [], [], []
    ctrl_time = 0.0

    def record(x, t):
        RIH = R_IH(t, w_o, B)
        dist.append(x[:, SL["r"]].norm(dim=-1))
        pos_err.append((x[:, SL["r"]] - r_final).norm(dim=-1))
        Rrel = RIH.transpose(1, 2) @ quat_to_mat(x[:, SL["q2"]])
        att_err.append(torch.rad2deg(rot_log(Rrel).norm(dim=-1)))

    record(x, 0.0)
    for k in range(steps):
        t = k * cfg.dt
        R1, R2, RIH, r_b1, C = _relative_pose(x, t, cfg)
        # position: PD around the spline, CW terms cancelled; relative accel = 2 f / m
        p, v, a = _hermite(r0, v0, r_final, cfg.t_ref, t)
        rr, vv = x[:, SL["r"]], x[:, SL["v"]]
        acc = a + cfg.wn_pos**2 * (p - rr) + 2 * cfg.wn_pos * (v - vv)
        f_H = cfg.mass / 2 * (acc - _cw_accel(rr, vv, w_o))
        f_1 = torch.einsum("bqp,bqs,bs->bp", R1, RIH, f_H)  # R1ᵀ R_IH f
        # chaser attitude
        s, ds = _smooth(t, cfg.t_ref)
        R2_ref = RIH @ rot_exp((1 - s) * phi0)
        w2_ref = w_o * z + torch.einsum("bpq,bq->bp", RIH, -ds * phi0)
        tau2_b = _att_torque(R2, x[:, SL["w2"]], R2_ref, w2_ref, cfg.wn_att, J)
        tau2_1 = torch.einsum("bpq,bq->bp", C, tau2_b)
        u_cmd = torch.cat([f_1, tau2_1], -1)
        # target: reaction wheels hold the H-aligned attitude. With J ω̇ = τ_mag − τ_RW
        # − ω × (Jω + h), the wheel torque τ_RW = −J·PD − ω × (Jω + h) (τ_mag unknown)
        w1 = x[:, SL["w1"]]
        pd1 = _att_torque(R1, w1, RIH, (w_o * z).expand(B, 3), cfg.wn_att, J)
        pd1 = pd1 - torch.linalg.cross(w1, J * w1)
        tau_rw = -pd1 - torch.linalg.cross(w1, J * w1 + x[:, SL["h1"]])
        # currents: target law (Assumption 3), chaser by eq. (7)
        eta = x[:, SL["r"]].norm(dim=-1) / d0
        s1, c1 = target_amplitudes(eta, cfg.c_amp0)
        s1, c1 = s1 * cfg.mu_per_amp, c1 * cfg.mu_per_amp
        tc = time.perf_counter()
        Gc = ctrl_G(r_b1, C)
        ctrl_time += time.perf_counter() - tc
        s2, c2 = allocate(Gc, s1, c1, u_cmd)
        amp = torch.cat([s2, c2], -1).abs().amax(-1) / cfg.mu_per_amp
        scale = (cfg.c_max / amp).clamp(max=1.0)[:, None]
        s2, c2 = s2 * scale, c2 * scale
        amps = (s1, c1, s2, c2)
        amp_max.append(amp)
        u_true = averaged_wrench(plant_G(r_b1, C), *amps)
        werr.append((u_true - u_cmd).norm(dim=-1) / u_cmd.norm(dim=-1).clamp(min=1e-30))
        # RK4 with the amplitudes held over the step
        h = cfg.dt
        k1 = rhs(x, t, cfg, plant_G, amps, tau_rw)
        k2 = rhs(x + h / 2 * k1, t + h / 2, cfg, plant_G, amps, tau_rw)
        k3 = rhs(x + h / 2 * k2, t + h / 2, cfg, plant_G, amps, tau_rw)
        k4 = rhs(x + h * k3, t + h, cfg, plant_G, amps, tau_rw)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        for q in ("q1", "q2"):
            x[:, SL[q]] = x[:, SL[q]] / x[:, SL[q]].norm(dim=-1, keepdim=True)
        record(x, t + h)
        if log is not None and (k + 1) % 500 == 0:
            log(f"t = {t + h:.0f} s, min distance {torch.stack(dist).min():.4f} m")

    res = Result(
        t=torch.arange(steps + 1, dtype=torch.float64) * cfg.dt,
        dist=torch.stack(dist), pos_err=torch.stack(pos_err), att_err_deg=torch.stack(att_err),
        amp_max=torch.stack(amp_max), wrench_err=torch.stack(werr), ctrl_time=ctrl_time,
        summary={},
    )  # fmt: skip
    res.summary = summarize(res, cfg)
    return res


def summarize(res: Result, cfg: DockingConfig) -> dict:
    collided = (res.dist.nan_to_num(0.0) < 2 * cfg.a).any(0)
    final_pos = res.pos_err[-1].nan_to_num(float("inf"))
    final_att = res.att_err_deg[-1].nan_to_num(float("inf"))
    success = ~collided & (final_pos < cfg.tol_pos) & (final_att < cfg.tol_att_deg)
    return {
        "n": int(res.dist.shape[1]),
        "success": int(success.sum()),
        "collided": int(collided.sum()),
        "success_mask": success.tolist(),
        "min_distance": res.dist.nan_to_num(0.0).min(0).values.tolist(),
        "final_pos_err": final_pos.tolist(),
        "final_att_err_deg": final_att.tolist(),
        "max_amp": res.amp_max.max(0).values.tolist(),
        "saturated_fraction": float((res.amp_max > cfg.c_max).double().mean()),
        "median_wrench_err": float(res.wrench_err.nan_to_num(float("inf")).median()),
        "ctrl_time_per_step": res.ctrl_time / res.amp_max.shape[0],
    }
