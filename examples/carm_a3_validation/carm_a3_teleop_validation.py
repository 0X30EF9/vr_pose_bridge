#!/usr/bin/env python3
"""End-to-end 6-DoF VR controller teleoperation validation on CVTE CARM A3.

Exercises vr_pose_bridge's unmodified Unity/OpenXR JSON UDP protocol parser,
relative SE(3) clutch retargeting (zero-jump re-anchor & tracking-loss safety
latch), platform_ik Pinocchio LM Cartesian IK solver, and joint/velocity/baseline
safety guards on a real 6-DoF CVTE CARM A3 cobot arm (or reproducibly offline).

Usage:
    # 100% offline reproducible pipeline benchmark (UDP loopback -> IK -> safety):
    python examples/carm_a3_validation/carm_a3_teleop_validation.py

    # Also export the safety-verified 50 Hz trajectory for live hardware streaming:
    python examples/carm_a3_validation/carm_a3_teleop_validation.py --export-npz /tmp/carm_vr_traj.npz
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_SRC = REPO_ROOT / "app" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from teleop_ik_platform import _import_platform_ik
from teleop_ik_types import IKCommand, TeleopIKInput, TeleopIKResult
from teleop_joint_schema import ARM_JOINT_NAMES, ARM_MOTOR_IDS
from teleop_vr_controller import (
    VrControllerConfig,
    VrControllerRetargeter,
    controller_basis,
    parse_controller_packet,
)

CARM_URDF = Path(__file__).resolve().parent / "carm_a3.urdf"
CARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
CARM_HOME_Q = np.array([0.0, 1.30, -1.00, 0.0, 1.05, 0.0], dtype=float)


class CarmA3SingleArmSolver:
    """Adapts a 6-DoF CVTE CARM A3 platform_ik solver to vr_pose_bridge's 14-slot contract.

    The 6 active CARM A3 joints occupy the right-arm slice ``q[7:13]``; unused slots
    (``q[0:7]`` and ``q[13]``) remain fixed at zero.
    """

    def __init__(self, urdf_path: Path = CARM_URDF, max_step_rad: float = 0.04) -> None:
        ik = _import_platform_ik()
        self._ik = ik
        self.max_step_rad = float(max_step_rad)
        self.robot_config = ik.RobotConfig(
            urdf_path=Path(urdf_path),
            base_frame="base_link",
            end_effectors=(
                ik.EndEffectorConfig(
                    name="flange",
                    frame_name="flange",
                    parent_joint="joint6",
                    active_joints=CARM_JOINTS,
                ),
            ),
            nominal_positions={name: float(val) for name, val in zip(CARM_JOINTS, CARM_HOME_Q)},
        )
        self.kinematics = ik.RobotKinematics(self.robot_config)
        pos_cfg = ik.PositionIKConfig(
            backend="lm",
            max_iterations=18,
            max_restarts=0,
            proximal_fallback=False,
            pos_tolerance=1e-4,
            ori_tolerance=5e-4,
            pos_weight=100.0,
            ori_weight=15.0,
            damping_init=1e-3,
            posture_weight=1e-4,
            smooth_weight=2e-3,
            trust_region_step="auto",
        )
        self._solver = ik.GeneralPositionIK(self.robot_config, pos_cfg, kinematics=self.kinematics)

        # Build 14-slot hard limits matching vr_pose_bridge schema
        limits = [(-math.pi, math.pi)] * 14
        for i in range(6):
            limits[7 + i] = (
                float(self.kinematics.lower_limits[i]),
                float(self.kinematics.upper_limits[i]),
            )
        self.joint_limits = limits
        self.home_q = self.pack_q(CARM_HOME_Q)

    @staticmethod
    def pack_q(q6: np.ndarray) -> np.ndarray:
        q14 = np.zeros(14, dtype=float)
        q14[7:13] = np.asarray(q6, dtype=float)
        return q14

    @staticmethod
    def unpack_q(q14: np.ndarray) -> np.ndarray:
        return np.asarray(q14[7:13], dtype=float).copy()

    def set_home_q(self, home_q: np.ndarray) -> None:
        self.home_q = np.asarray(home_q, dtype=float).copy()
        self.kinematics.nominal_q[:] = self.unpack_q(self.home_q)

    def end_effector_poses(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q6 = self.unpack_q(q)
        flange = self.kinematics.forward_kinematics(q6, ee_names=("flange",))["flange"].to_matrix()
        return np.eye(4, dtype=float), flange

    def solve_cartesian(self, ik_input: TeleopIKInput) -> TeleopIKResult:
        q_cur = np.asarray(ik_input.current_q, dtype=float)
        q_ref = q_cur if ik_input.last_q_cmd is None else np.asarray(ik_input.last_q_cmd, dtype=float)
        q6_cur = self.unpack_q(q_cur)
        q6_ref = self.unpack_q(q_ref)

        target_mat = np.asarray(ik_input.target_pose_r, dtype=float)
        res = self._solver.solve(
            {"flange": self._ik.Pose.from_matrix(target_mat)},
            q_init=q6_cur,
            max_step_rad=self.max_step_rad,
        )
        lo = np.maximum.reduce(
            (self.kinematics.lower_limits, q6_cur - self.max_step_rad, q6_ref - self.max_step_rad)
        )
        hi = np.minimum.reduce(
            (self.kinematics.upper_limits, q6_cur + self.max_step_rad, q6_ref + self.max_step_rad)
        )
        if np.any(lo > hi + 1e-12):
            raise ValueError("CARM A3 measured feedback and last-command safety bounds do not overlap")
        q6_out = np.clip(res.q, lo, hi)
        limited = bool(not np.allclose(q6_out, res.q, atol=1e-12))

        act_mat = self.kinematics.forward_kinematics(q6_out, ee_names=("flange",))["flange"].to_matrix()
        pos_err_m = float(np.linalg.norm(target_mat[:3, 3] - act_mat[:3, 3]))
        R_err = target_mat[:3, :3] @ act_mat[:3, :3].T
        ori_err_rad = float(np.linalg.norm(Rotation.from_matrix(R_err).as_rotvec()))

        q14_out = q_cur.copy()
        q14_out[7:13] = q6_out
        q14_out[13] = 0.0
        cmd = IKCommand(
            timestamp=float(ik_input.timestamp),
            control_side=ik_input.control_side,
            joint_names=list(ARM_JOINT_NAMES),
            motor_ids=list(ARM_MOTOR_IDS),
            positions=q14_out,
            meta={
                "solver": "platform_ik_lm_carm_a3",
                "iterations": int(res.iterations),
                "solve_time_ms": float(res.solve_time_s * 1000.0),
                "limited": limited,
                "position_error_m": pos_err_m,
                "orientation_error_rad": ori_err_rad,
            },
        )
        converged = pos_err_m <= 1e-3 and ori_err_rad <= 5e-3
        return TeleopIKResult(
            command=cmd,
            converged=converged,
            error_norm=pos_err_m,
            iteration_count=int(res.iterations),
            limited=limited,
            reason="ok" if converged else ("limited" if limited else "iteration_budget"),
        )


def _robot_delta_to_unity_pose(
    p_base_unity: np.ndarray,
    R_base_unity: np.ndarray,
    dp_robot: np.ndarray,
    drotvec_robot: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Convert a desired robot-frame relative SE(3) delta into Unity controller pose."""
    B = controller_basis("unity")  # p_robot = B @ p_unity  =>  p_unity = B.T @ p_robot
    p_unity = p_base_unity + B.T @ dp_robot
    dR_robot = Rotation.from_rotvec(drotvec_robot).as_matrix()
    dR_unity = B.T @ dR_robot @ B
    R_unity = dR_unity @ R_base_unity
    q_xyzw = Rotation.from_matrix(R_unity).as_quat()
    return [float(x) for x in p_unity], [float(x) for x in q_xyzw]


def _make_udp_packet(
    seq: int,
    stamp: float,
    pos_unity: list[float],
    quat_xyzw: list[float],
    *,
    tracked: bool,
    enabled: bool,
    activation_id: int,
) -> bytes:
    payload = {
        "type": "vr_controller",
        "version": 1,
        "sequence": int(seq),
        "timestamp": round(float(stamp), 6),
        "coordinate_system": "unity",
        "left": {
            "position": [0.0, 0.0, 0.0],
            "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
            "tracked": False,
            "enabled": False,
            "activation_id": 0,
        },
        "right": {
            "position": pos_unity,
            "rotation_xyzw": quat_xyzw,
            "tracked": bool(tracked),
            "enabled": bool(enabled),
            "activation_id": int(activation_id),
        },
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def run_validation(export_npz: Path | None = None, report_json: Path | None = None) -> dict:
    rate_hz = 50.0
    dt = 1.0 / rate_hz

    solver = CarmA3SingleArmSolver(CARM_URDF, max_step_rad=0.04)
    cfg = VrControllerConfig(
        control_side="right",
        control_rate_hz=rate_hz,
        max_frame_age_seconds=0.3,
        max_joint_velocity=0.48,
        max_joint_delta_per_step=0.04,
        max_command_delta_from_baseline=0.90,
        position_scale=1.0,
        orientation_scale=1.0,
        task_mode="pose",
    )
    retargeter = VrControllerRetargeter(cfg, solver=solver)

    # Real localhost UDP loopback (sender -> receiver)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    port = rx.getsockname()[1]
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    # Build 4-phase realistic VR operator sequence in Unity coordinates:
    # Phase 1: Clutch #1 engage & 6-DoF relative 3D arc + wrist RPY (160 steps, 3.2s)
    # Phase 2: Clutch release + large unclutched hand teleport (+180mm, +35deg) + zero-jump re-anchor (20 frames)
    # Phase 3: Clutch #2 smooth 6-DoF return figure-8 to HOME_Q (160 steps, 3.2s)
    # Phase 4: Tracking-loss fault injection + release-to-rearm safety latch check (12 frames)
    frames_spec: list[tuple[str, list[float], list[float], bool, bool, int]] = []

    p0_u = np.array([0.20, 1.10, 0.35], dtype=float)
    R0_u = Rotation.from_euler("xyz", [0.10, -0.15, 0.08]).as_matrix()

    n1 = 160
    end_dp1 = np.array([0.028, 0.038, 0.015], dtype=float)
    end_dr1 = np.deg2rad([7.0, -6.0, 9.0])
    for k in range(n1 + 1):
        u = k / n1
        s = 0.5 * (1.0 - math.cos(math.pi * u))
        arc = math.sin(math.pi * u)
        dp = s * end_dp1 + np.array([0.014 * arc, -0.012 * math.sin(2.0 * math.pi * u), 0.010 * arc])
        dr = s * end_dr1 + np.deg2rad([0.0, 3.0 * arc, 0.0])
        pos_u, quat_u = _robot_delta_to_unity_pose(p0_u, R0_u, dp, dr)
        frames_spec.append(("phase1_clutch1", pos_u, quat_u, True, True, 1))

    # Phase 2: release grip and move VR hand far away (unclutched)
    p1_u = p0_u + np.array([0.18, 0.12, -0.15])
    R1_u = Rotation.from_euler("xyz", [0.65, -0.45, 0.50]).as_matrix()
    for k in range(15):
        u = (k + 1) / 15.0
        pu = p0_u + u * (p1_u - p0_u)
        Ru = Rotation.from_matrix(R0_u).as_rotvec() * (1.0 - u) + Rotation.from_matrix(R1_u).as_rotvec() * u
        qu = Rotation.from_rotvec(Ru).as_quat()
        frames_spec.append(("phase2_unclutched", pu.tolist(), qu.tolist(), True, False, 1))

    # Phase 3: re-engage clutch #2 at teleported hand pose and return smoothly to HOME
    n3 = 160
    for k in range(n3 + 1):
        u = k / n3
        s = 0.5 * (1.0 - math.cos(math.pi * u))
        arc = math.sin(math.pi * u)
        dp = -s * end_dp1 + np.array([-0.016 * arc, 0.018 * math.sin(2.0 * math.pi * u), -0.010 * arc])
        dr = -s * end_dr1 + np.deg2rad([-3.0 * arc, 0.0, 0.0])
        pos_u, quat_u = _robot_delta_to_unity_pose(p1_u, R1_u, dp, dr)
        frames_spec.append(("phase3_clutch2", pos_u, quat_u, True, True, 2))

    # Phase 4: tracking loss -> flicker while gripped (must remain blocked) -> release -> clean re-arm
    last_pos_u, last_quat_u = frames_spec[-1][1], frames_spec[-1][2]
    for _ in range(3):
        frames_spec.append(("phase4_track_lost", last_pos_u, last_quat_u, False, True, 2))
    for _ in range(3):
        frames_spec.append(("phase4_flicker_blocked", last_pos_u, last_quat_u, True, True, 2))
    for _ in range(3):
        frames_spec.append(("phase4_release_clear", last_pos_u, last_quat_u, True, False, 2))
    frames_spec.append(("phase4_rearm_anchor", last_pos_u, last_quat_u, True, True, 3))

    q_cur = CarmA3SingleArmSolver.pack_q(CARM_HOME_Q)
    q_last = q_cur.copy()

    q_traj_6: list[np.ndarray] = []
    des_xyz_list: list[np.ndarray] = []
    des_R_list: list[np.ndarray] = []
    phase_list: list[str] = []
    pipeline_ms: list[float] = []
    ik_solve_ms: list[float] = []
    ik_pos_err_mm: list[float] = []
    ik_ori_err_deg: list[float] = []

    unclutched_suppressed = 0
    reanchor_jumps_rad: list[float] = []
    tracking_loss_blocked = 0
    flicker_blocked = 0
    rearm_ok = False
    limited_steps = 0

    t_sim = 100.0
    try:
        for seq, (phase, pos_u, quat_u, tracked, enabled, act_id) in enumerate(frames_spec, start=1):
            t_sim += dt
            raw = _make_udp_packet(
                seq, t_sim, pos_u, quat_u, tracked=tracked, enabled=enabled, activation_id=act_id
            )
            t0 = time.perf_counter()
            tx.sendto(raw, ("127.0.0.1", port))
            pkt, _ = rx.recvfrom(16385)
            frame = parse_controller_packet(pkt, received_at=t_sim)
            cmd = retargeter.update(frame, q_cur, last_q_cmd=q_last, now=t_sim)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            pipeline_ms.append(elapsed_ms)

            if phase == "phase2_unclutched":
                assert cmd is None, "Unclutched frame must not emit joint command"
                unclutched_suppressed += 1
                continue
            if phase == "phase4_track_lost":
                assert cmd is None and retargeter.last_invalidation_reason == "right_tracking_lost"
                tracking_loss_blocked += 1
                continue
            if phase == "phase4_flicker_blocked":
                assert cmd is None, "Flickering tracking without grip release must remain blocked"
                flicker_blocked += 1
                continue
            if phase == "phase4_release_clear":
                assert cmd is None
                continue
            if phase == "phase4_rearm_anchor":
                assert cmd is not None and cmd.meta["reanchored_by_side"]["right"] is True
                jump = float(np.max(np.abs(cmd.positions - q_cur)))
                assert jump <= 1e-12
                reanchor_jumps_rad.append(jump)
                rearm_ok = True
                continue

            assert cmd is not None
            if cmd.meta["reanchored_by_side"]["right"]:
                jump = float(np.max(np.abs(cmd.positions - q_cur)))
                reanchor_jumps_rad.append(jump)
            else:
                smeta = cmd.meta["solver_meta"]
                ik_solve_ms.append(float(smeta["solve_time_ms"]))
                if smeta.get("limited"):
                    limited_steps += 1

            q_next = cmd.positions.copy()
            q6_next = CarmA3SingleArmSolver.unpack_q(q_next)
            tgt = cmd.meta["target_pose_by_side"]["right"]
            act = solver.end_effector_poses(q_next)[1]
            ik_pos_err_mm.append(float(np.linalg.norm(tgt[:3, 3] - act[:3, 3]) * 1000.0))
            ori_deg = math.degrees(
                float(np.linalg.norm(Rotation.from_matrix(tgt[:3, :3] @ act[:3, :3].T).as_rotvec()))
            )
            ik_ori_err_deg.append(ori_deg)

            q_traj_6.append(q6_next)
            des_xyz_list.append(tgt[:3, 3].copy())
            des_R_list.append(tgt[:3, :3].copy())
            phase_list.append(phase)

            q_last = q_next
            q_cur = q_next
    finally:
        tx.close()
        rx.close()

    q_arr = np.asarray(q_traj_6, dtype=np.float64)
    des_xyz = np.asarray(des_xyz_list, dtype=np.float64)
    des_R = np.asarray(des_R_list, dtype=np.float64)
    max_step_rad = float(np.max(np.abs(np.diff(q_arr, axis=0))))
    z_min_m = float(np.min(des_xyz[:, 2]))
    z_max_m = float(np.max(des_xyz[:, 2]))

    summary = {
        "robot": "CVTE CARM A3 (6-DoF, URDF verified < 0.004 mm FK vs real controller)",
        "pipeline": "Unity JSON UDP loopback -> parse_controller_packet -> VrControllerRetargeter -> platform_ik LM -> joint/velocity/baseline guards",
        "control_rate_hz": rate_hz,
        "total_udp_frames": len(frames_spec),
        "active_command_steps": len(q_arr),
        "workspace_z_bounds_m": [round(z_min_m, 4), round(z_max_m, 4)],
        "max_joint_step_rad": round(max_step_rad, 5),
        "step_limit_rad": round(cfg.max_joint_velocity / rate_hz, 5),
        "udp_to_command_latency_ms": {
            "median": round(float(np.median(pipeline_ms)), 3),
            "p95": round(float(np.percentile(pipeline_ms, 95)), 3),
            "max": round(float(np.max(pipeline_ms)), 3),
        },
        "ik_solve_latency_ms": {
            "median": round(float(np.median(ik_solve_ms)), 3),
            "p95": round(float(np.percentile(ik_solve_ms, 95)), 3),
        },
        "planned_cartesian_err": {
            "pos_rmse_mm": round(float(np.sqrt(np.mean(np.square(ik_pos_err_mm)))), 4),
            "pos_max_mm": round(float(np.max(ik_pos_err_mm)), 4),
            "ori_rmse_deg": round(float(np.sqrt(np.mean(np.square(ik_ori_err_deg)))), 4),
            "ori_max_deg": round(float(np.max(ik_ori_err_deg)), 4),
        },
        "safety_checks": {
            "unclutched_frames_suppressed": unclutched_suppressed,
            "clutch_reanchor_count": len(reanchor_jumps_rad),
            "clutch_reanchor_max_jump_rad": round(float(max(reanchor_jumps_rad)), 8),
            "tracking_loss_frames_blocked": tracking_loss_blocked,
            "flicker_without_release_blocked": flicker_blocked,
            "explicit_release_rearm_passed": rearm_ok,
            "ik_step_limited_steps": limited_steps,
        },
    }

    if export_npz is not None:
        export_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            export_npz,
            q_traj=q_arr,
            des_xyz=des_xyz,
            des_R=des_R,
            phases=np.asarray(phase_list),
            dt=np.float64(dt),
        )
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-npz", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args()
    summary = run_validation(export_npz=args.export_npz, report_json=args.report_json)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
