"""Platform IK backend adapter for vr_pose_bridge with optional 6D calibration.

Bridges ``vr_pose_bridge``'s 14-axis teleoperation contract (``TeleopIKConfig``,
``TeleopIKInput``, ``TeleopIKResult``, ``IKCommand``) onto the unified
``platform_ik`` Pinocchio LM solver (``GeneralPositionIK``) and optional
``CalibrationProfile`` compensation.

All existing hard joint-limit, feedback-step, and last-command continuity
guards are preserved identically at the output boundary.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pinocchio as pin

from teleop_ik_core import (
    _URDF_PATH,
    clip_to_limits,
    ensure_cartesian_pose,
    ensure_vector,
    joint_limit_arrays,
    selected_control_sides,
    strict_bounded_arm_q,
)
from teleop_ik_types import IKCommand, TeleopIKConfig, TeleopIKInput, TeleopIKResult

_LEFT_EE_OFFSET = np.array([0.025, -0.07, -0.21], dtype=float)
_RIGHT_EE_OFFSET = np.array([0.025, 0.07, -0.21], dtype=float)


def _import_platform_ik():
    """Import ``platform_ik`` (``ik`` package) from installed env or sibling checkout."""
    try:
        import ik
        return ik
    except ImportError:
        pass

    candidates: list[Path] = []
    env_root = os.environ.get("PLATFORM_IK_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend(
        [
            repo_root.parent / "platform_ik" / "main",
            repo_root.parent / "platform_ik",
        ]
    )
    for path in candidates:
        if (path / "ik" / "__init__.py").is_file():
            resolved = str(path)
            if resolved not in sys.path:
                sys.path.insert(0, resolved)
            import ik
            return ik

    raise ImportError(
        "Unable to import platform_ik ('ik' package). Install platform-ik or set "
        "PLATFORM_IK_ROOT to your platform_ik checkout (e.g. D:/platform_ik/main)."
    )


def build_walker_robot_config(config: TeleopIKConfig, *, urdf_path: Path = _URDF_PATH):
    """Build a platform_ik RobotConfig matching walker_tienkung_ei's 14-axis arm frames."""
    ik = _import_platform_ik()
    if len(config.joint_names) != 14:
        raise ValueError("PlatformArmIK expects the 14-axis dual-arm joint schema")
    nominal = {}
    if config.home_q is not None:
        home = ensure_vector(config.home_q, 14, "home_q")
        nominal = {name: float(val) for name, val in zip(config.joint_names, home)}
    return ik.RobotConfig(
        urdf_path=Path(urdf_path),
        base_frame="pelvis",
        end_effectors=(
            ik.EndEffectorConfig(
                name="left",
                frame_name=config.left_frame_name,
                parent_joint="wrist_roll_l_joint",
                tool_offset=ik.Pose(position=_LEFT_EE_OFFSET.copy(), rotation=np.eye(3)),
                active_joints=tuple(config.joint_names[:7]),
            ),
            ik.EndEffectorConfig(
                name="right",
                frame_name=config.right_frame_name,
                parent_joint="wrist_roll_r_joint",
                tool_offset=ik.Pose(position=_RIGHT_EE_OFFSET.copy(), rotation=np.eye(3)),
                active_joints=tuple(config.joint_names[7:]),
            ),
        ),
        nominal_positions=nominal,
    )


class PlatformArmIK:
    """Drop-in 100 Hz dual-arm Cartesian IK backend powered by ``platform_ik``."""

    def __init__(
        self,
        config: TeleopIKConfig,
        *,
        calibration_profile: Any = None,
        urdf_path: Path = _URDF_PATH,
    ) -> None:
        ik = _import_platform_ik()
        self._ik = ik
        self.config = config
        self.urdf_path = Path(urdf_path)
        self.robot_config = build_walker_robot_config(config, urdf_path=self.urdf_path)
        self.kinematics = ik.RobotKinematics(self.robot_config)
        # Map config.joint_names order <-> kinematics.active_joint_names order
        kin_index = {name: i for i, name in enumerate(self.kinematics.active_joint_names)}
        self._cfg_to_kin = np.asarray([kin_index[name] for name in config.joint_names], dtype=int)
        self._kin_to_cfg = np.argsort(self._cfg_to_kin)

        self.joint_limits = self._resolve_joint_limits()
        if config.home_q is None:
            self.home_q = clip_to_limits(np.zeros(14, dtype=float), self.joint_limits)
        else:
            self.home_q = clip_to_limits(ensure_vector(config.home_q, 14, "home_q"), self.joint_limits)

        ori_weight = 10.0 * float(config.orientation_weight) if config.task_mode == "pose" else 0.0
        pos_cfg = ik.PositionIKConfig(
            backend="lm",
            max_iterations=max(int(config.max_iterations), 14),
            max_restarts=0,
            proximal_fallback=False,
            pos_tolerance=min(float(config.position_convergence_threshold), 2e-4),
            ori_tolerance=5e-4 if config.task_mode == "pose" else 1e6,
            pos_weight=100.0 * float(config.position_weight),
            ori_weight=ori_weight,
            damping_init=max(float(config.damping) * 0.02, 1e-4),
            posture_weight=max(float(config.nullspace_gain) * 0.01, 1e-4),
            smooth_weight=1e-3,
            trust_region_step="auto",
        )
        self._solver = ik.GeneralPositionIK(self.robot_config, pos_cfg, kinematics=self.kinematics)
        self.calibration = None
        if calibration_profile is not None:
            self.set_calibration_profile(calibration_profile)

    def _resolve_joint_limits(self) -> list[tuple[float, float]]:
        lo = self.kinematics.lower_limits[self._cfg_to_kin]
        hi = self.kinematics.upper_limits[self._cfg_to_kin]
        resolved: list[tuple[float, float]] = []
        for idx in range(14):
            low, high = float(lo[idx]), float(hi[idx])
            if self.config.joint_limits is not None:
                c_low, c_high = self.config.joint_limits[idx]
                low = max(low, float(c_low))
                high = min(high, float(c_high))
            if not np.isfinite(low) or not np.isfinite(high) or low > high:
                raise ValueError(f"Invalid joint limits at index {idx}: ({low}, {high})")
            resolved.append((low, high))
        return resolved

    def _to_kin_q(self, q_cfg: np.ndarray) -> np.ndarray:
        out = np.empty(14, dtype=float)
        out[self._cfg_to_kin] = q_cfg
        return out

    def _to_cfg_q(self, q_kin: np.ndarray) -> np.ndarray:
        return np.asarray(q_kin[self._cfg_to_kin], dtype=float)

    def set_home_q(self, home_q: np.ndarray) -> None:
        self.home_q = clip_to_limits(ensure_vector(home_q, 14, "home_q"), self.joint_limits)
        self.kinematics.nominal_q[:] = self._to_kin_q(self.home_q)

    def set_calibration_profile(self, profile: Any) -> None:
        if profile is None:
            self.calibration = None
            return
        if isinstance(profile, (str, Path)):
            loaded = self._ik.CalibrationProfile.load(profile, kinematics=self.kinematics)
        else:
            if profile.config_fingerprint != self.kinematics.config_fingerprint():
                raise ValueError("CalibrationProfile fingerprint does not match walker URDF kinematics")
            loaded = profile
        self.calibration = loaded

    def end_effector_poses(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute left/right 4x4 TCP transforms (physical poses when calibrated)."""
        q_safe = clip_to_limits(ensure_vector(q, 14, "q"), self.joint_limits)
        q_kin = self._to_kin_q(q_safe)
        if self.calibration is not None:
            poses = self.calibration.forward_physical_kinematics(
                q_kin, self.kinematics, ee_names=("left", "right")
            )
        else:
            poses = self.kinematics.forward_kinematics(q_kin, ee_names=("left", "right"))
        return poses["left"].to_matrix(), poses["right"].to_matrix()

    def solve_cartesian(self, ik_input: TeleopIKInput) -> TeleopIKResult:
        """Bounded 100 Hz Cartesian IK via platform_ik with optional 6D calibration."""
        if self.config.task_mode not in {"pose", "position_only"}:
            raise ValueError("Cartesian task_mode must be pose or position_only")
        sides = selected_control_sides(ik_input.control_side)
        stamp = float(ik_input.timestamp)
        if not np.isfinite(stamp):
            raise ValueError("Cartesian timestamp must be finite")
        if ik_input.current_waist_position is not None:
            waist = np.asarray(ik_input.current_waist_position, dtype=float)
            if waist.shape != () or not np.isfinite(waist):
                raise ValueError("Cartesian optional waist feedback must be a finite scalar")

        targets_mat = {
            "left": ensure_cartesian_pose(ik_input.target_pose_l, "left target"),
            "right": ensure_cartesian_pose(ik_input.target_pose_r, "right target"),
        }
        lower, upper = joint_limit_arrays(self.joint_limits, 14)
        current = strict_bounded_arm_q(ik_input.current_q, lower, upper, "current_q")
        reference = (
            current.copy()
            if ik_input.last_q_cmd is None
            else strict_bounded_arm_q(ik_input.last_q_cmd, lower, upper, "last_q_cmd")
        )
        active = np.arange(14) if len(sides) == 2 else np.arange(7) + (0 if sides[0] == "left" else 7)
        step = float(self.config.max_joint_delta_per_step)
        output_lower = np.maximum.reduce((lower, current - step, reference - step))
        output_upper = np.minimum.reduce((upper, current + step, reference + step))
        if np.any(output_lower[active] > output_upper[active]):
            raise ValueError("Cartesian feedback and last-command safety bounds do not overlap")

        active_targets = {
            side: self._ik.Pose.from_matrix(targets_mat[side]) for side in sides
        }
        q_init_kin = self._to_kin_q(current)
        if self.calibration is not None:
            res = self._solver.solve_calibrated(
                active_targets,
                self.calibration,
                q_init=q_init_kin,
                max_step_rad=step,
            )
        else:
            res = self._solver.solve(
                active_targets,
                q_init=q_init_kin,
                max_step_rad=step,
            )

        proposed = self._to_cfg_q(res.q)
        safe_reference = np.clip(reference[active], output_lower[active], output_upper[active])
        bounded = np.clip(proposed[active], output_lower[active], output_upper[active])
        q_out = current.copy()
        alpha = float(self.config.smoothing_alpha)
        q_out[active] = alpha * bounded + (1.0 - alpha) * safe_reference
        q_out[active] = np.clip(q_out[active], output_lower[active], output_upper[active])
        limited = bool(
            np.any(proposed[active] < lower[active])
            or np.any(proposed[active] > upper[active])
            or not np.allclose(q_out[active], proposed[active], atol=1e-12)
        )

        pose_l, pose_r = self.end_effector_poses(q_out)
        actual_by_side = {"left": pose_l, "right": pose_r}
        residuals: dict[str, dict[str, float]] = {}
        weighted_sq = 0.0
        pose_mode = self.config.task_mode == "pose"
        for side in sides:
            tgt = targets_mat[side]
            act = actual_by_side[side]
            pos_err = tgt[:3, 3] - act[:3, 3]
            ori_err = pin.log3(tgt[:3, :3] @ act[:3, :3].T)
            pos_norm = float(np.linalg.norm(pos_err))
            ori_norm = float(np.linalg.norm(ori_err))
            residuals[side] = {
                "position_error_m": pos_norm,
                "orientation_error_rad": ori_norm,
            }
            weighted_sq += float(pos_err @ pos_err) * float(self.config.position_weight) ** 2
            if pose_mode:
                weighted_sq += float(ori_err @ ori_err) * float(self.config.orientation_weight) ** 2
        weighted_norm = float(np.sqrt(weighted_sq))
        converged = weighted_norm <= float(self.config.position_convergence_threshold)

        command = IKCommand(
            timestamp=stamp,
            control_side=ik_input.control_side,
            joint_names=list(self.config.joint_names),
            motor_ids=list(self.config.motor_ids),
            positions=q_out,
            meta={
                "solver": "platform_ik_lm",
                "calibrated": bool(self.calibration is not None),
                "task_mode": self.config.task_mode,
                "iterations": int(res.iterations),
                "solve_time_ms": float(res.solve_time_s * 1000.0),
                "limited": limited,
                "weighted_error_norm": weighted_norm,
                "error_norm": weighted_norm,
                "convergence_threshold": float(self.config.position_convergence_threshold),
                "residual_by_side": residuals,
                "feedback_command_error": float(np.linalg.norm(current[active] - reference[active])),
                "joint_limits_source": "urdf" if self.config.joint_limits is None else "urdf_config_intersection",
                "safety": "urdf_limits+feedback_step+last_command_step",
            },
        )
        return TeleopIKResult(
            command=command,
            converged=converged,
            error_norm=weighted_norm,
            iteration_count=int(res.iterations),
            limited=limited,
            reason="ok" if converged else "limited" if limited else "iteration_budget",
        )

    def solve(self, ik_input: TeleopIKInput) -> TeleopIKResult:
        return self.solve_cartesian(ik_input)
