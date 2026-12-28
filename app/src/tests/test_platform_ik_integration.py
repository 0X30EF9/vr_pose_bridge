"""Integration tests for PlatformArmIK + 6D CalibrationProfile inside vr_pose_bridge."""

from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
import pinocchio as pin

from teleop_ik_core import TeleopArmIK
from teleop_ik_platform import PlatformArmIK, _import_platform_ik
from teleop_ik_types import TeleopIKConfig, TeleopIKInput
from teleop_joint_schema import ARM_JOINT_NAMES, ARM_MOTOR_IDS
from teleop_vr_controller import (
    ControllerFrame,
    ControllerPose,
    VrControllerConfig,
    VrControllerRetargeter,
)


def _has_platform_ik() -> bool:
    try:
        _import_platform_ik()
        return True
    except ImportError:
        return False


def _make_config(task_mode: str = "pose", max_step: float = 0.06) -> TeleopIKConfig:
    return TeleopIKConfig(
        joint_names=list(ARM_JOINT_NAMES),
        motor_ids=list(ARM_MOTOR_IDS),
        task_mode=task_mode,
        control_dt=0.01,
        max_iterations=8,
        damping=0.04,
        max_joint_delta_per_step=max_step,
        smoothing_alpha=1.0,
        enable_local_log=False,
        log_to_console=False,
        show_model_load_progress=False,
        log_ik_result=False,
    )


@unittest.skipUnless(_has_platform_ik(), "platform_ik ('ik' package) not installed")
class PlatformIKIntegrationTests(unittest.TestCase):
    def test_fk_matches_teleop_arm_ik_exactly(self) -> None:
        cfg = _make_config()
        dls = TeleopArmIK(cfg)
        plat = PlatformArmIK(cfg)
        q = np.array([0.1, 0.25, -0.15, -0.6, 0.1, -0.1, 0.05, 0.12, -0.22, 0.14, -0.55, -0.08, 0.1, -0.05])
        l_dls, r_dls = dls.end_effector_poses(q)
        l_plat, r_plat = plat.end_effector_poses(q)
        np.testing.assert_allclose(l_plat, l_dls, atol=1e-11)
        np.testing.assert_allclose(r_plat, r_dls, atol=1e-11)

    def test_dual_arm_cartesian_and_safety_bounds(self) -> None:
        cfg = _make_config(max_step=0.04)
        plat = PlatformArmIK(cfg)
        q0 = np.array([0.0, 0.2, 0.0, -0.7, 0.0, 0.0, 0.0, 0.0, -0.2, 0.0, -0.7, 0.0, 0.0, 0.0])
        l0, r0 = plat.end_effector_poses(q0)
        tl = l0.copy()
        tr = r0.copy()
        tl[:3, 3] += np.array([0.012, -0.008, 0.010])
        tr[:3, 3] += np.array([0.010, 0.008, -0.008])

        res = plat.solve_cartesian(
            TeleopIKInput(
                timestamp=1.0,
                control_side="both",
                target_pose_l=tl,
                target_pose_r=tr,
                current_q=q0,
                last_q_cmd=q0,
            )
        )
        self.assertEqual(res.command.meta["solver"], "platform_ik_lm")
        self.assertLessEqual(float(np.max(np.abs(res.command.positions - q0))), 0.04 + 1e-9)
        self.assertLess(res.command.meta["residual_by_side"]["left"]["position_error_m"], 0.005)
        self.assertLess(res.command.meta["residual_by_side"]["right"]["position_error_m"], 0.005)

        # Inactive arm must stay untouched when solving left side only
        res_left = plat.solve_cartesian(
            TeleopIKInput(
                timestamp=1.01,
                control_side="left",
                target_pose_l=tl,
                target_pose_r=tr,
                current_q=q0,
                last_q_cmd=q0,
            )
        )
        np.testing.assert_allclose(res_left.command.positions[7:], q0[7:], atol=1e-12)

    def test_calibrated_dual_arm_teleop_eliminates_physical_tcp_error(self) -> None:
        cfg = _make_config(max_step=0.08)
        plat_uncal = PlatformArmIK(cfg)
        kin = plat_uncal.kinematics
        ik = plat_uncal._ik

        # Inject realistic dual-arm joint zero-offsets + 6D wrist tool mount misalignment
        b_left = np.array([0.014, -0.012, 0.010, -0.015, 0.011, -0.009, 0.0], dtype=float)
        b_right = np.array([-0.013, 0.011, -0.009, 0.014, -0.010, 0.008, 0.0], dtype=float)
        t_left = np.array([0.008, -0.006, 0.005], dtype=float)
        t_right = np.array([-0.007, 0.005, 0.006], dtype=float)
        w_left = np.array([0.020, -0.018, 0.014], dtype=float)
        w_right = np.array([-0.016, 0.021, -0.012], dtype=float)

        profile = ik.CalibrationProfile(
            robot_name="tiangong2pro",
            config_fingerprint=kin.config_fingerprint(),
            arms={
                "left": ik.ArmCalibration(
                    ee_name="left",
                    joint_names=tuple(ARM_JOINT_NAMES[:7]),
                    joint_offsets=b_left,
                    tool_translation=t_left,
                    tool_rotvec=w_left,
                    fixed_joint_indices=(6,),
                ),
                "right": ik.ArmCalibration(
                    ee_name="right",
                    joint_names=tuple(ARM_JOINT_NAMES[7:]),
                    joint_offsets=b_right,
                    tool_translation=t_right,
                    tool_rotvec=w_right,
                    fixed_joint_indices=(6,),
                ),
            },
        )
        with tempfile.TemporaryDirectory() as td:
            cal_path = Path(td) / "tiangong_cal.json"
            profile.save(cal_path)
            plat_cal = PlatformArmIK(cfg, calibration_profile=cal_path)

        # True physical FK simulator matching injected biases + tool mount
        def physical_poses(q_cmd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return plat_cal.end_effector_poses(q_cmd)

        q_start = np.array([0.05, 0.22, -0.05, -0.65, 0.05, -0.05, 0.0, 0.05, -0.22, 0.05, -0.65, -0.05, 0.05, 0.0])
        l_start, r_start = physical_poses(q_start)
        desired_l = l_start.copy()
        desired_r = r_start.copy()
        desired_l[:3, 3] += np.array([0.02, 0.01, 0.015])
        desired_r[:3, 3] += np.array([0.02, -0.01, 0.015])

        # Converge over 5 closed-loop control ticks
        q_uncal = q_start.copy()
        q_cal = q_start.copy()
        for k in range(5):
            r_u = plat_uncal.solve_cartesian(
                TeleopIKInput(1.0 + 0.01 * k, "both", desired_l, desired_r, q_uncal, q_uncal)
            )
            q_uncal = r_u.command.positions.copy()
            r_c = plat_cal.solve_cartesian(
                TeleopIKInput(1.0 + 0.01 * k, "both", desired_l, desired_r, q_cal, q_cal)
            )
            q_cal = r_c.command.positions.copy()

        pl_u, pr_u = physical_poses(q_uncal)
        pl_c, pr_c = physical_poses(q_cal)
        err_uncal_mm = max(
            float(np.linalg.norm(pl_u[:3, 3] - desired_l[:3, 3]) * 1000.0),
            float(np.linalg.norm(pr_u[:3, 3] - desired_r[:3, 3]) * 1000.0),
        )
        err_cal_mm = max(
            float(np.linalg.norm(pl_c[:3, 3] - desired_l[:3, 3]) * 1000.0),
            float(np.linalg.norm(pr_c[:3, 3] - desired_r[:3, 3]) * 1000.0),
        )
        ori_cal_deg = max(
            float(math.degrees(np.linalg.norm(pin.log3(desired_l[:3, :3] @ pl_c[:3, :3].T)))),
            float(math.degrees(np.linalg.norm(pin.log3(desired_r[:3, :3] @ pr_c[:3, :3].T)))),
        )
        self.assertGreater(err_uncal_mm, 8.0)
        self.assertLess(err_cal_mm, 0.5)
        self.assertLess(ori_cal_deg, 0.15)

    def test_vr_retargeter_100hz_latency_and_position_only(self) -> None:
        mapper = VrControllerRetargeter(
            VrControllerConfig(ik_backend="platform_ik", task_mode="pose", control_rate_hz=100.0)
        )
        q = np.array([0.0, 0.2, 0.0, -0.7, 0.0, 0.0, 0.0, 0.0, -0.2, 0.0, -0.7, 0.0, 0.0, 0.0])
        times_ms: list[float] = []
        for i in range(120):
            dx = 0.03 * math.sin(2.0 * math.pi * i / 120.0)
            dz = 0.02 * math.cos(2.0 * math.pi * i / 120.0) - 0.02
            frame = ControllerFrame(
                sequence=i + 1,
                timestamp=0.01 * (i + 1),
                coordinate_system="robot",
                left=ControllerPose((dx, 0.0, dz), (0.0, 0.0, 0.0, 1.0), True, True, 1),
                right=ControllerPose((dx, 0.0, -dz), (0.0, 0.0, 0.0, 1.0), True, True, 1),
                received_at=10.0 + 0.01 * (i + 1),
            )
            self.assertTrue(mapper.ingest(frame, now=frame.received_at))
            t0 = time.perf_counter()
            cmd = mapper.update(frame, q, last_q_cmd=q, now=frame.received_at)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertIsNotNone(cmd)
            if i > 0:
                self.assertEqual(cmd.meta["solver_meta"]["solver"], "platform_ik_lm")
            q = cmd.positions.copy()

        p95_ms = float(np.percentile(times_ms, 95))
        budget_ms = 25.0 if os.environ.get("CI") else 10.0
        self.assertLess(p95_ms, budget_ms, f"100 Hz budget exceeded: p95={p95_ms:.2f} ms (limit={budget_ms:.1f} ms)")

        # Also verify position_only mode runs cleanly across anchor + motion tick
        mapper_pos = VrControllerRetargeter(
            VrControllerConfig(ik_backend="platform_ik", task_mode="position_only")
        )
        frame0 = ControllerFrame(
            1, 0.01, "robot",
            ControllerPose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), True, True, 1),
            ControllerPose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), True, True, 1),
            10.01,
        )
        frame1 = ControllerFrame(
            2, 0.02, "robot",
            ControllerPose((0.01, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), True, True, 1),
            ControllerPose((0.01, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), True, True, 1),
            10.02,
        )
        self.assertTrue(mapper_pos.ingest(frame0, now=10.01))
        cmd0 = mapper_pos.update(frame0, q, last_q_cmd=q, now=10.01)
        self.assertIsNotNone(cmd0)
        self.assertTrue(mapper_pos.ingest(frame1, now=10.02))
        cmd1 = mapper_pos.update(frame1, q, last_q_cmd=q, now=10.02)
        self.assertIsNotNone(cmd1)
        self.assertEqual(cmd1.meta["solver_meta"]["task_mode"], "position_only")


if __name__ == "__main__":
    unittest.main()
