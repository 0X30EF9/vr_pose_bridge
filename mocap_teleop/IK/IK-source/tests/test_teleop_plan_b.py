from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
import urllib.request
from unittest.mock import patch

import numpy as np


SOURCE_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = SOURCE_DIR.parent
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mocap_ros_2_bridge_node as bridge  # noqa: E402
import run_ik  # noqa: E402
import teleop_preflight  # noqa: E402
import teleop_web  # noqa: E402


class FakeInnerSolver:
    def __init__(self, init_data: np.ndarray) -> None:
        self.init_data = init_data.copy()


class FakeIKSolver:
    def __init__(self) -> None:
        self.home_q = np.zeros(15, dtype=float)
        self.last_waist_position = 0.05
        self.solver = FakeInnerSolver(np.zeros(15, dtype=float))


class DummyLogger:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, msg: str) -> None:
        self.messages.append(msg)

    def warn(self, msg: str) -> None:
        self.messages.append(msg)


def _make_stub_node() -> bridge.MocapBridgeNode:
    node = object.__new__(bridge.MocapBridgeNode)
    node.started_at = 0.0
    node.control_lock = threading.Lock()
    node.state_lock = threading.Lock()
    node.data_lock = threading.Lock()
    node.teleop_paused = False
    node.estop_active = False
    node.rezero_requested = False
    node.shutdown_requested = False
    node.startup_pose_locked = True
    node.robot_home_initialized = True
    node.frames_total = 10
    node.frames_published = 8
    node.frames_rejected = 1
    node.last_ik_cost_ms = 4.2
    node.last_wrist_errors_mm = {"left": 1.2, "right": 1.5}
    node.last_warning = ""
    node.udp_ip = "0.0.0.0"
    node.udp_port = 15000
    node.udp_packet_count = 0
    node.udp_packet_times = bridge.deque(maxlen=120)
    node.invalid_mocap_packets = 0
    node.current_lr_arm_motor_q = np.zeros(14, dtype=float)
    node.last_arm_state_time = None
    node.current_waist_position = 0.0
    node.last_waist_state_time = None
    node.last_command_q = np.zeros(14, dtype=float)
    node.hand_feedback = {"left": None, "right": None}
    node.hand_feedback_time = {"left": None, "right": None}
    node.startup_status_summary = {
        "locked": True,
        "held_seconds": 2.0,
        "target_seconds": 2.0,
        "progress": 1.0,
        "reasons": [],
        "hints_zh": ["完成"],
    }
    node.workspace_calibration = None
    node.wrist_calibration = None
    node.mocap_target_mapper = types.SimpleNamespace(position_scale=1.0, control_side="both")
    node.rosbridge_client = None
    dummy_logger = DummyLogger()
    node.get_logger = lambda: dummy_logger  # type: ignore[method-assign]
    return node


class PlanBBugFixesAndSafetyTest(unittest.TestCase):
    def test_runtime_args_parse_and_apply_host_port_and_control(self) -> None:
        parsed, _ = bridge.parse_runtime_args(
            [
                "--host", "10.0.0.55",
                "--port", "9099",
                "--udp-ip", "127.0.0.1",
                "--udp-port", "15011",
                "--control-port", "18888",
                "--log-every-n-frames", "7",
                "--no-hotkeys",
            ]
        )
        old = (
            bridge.ROSBRIDGE_HOST,
            bridge.ROSBRIDGE_PORT,
            bridge.UDP_IP,
            bridge.UDP_PORT,
            bridge.CONTROL_API_PORT,
            bridge.LOG_EVERY_N_FRAMES,
            bridge.ENABLE_TTY_HOTKEYS,
        )
        try:
            bridge.apply_runtime_args(parsed)
            self.assertEqual(bridge.ROSBRIDGE_HOST, "10.0.0.55")
            self.assertEqual(bridge.ROSBRIDGE_PORT, 9099)
            self.assertEqual(bridge.UDP_IP, "127.0.0.1")
            self.assertEqual(bridge.UDP_PORT, 15011)
            self.assertEqual(bridge.CONTROL_API_PORT, 18888)
            self.assertEqual(bridge.LOG_EVERY_N_FRAMES, 7)
            self.assertFalse(bridge.ENABLE_TTY_HOTKEYS)
        finally:
            (
                bridge.ROSBRIDGE_HOST,
                bridge.ROSBRIDGE_PORT,
                bridge.UDP_IP,
                bridge.UDP_PORT,
                bridge.CONTROL_API_PORT,
                bridge.LOG_EVERY_N_FRAMES,
                bridge.ENABLE_TTY_HOTKEYS,
            ) = old

    def test_run_ik_forwards_rosbridge_host_port_and_prefers_direct_python(self) -> None:
        cfg = copy.deepcopy(run_ik.DEFAULT_CONFIG)
        cfg["runtime"]["python"] = sys.executable
        cfg["runtime"]["conda_env"] = "mocap_ik"
        cfg["rosbridge"]["host"] = "192.168.50.88"
        cfg["rosbridge"]["port"] = 9191
        cfg["teleop"]["skip_check"] = True
        base = run_ik.argparse.Namespace(
            config=run_ik.CONFIG_PATH,
            launcher_config=cfg,
            python=sys.executable,
            conda_env="mocap_ik",
            no_pause=True,
        )
        args = run_ik.make_menu_args(base, "teleop", preset="dry_run")
        captured: list[list[str]] = []
        with patch.object(run_ik, "run_child", side_effect=lambda cmd, **kw: captured.append(cmd) or 0):
            code = run_ik.run_teleop(args)
        self.assertEqual(code, 0)
        self.assertEqual(len(captured), 1)
        cmd = captured[0]
        self.assertEqual(cmd[0], sys.executable)
        self.assertNotIn("conda", cmd[:3])
        self.assertIn("--host", cmd)
        self.assertEqual(cmd[cmd.index("--host") + 1], "192.168.50.88")
        self.assertEqual(cmd[cmd.index("--port") + 1], "9191")
        self.assertEqual(cmd[cmd.index("--robot-command") + 1], "false")

    def test_clamp_and_validate_allows_smooth_fast_motion_but_rejects_branch_flip(self) -> None:
        limits = [(-2.0, 2.0)] * 14
        ref = np.zeros(14, dtype=float)

        # Smooth fast motion (0.14 rad > 0.06 max_step, <= 0.50 branch threshold): clamped & accepted
        smooth = np.zeros(14, dtype=float)
        smooth[5] = 0.14
        smooth[10] = -0.12
        cand, reasons, clamped = bridge.clamp_and_validate_ik_candidate(
            smooth,
            ref,
            limits,
            "both",
            {"left": 0.002, "right": 0.003},
            max_step=0.06,
        )
        self.assertTrue(clamped)
        self.assertEqual(reasons, {})
        self.assertAlmostEqual(float(cand[5]), 0.06, places=6)
        self.assertAlmostEqual(float(cand[10]), -0.06, places=6)

        # True branch flip (0.85 rad > 0.50 threshold): NOT clamped, rejected!
        flip = np.zeros(14, dtype=float)
        flip[3] = 0.85
        _, flip_reasons, flip_clamped = bridge.clamp_and_validate_ik_candidate(
            flip,
            ref,
            limits,
            "left",
            {"left": 0.002},
            max_step=0.06,
        )
        self.assertFalse(flip_clamped)
        self.assertIn("left", flip_reasons)

        # Raw wrist position error > 10mm: still rejected even if step was clamped
        _, err_reasons, _ = bridge.clamp_and_validate_ik_candidate(
            smooth,
            ref,
            limits,
            "left",
            {"left": 0.025},
            max_step=0.06,
        )
        self.assertIn("left", err_reasons)

    def test_solver_state_snapshot_and_restore(self) -> None:
        solver = FakeIKSolver()
        solver.home_q[:] = 0.25
        solver.solver.init_data[:] = 0.25
        solver.last_waist_position = 0.12
        snap = bridge.snapshot_solver_state(solver)

        solver.home_q[:] = 1.99
        solver.solver.init_data[:] = -1.88
        solver.last_waist_position = -0.40
        bridge.restore_solver_state(solver, snap)

        np.testing.assert_allclose(solver.home_q, 0.25)
        np.testing.assert_allclose(solver.solver.init_data, 0.25)
        self.assertAlmostEqual(solver.last_waist_position, 0.12)

    def test_chinese_startup_hints(self) -> None:
        hints = bridge.format_startup_hints_zh(
            ("left_upper_arm_not_down", "holding_natural_down"),
            1.2,
            2.0,
        )
        self.assertTrue(any("左大臂" in h for h in hints))
        self.assertTrue(any("1.2/2.0s" in h for h in hints))

    def test_clutch_estop_scale_and_side_actions(self) -> None:
        node = _make_stub_node()
        old_scale, old_side = bridge.MOCAP_RELATIVE_POSITION_SCALE, bridge.CONTROL_SIDE
        try:
            r1 = node.handle_control_action({"action": "pause"})
            self.assertTrue(r1["ok"])
            self.assertTrue(node.teleop_paused)
            self.assertEqual(node.get_status_dict()["state"], "paused")

            r2 = node.handle_control_action({"action": "resume"})
            self.assertTrue(r2["ok"])
            self.assertFalse(node.teleop_paused)
            self.assertTrue(node.rezero_requested)

            r3 = node.handle_control_action({"action": "estop"})
            self.assertTrue(r3["ok"])
            self.assertTrue(node.estop_active)
            self.assertTrue(node.teleop_paused)

            # Cannot resume while estop active
            r4 = node.handle_control_action({"action": "resume"})
            self.assertFalse(r4["ok"])
            self.assertTrue(node.teleop_paused)

            r5 = node.handle_control_action({"action": "clear_estop"})
            self.assertTrue(r5["ok"])
            self.assertFalse(node.estop_active)
            self.assertTrue(node.teleop_paused)

            r6 = node.handle_control_action({"action": "set_scale", "value": 0.75})
            self.assertTrue(r6["ok"])
            self.assertAlmostEqual(r6["position_scale"], 0.75)

            r7 = node.handle_control_action({"action": "set_side", "side": "left"})
            self.assertTrue(r7["ok"])
            self.assertEqual(r7["control_side"], "left")
        finally:
            bridge.MOCAP_RELATIVE_POSITION_SCALE = old_scale
            bridge.CONTROL_SIDE = old_side


class PlanBPreflightAndWebTest(unittest.TestCase):
    def test_preflight_structure_without_real_robot(self) -> None:
        report = teleop_preflight.run_preflight(
            ROOT_DIR / "run_ik_config.json",
            host="127.0.0.1",
            port=1,
            udp_ip="127.0.0.1",
            udp_port=0,
            listen_seconds=0.2,
            probe_topics=False,
        )
        self.assertIn("checks", report)
        self.assertEqual(len(report["checks"]), 6)
        self.assertIn("summary", report)

    def test_web_server_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_copy = Path(tmp) / "run_ik_config.json"
            cfg_copy.write_text(
                (ROOT_DIR / "run_ik_config.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            server, manager = teleop_web.create_server(
                host="127.0.0.1",
                port=0,
                config_path=cfg_copy,
                control_port=0,
            )
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2.0) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertEqual(resp.status, 200)
                    self.assertIn("天工动捕遥操作控制台", html)

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=2.0) as resp:
                    state = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(state["ok"])
                    self.assertEqual(state["overall_state"], "idle")
                    self.assertGreaterEqual(len(state["presets"]), 6)

                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/config",
                    data=json.dumps({"position_scale": 0.7, "rosbridge_host": "192.168.1.123"}).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    updated = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(updated["ok"])
                    self.assertAlmostEqual(updated["config"]["position_scale"], 0.7)
                    self.assertEqual(updated["config"]["rosbridge_host"], "192.168.1.123")

                saved = json.loads(cfg_copy.read_text(encoding="utf-8"))
                self.assertAlmostEqual(saved["teleop"]["position_scale"], 0.7)
                self.assertEqual(saved["rosbridge"]["host"], "192.168.1.123")
            finally:
                manager.stop()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
