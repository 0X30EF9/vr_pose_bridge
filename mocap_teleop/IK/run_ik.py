#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = ROOT_DIR / "IK-source"
CONFIG_PATH = ROOT_DIR / "run_ik_config.json"
RECORDER_ENTRY = SOURCE_DIR / "mocap_udp_recorder.py"
TELEOP_ENTRY = SOURCE_DIR / "mocap_ros_2_bridge_node.py"
ARM_TEST_ENTRY = SOURCE_DIR / "arm_link_test.py"
REPLAY_ENTRY = SOURCE_DIR / "mocap_replay_to_robot.py"
PROTOCOL_ENTRY = SOURCE_DIR / "teleop_mocap_protocol.py"
VISUALIZER_ENTRY = SOURCE_DIR / "visualize_joint_commands.py"
WRIST_CALIBRATION_ENTRY = SOURCE_DIR / "calibrate_wrist.py"
WORKSPACE_CALIBRATION_ENTRY = SOURCE_DIR / "teleop_workspace_calibration.py"
PREFLIGHT_ENTRY = SOURCE_DIR / "teleop_preflight.py"
WEB_PANEL_ENTRY = ROOT_DIR / "teleop_web.py"
DEFAULT_CAPTURE_DIR = ROOT_DIR / "data" / "vr_udp_capture"

TELEOP_PRESETS: dict[str, dict[str, Any]] = {
    "safe_both": {
        "label": "安全双臂 + 灵巧手（推荐默认）",
        "description": "8Hz 限速、0.06 rad 单步保护，适合日常操作与首次调试",
        "overrides": {
            "control_side": "both",
            "control_mode": "ik",
            "position_scale": 0.65,
            "orientation_scale": 0.35,
            "safe_teleop": "true",
            "safe_rate": 8.0,
            "max_joint_delta_per_step": 0.06,
            "hand_only": False,
            "robot_command": "true",
        },
    },
    "smooth_both": {
        "label": "流畅双臂 + 灵巧手",
        "description": "15Hz 响应、1.0x 位置缩放，适合熟练操作员流畅抓取",
        "overrides": {
            "control_side": "both",
            "control_mode": "ik",
            "position_scale": 1.0,
            "orientation_scale": 0.5,
            "safe_teleop": "true",
            "safe_rate": 15.0,
            "max_joint_delta_per_step": 0.08,
            "hand_only": False,
            "robot_command": "true",
        },
    },
    "left_only": {
        "label": "仅左臂 + 左手",
        "description": "右臂保持静止，仅控制左侧手臂与灵巧手",
        "overrides": {
            "control_side": "left",
            "control_mode": "ik",
            "safe_teleop": "true",
            "safe_rate": 8.0,
            "hand_only": False,
            "robot_command": "true",
        },
    },
    "right_only": {
        "label": "仅右臂 + 右手",
        "description": "左臂保持静止，仅控制右侧手臂与灵巧手",
        "overrides": {
            "control_side": "right",
            "control_mode": "ik",
            "safe_teleop": "true",
            "safe_rate": 8.0,
            "hand_only": False,
            "robot_command": "true",
        },
    },
    "hand_only": {
        "label": "仅灵巧手（不控臂）",
        "description": "只运行双手 Revo2 IK，绝不向手臂或腰部发送指令",
        "overrides": {
            "control_side": "both",
            "hand_only": True,
            "robot_command": "true",
        },
    },
    "dry_run": {
        "label": "离线演练（算 IK 不动真机）",
        "description": "完整运行动捕接收与 IK 解算，但不下发任何真机运动命令",
        "overrides": {
            "control_side": "both",
            "control_mode": "ik",
            "hand_only": False,
            "robot_command": "false",
        },
    },
}

REQUIRED_MODULES = ("numpy", "scipy", "roslibpy")
TELEOP_REQUIRED_MODULES = ("rclpy", "pinocchio", "casadi")

DEFAULT_CONFIG: dict[str, Any] = {
    "runtime": {
        "python": sys.executable,
        "conda_env": "mocap_ik",
        "pause_after_action": True,
    },
    "rosbridge": {
        "host": "192.168.1.110",
        "port": 9091,
        "connect_timeout": 8.0,
        "status_timeout": 5.0,
    },
    "environment": {
        "basic_include_teleop": True,
        "self_test_port": 15002,
        "self_test_output": "data/launcher_test/self_test",
    },
    "record": {
        "device_mode": "glove",
        "ip": "0.0.0.0",
        "port": 15000,
        "duration": 60.0,
        "output": "data/vr_udp_capture",
        "flush_every": 20,
        "diagnostic_samples": 5,
        "diagnostic_bytes": 256,
        "save_raw": False,
        "save_jsonl": False,
    },
    "workspace_calibration": {
        "device_mode": "glove",
        "ip": "0.0.0.0",
        "port": 15000,
        "capture_output": "data/workspace_calibration/raw",
        "calibration_output": "data/workspace_calibration/calibration.json",
        "side": "both",
        "capture_rate": 30.0,
        "home_seconds": 3.0,
        "move_seconds": 2.0,
        "hold_seconds": 2.0,
        "min_direction_displacement": 0.06,
        "max_direction_rms": 0.055,
        "min_valid_rate": 0.90,
        "min_direction_cosine": 0.68,
        "max_opposite_direction_cosine": -0.40,
        "position_error_threshold": 0.015,
        "orientation_error_threshold": 0.20,
        "joint_margin_rad": 0.0,
        "safe_boundary_ratio": 0.65,
        "scan_step": 0.01,
        "scan_max": 0.50,
        "control_frame": "wrist_roll",
        "overwrite": False,
        "robot_home_q": [0.0, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.12, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "wrist_calibration": {
        "device_mode": "glove",
        "ip": "0.0.0.0",
        "port": 15000,
        "side": "both",
        "group_seconds": 10.0,
        "capture_output": "data/wrist_calibration/raw",
        "calibration_output": "data/wrist_calibration/calibration.json",
        "min_samples": 60,
        "min_rotation_excitation": 0.25,
        "min_rotation_rank": 2,
        "max_outlier_fraction": 0.15,
        "max_pivot_rms": 0.010,
        "max_pivot_p95": 0.020,
        "max_wrist_validation_rms": 0.020,
        "huber_delta": 0.010,
    },
    "replay": {
        "input": "",
        "use_latest_capture": True,
        "control_side": "both",
        "control_mode": "ik",
        "ik_backend": "tiangong2pro_official",
        "ik_task": "pose",
        "rate": 10.0,
        "max_frames": 200,
        "stride": 1,
        "position_scale": 0.45,
        "orientation_scale": 0.25,
        "max_position_step": 0.25,
        "max_angular_step": 0.8,
        "max_joint_delta_per_step": 0.06,
        "max_command_delta_from_baseline": 1.4,
        "calibration_frames": 45,
        "calibration_max_direction_rms": 0.055,
        "calibration_max_length_cv": 0.025,
        "max_segment_length_ratio": 1.18,
        "max_skeleton_joint_step": 0.10,
        "upper_direction_weight": 1.0,
        "forearm_direction_weight": 0.85,
        "direction_damping": 0.08,
        "direction_iterations": 6,
        "spd": 0.7,
        "cur": 2.0,
        "restore_seconds": 3.0,
        "prepose": "natural_down",
        "prepose_seconds": 3.0,
        "prepose_steps": 30,
        "use_robot_status": False,
        "allow_risk": False,
        "streaming": False,
        "hand_only": False,
        "execute": False,
        "yes": True,
    },
    "arm_test": {
        "side": "both",
        "scale": 0.35,
        "min_delta": 0.08,
        "max_delta": 0.35,
        "spd": 0.7,
        "cur": 2.0,
        "hold_seconds": 3.0,
        "restore_seconds": 3.0,
        "finish_pose": "initial",
        "feedback_threshold": 0.03,
        "hand_delta": 0.20,
        "hand_feedback_threshold": 0.02,
        "arm_only": False,
        "execute": False,
        "yes": False,
    },
    "teleop": {
        "device_mode": "glove",
        "skip_check": False,
        "control_side": "both",
        "control_mode": "ik",
        "ik_backend": "tiangong2pro_official",
        "ik_task": "pose",
        "position_scale": 0.45,
        "orientation_scale": 0.25,
        "safe_teleop": True,
        "safe_rate": 8.0,
        "max_joint_delta_per_step": 0.06,
        "max_command_delta_from_baseline": 1.4,
        "startup_hold_seconds": 2.0,
        "startup_human_vertical_cosine": 0.78,
        "startup_human_min_wrist_drop": 0.30,
        "startup_human_max_lateral_offset": 0.16,
        "startup_max_home_rms": 0.025,
        "calibration_frames": 45,
        "calibration_max_direction_rms": 0.055,
        "calibration_max_length_cv": 0.025,
        "max_segment_length_ratio": 1.18,
        "max_skeleton_joint_step": 0.10,
        "upper_direction_weight": 1.0,
        "forearm_direction_weight": 0.85,
        "direction_damping": 0.08,
        "direction_iterations": 6,
        "robot_command": False,
        "hand_only": False,
    },
    "hand_ik": {
        "compute": True,
        "sdk_root": "vendor/revo2_hand_ik_sdk",
        "sdk_config": "vendor/revo2_hand_ik_sdk/bin/conf/mocap_ik/mocap_ik_revo2_dual_hand_sdk.json",
        "library": "vendor/revo2_hand_ik_sdk/lib/librevo2_ik_sdk.so.0.10.35",
        "timeout": 5.0,
        "diagnostic_enabled": False,
        "diagnostic_csv": "data/diagnostics/revo2_hand_ik.csv",
    },
    "hand_control": {
        "publish": False,
        "state_timeout": 0.5,
        "max_step": 0.05,
        "thumb_rotation_mode": "hold_feedback",
        "calibration": {
            side: {
                "little": {"open_rad": 0.0, "closed_rad": 1.41, "enabled": True},
                "ring": {"open_rad": 0.0, "closed_rad": 1.41, "enabled": True},
                "middle": {"open_rad": 0.0, "closed_rad": 1.41, "enabled": True},
                "fore": {"open_rad": 0.0, "closed_rad": 1.41, "enabled": True},
                "thumb_bend": {"open_rad": 0.0, "closed_rad": 1.03, "enabled": True},
                "thumb_rotation": {"open_rad": 0.0, "closed_rad": 1.57, "enabled": True},
            }
            for side in ("left", "right")
        },
    },
}


SKELETON_CONFIG_KEYS = (
    "calibration_frames",
    "calibration_max_direction_rms",
    "calibration_max_length_cv",
    "max_segment_length_ratio",
    "max_skeleton_joint_step",
    "upper_direction_weight",
    "forearm_direction_weight",
    "direction_damping",
    "direction_iterations",
)

TELEOP_STARTUP_CONFIG_KEYS = (
    "startup_hold_seconds",
    "startup_human_vertical_cosine",
    "startup_human_min_wrist_drop",
    "startup_human_max_lateral_offset",
    "startup_max_home_rms",
)


def add_skeleton_retarget_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--calibration-frames", type=int, default=None, help="direct 稳定 home 标定帧数")
    parser.add_argument("--calibration-max-direction-rms", type=float, default=None, help="标定窗口最大骨段方向 RMS，单位 rad")
    parser.add_argument("--calibration-max-length-cv", type=float, default=None, help="标定窗口最大骨长变异系数")
    parser.add_argument("--max-segment-length-ratio", type=float, default=None, help="相对 home 的最大骨长比")
    parser.add_argument("--max-skeleton-joint-step", type=float, default=None, help="单帧人体关节点最大跳变，单位 m")
    parser.add_argument("--upper-direction-weight", type=float, default=None, help="机器人上臂方向任务权重")
    parser.add_argument("--forearm-direction-weight", type=float, default=None, help="机器人前臂方向任务权重")
    parser.add_argument("--direction-damping", type=float, default=None, help="骨段方向 DLS 阻尼")
    parser.add_argument("--direction-iterations", type=int, default=None, help="每帧骨段方向 DLS 迭代次数")


def apply_skeleton_retarget_config(args: argparse.Namespace, config: dict[str, Any], section: str) -> None:
    for key in SKELETON_CONFIG_KEYS:
        setattr(args, key, coalesce(getattr(args, key, None), cfg_get(config, section, key)))


def append_skeleton_retarget_cli(command: list[str], args: argparse.Namespace) -> None:
    for key in SKELETON_CONFIG_KEYS:
        command.extend(("--" + key.replace("_", "-"), str(getattr(args, key))))


def add_teleop_startup_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--startup-hold-seconds", type=float, default=None, help="人体自然下垂连续稳定保持秒数")
    parser.add_argument("--startup-human-vertical-cosine", type=float, default=None, help="人体手臂与躯干向下方向最小余弦")
    parser.add_argument("--startup-human-min-wrist-drop", type=float, default=None, help="人体手腕相对肩部最小向下距离，单位 m")
    parser.add_argument("--startup-human-max-lateral-offset", type=float, default=None, help="人体手腕相对肩部最大横向偏移，单位 m")
    parser.add_argument("--startup-max-home-rms", type=float, default=None, help="自然下垂保持窗口最大手部位置 RMS，单位 m")


def apply_teleop_startup_config(args: argparse.Namespace, config: dict[str, Any]) -> None:
    for key in TELEOP_STARTUP_CONFIG_KEYS:
        setattr(args, key, coalesce(getattr(args, key, None), cfg_get(config, "teleop", key)))


def append_teleop_startup_cli(command: list[str], args: argparse.Namespace) -> None:
    for key in TELEOP_STARTUP_CONFIG_KEYS:
        command.extend(("--" + key.replace("_", "-"), str(getattr(args, key))))


def add_hand_ik_launcher_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hand-ik-compute", choices=("true", "false"), default=None, help="是否在隔离子进程计算 Revo2 双手 12 路弧度角")
    parser.add_argument("--hand-ik-sdk-root", type=Path, default=None, help="Revo2 SDK 根目录")
    parser.add_argument("--hand-ik-sdk-config", type=Path, default=None, help="Revo2 双手 direct API 配置")
    parser.add_argument("--hand-ik-library", type=Path, default=None, help="Revo2 native 动态库")
    parser.add_argument("--hand-ik-timeout", type=float, default=None, help="手部 sidecar 单帧超时秒数")
    parser.add_argument("--hand-ik-diagnostic-csv", type=Path, default=None, help="可选本地诊断 CSV；空值表示不记录")


def apply_hand_ik_config(args: argparse.Namespace, config: dict[str, Any]) -> None:
    compute = coalesce(args.hand_ik_compute, cfg_get(config, "hand_ik", "compute"))
    args.hand_ik_compute = "true" if config_bool(compute) else "false"
    args.hand_ik_sdk_root = resolve_path(coalesce(args.hand_ik_sdk_root, cfg_get(config, "hand_ik", "sdk_root")))
    args.hand_ik_sdk_config = resolve_path(coalesce(args.hand_ik_sdk_config, cfg_get(config, "hand_ik", "sdk_config")))
    args.hand_ik_library = resolve_path(coalesce(args.hand_ik_library, cfg_get(config, "hand_ik", "library")))
    args.hand_ik_timeout = coalesce(args.hand_ik_timeout, cfg_get(config, "hand_ik", "timeout"))
    diagnostic_enabled = config_bool(cfg_get(config, "hand_ik", "diagnostic_enabled"))
    configured_diagnostic = resolve_path(cfg_get(config, "hand_ik", "diagnostic_csv")) if diagnostic_enabled else None
    args.hand_ik_diagnostic_csv = resolve_path(coalesce(args.hand_ik_diagnostic_csv, configured_diagnostic))


def append_hand_ik_cli(command: list[str], args: argparse.Namespace) -> None:
    command.extend(
        (
            "--hand-ik-compute", str(args.hand_ik_compute),
            "--hand-ik-sdk-root", str(args.hand_ik_sdk_root),
            "--hand-ik-sdk-config", str(args.hand_ik_sdk_config),
            "--hand-ik-library", str(args.hand_ik_library),
            "--hand-ik-timeout", str(args.hand_ik_timeout),
        )
    )
    if args.hand_ik_diagnostic_csv is not None:
        command.extend(("--hand-ik-diagnostic-csv", str(args.hand_ik_diagnostic_csv)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IK 工程统一启动入口：参数从 run_ik_config.json 读取，CLI 只负责选择功能",
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="启动配置文件路径")
    parser.add_argument("--python", default=None, help="覆盖配置里的 runtime.python")
    parser.add_argument("--conda-env", default=None, help="覆盖配置里的 runtime.conda_env")
    parser.add_argument("--no-pause", action="store_true", default=None, help="菜单动作结束后不等待回车")

    subparsers = parser.add_subparsers(dest="command", required=False)

    subparsers.add_parser("menu", help="打开交互式 CLI 菜单")

    preflight_parser = subparsers.add_parser("preflight", help="2 秒启动前一键体检（只读检查网络/动捕/标定/依赖）")
    preflight_parser.add_argument("--host", default=None, help="覆盖 rosbridge 地址")
    preflight_parser.add_argument("--port", type=int, default=None, help="覆盖 rosbridge 端口")
    preflight_parser.add_argument("--udp-ip", default=None, help="覆盖动捕 UDP 监听地址")
    preflight_parser.add_argument("--udp-port", type=int, default=None, help="覆盖动捕 UDP 端口")
    preflight_parser.add_argument("--listen-seconds", type=float, default=1.0, help="动捕 UDP 监听时长")
    preflight_parser.add_argument("--no-topic-probe", action="store_true", help="跳过 /arm/status 只读探测")
    preflight_parser.add_argument("--json", action="store_true", help="输出 JSON 格式")

    web_parser = subparsers.add_parser("web", help="启动本地 Web 可视化遥控面板")
    web_parser.add_argument("--host", default="0.0.0.0", help="Web 服务监听地址")
    web_parser.add_argument("--port", type=int, default=8780, help="Web 服务端口")

    calibrate_parser = subparsers.add_parser("calibrate", help="一键完成手腕与工作空间联合标定")
    calibrate_parser.add_argument("--device-mode", choices=("glove", "auto"), default=None)
    calibrate_parser.add_argument("--ip", default=None)
    calibrate_parser.add_argument("--port", type=int, default=None)

    wrist_cal_parser = subparsers.add_parser("wrist-calibrate", help="人体手腕枢轴标定")
    wrist_cal_parser.add_argument("--stage", choices=("all", "capture", "analyze", "validate"), default="all")
    wrist_cal_parser.add_argument("--input", type=Path, default=None)
    wrist_cal_parser.add_argument("--device-mode", choices=("glove", "auto"), default=None)
    wrist_cal_parser.add_argument("--ip", default=None)
    wrist_cal_parser.add_argument("--port", type=int, default=None)
    wrist_cal_parser.add_argument("--side", choices=("left", "right", "both"), default=None)
    wrist_cal_parser.add_argument("--group-seconds", type=float, default=None)
    wrist_cal_parser.add_argument("--capture-output", type=Path, default=None)
    wrist_cal_parser.add_argument("--calibration-output", type=Path, default=None)

    ws_cal_parser = subparsers.add_parser("workspace-calibrate", help="工作空间方向与安全边界标定")
    ws_cal_parser.add_argument("--stage", choices=("guide", "capture", "analyze", "scan", "report", "all"), default="all")
    ws_cal_parser.add_argument("--input", type=Path, default=None)
    ws_cal_parser.add_argument("--device-mode", choices=("glove", "controller", "auto"), default=None)
    ws_cal_parser.add_argument("--ip", default=None)
    ws_cal_parser.add_argument("--port", type=int, default=None)
    ws_cal_parser.add_argument("--side", choices=("left", "right", "both"), default=None)
    ws_cal_parser.add_argument("--capture-output", type=Path, default=None)
    ws_cal_parser.add_argument("--calibration-output", type=Path, default=None)
    ws_cal_parser.add_argument("--wrist-calibration", type=Path, default=None)
    ws_cal_parser.add_argument("--overwrite", action="store_true", default=None)

    check_parser = subparsers.add_parser("check", help="检查目录、入口文件和 Python 依赖")
    check_parser.add_argument("--teleop", action="store_true", default=None, help="同时检查遥操作所需 ROS2/Pinocchio 依赖")

    test_parser = subparsers.add_parser("test", help="执行编译检查和最小 UDP 数采自测")
    test_parser.add_argument("--port", type=int, default=None, help="自测使用的本机 UDP 端口")
    test_parser.add_argument("--output", type=Path, default=None, help="自测输出目录")

    visualize_parser = subparsers.add_parser("visualize", help="从遥操作日志生成离线关节角曲线")
    visualize_parser.add_argument("input", nargs="?", type=Path, default=SOURCE_DIR / "log" / "mocap_ik_bridge.log", help="遥操作日志或纯 JSONL")
    visualize_parser.add_argument("--output", "-o", type=Path, default=ROOT_DIR / "data" / "visualization" / "joint_commands.html", help="输出的单文件 HTML")
    visualize_parser.add_argument("--session", choices=("latest", "all"), default="latest", help="只看最近会话或全部日志")
    visualize_parser.add_argument("--max-points", type=int, default=5000, help="每条轨迹最多保留的绘图点数")
    visualize_parser.add_argument("--open", action="store_true", help="生成后用默认浏览器打开")

    record_parser = subparsers.add_parser("record", help="启动 VR UDP 数采")
    record_parser.add_argument("--device-mode", choices=("glove", "controller", "auto"), default=None, help="VR 设备模式：glove=手套，controller=手柄，auto=按已验证帧头分派")
    record_parser.add_argument("--ip", default=None, help="UDP 监听地址")
    record_parser.add_argument("--port", type=int, default=None, help="UDP 监听端口")
    record_parser.add_argument("--duration", type=float, default=None, help="采集秒数；配置为 null 则持续采集到 Ctrl+C")
    record_parser.add_argument("--output", type=Path, default=None, help="数采输出根目录")
    record_parser.add_argument("--flush-every", type=int, default=None, help="每多少个有效包 flush 一次")
    record_parser.add_argument("--diagnostic-samples", type=int, default=None, help="最多保存多少个无法解码的数据报；0=不保存")
    record_parser.add_argument("--diagnostic-bytes", type=int, default=None, help="无效包日志最多显示的头部字节数")
    record_parser.add_argument("--no-raw", action="store_true", default=None, help="不保存 raw_packets.bin")
    record_parser.add_argument("--no-jsonl", action="store_true", default=None, help="不保存 frames.jsonl")

    teleop_parser = subparsers.add_parser("teleop", help="启动动捕遥操作节点")
    teleop_parser.add_argument("--preset", choices=tuple(TELEOP_PRESETS.keys()), default=None, help="一键场景预设（safe_both / smooth_both / left_only / right_only / hand_only / dry_run）")
    teleop_parser.add_argument("--host", default=None, help="机器人 rosbridge 地址（默认读取 run_ik_config.json）")
    teleop_parser.add_argument("--port", type=int, default=None, help="机器人 rosbridge 端口（默认读取 run_ik_config.json）")
    teleop_parser.add_argument("--udp-ip", default=None, help="动捕 UDP 监听地址")
    teleop_parser.add_argument("--udp-port", type=int, default=None, help="动捕 UDP 端口")
    teleop_parser.add_argument("--control-port", type=int, default=18766, help="本机 HTTP 状态/控制端口（0=禁用）")
    teleop_parser.add_argument("--no-hotkeys", action="store_true", default=False, help="禁用终端键盘快捷键监听")
    teleop_parser.add_argument("--device-mode", choices=("glove", "controller", "auto"), default=None, help="VR 设备模式：glove=手套，controller=手柄，auto=按已验证帧头分派")
    teleop_parser.add_argument("--skip-check", action="store_true", default=None, help="跳过启动前依赖检查")
    teleop_parser.add_argument("--control-side", choices=("left", "right", "both"), default=None, help="实时动捕控制侧")
    teleop_parser.add_argument("--control-mode", choices=("direct", "ik", "raise_template"), default=None, help="direct=骨架直映射；ik=末端位姿 IK；raise_template=立正/侧平举/前平举模板映射")
    teleop_parser.add_argument("--ik-backend", choices=("teleop_dls", "tiangong2pro_official", "ubtech_casadi"), default=None, help="IK 求解后端")
    teleop_parser.add_argument("--ik-task", choices=("pose", "position_only"), default=None, help="IK 任务类型：pose=官方完整 TCP 位姿 IK；position_only=实验性锁腕位置 IK")
    teleop_parser.add_argument("--position-scale", type=float, default=None, help="人体相对位移到机器人目标的整体位置增益")
    teleop_parser.add_argument("--workspace-calibration", type=Path, default=None, help="可选参考工作空间标定 JSON；缺失时使用默认相对映射")
    teleop_parser.add_argument("--wrist-calibration", type=Path, default=None, help="可选参考人体 hand→wrist 控制点标定 JSON；缺失时使用 skeleton 腕点")
    teleop_parser.add_argument("--hand-only", action="store_true", default=None, help="只运行双手 IK，强制停发手臂和腰部")
    teleop_parser.add_argument("--orientation-scale", type=float, default=None, help="pose 模式的世界系相对手腕旋转增益；默认 0.25 优先保证 TCP 位置")
    teleop_parser.add_argument("--safe-teleop", choices=("true", "false"), default=None, help="是否启用低速安全遥操作门控")
    teleop_parser.add_argument("--safe-rate", type=float, default=None, help="安全模式下最大命令发布频率")
    teleop_parser.add_argument("--max-joint-delta-per-step", type=float, default=None, help="实时遥操作单次下发最大关节变化")
    teleop_parser.add_argument("--max-command-delta-from-baseline", type=float, default=None, help="实时遥操作相对启动姿态的最大关节偏移")
    add_teleop_startup_args(teleop_parser)
    add_skeleton_retarget_args(teleop_parser)
    add_hand_ik_launcher_args(teleop_parser)
    teleop_parser.add_argument("--robot-command", choices=("true", "false"), default=None, help="是否向 /arm/cmd_pos 下发命令")

    arm_test_parser = subparsers.add_parser(
        "arm-test",
        aliases=("robot-test",),
        help="手臂与双灵巧手 rosbridge 闭环测试",
    )
    arm_test_parser.add_argument("--host", default=None, help="rosbridge 地址")
    arm_test_parser.add_argument("--port", type=int, default=None, help="rosbridge 端口")
    arm_test_parser.add_argument("--side", choices=("left", "right", "both"), default=None, help="测试手臂")
    arm_test_parser.add_argument("--scale", type=float, default=None, help="参考 init_position 目标的插值比例")
    arm_test_parser.add_argument("--min-delta", type=float, default=None, help="至少制造的单关节目标变化")
    arm_test_parser.add_argument("--max-delta", type=float, default=None, help="单关节最大目标变化限幅")
    arm_test_parser.add_argument("--spd", type=float, default=None, help="电机速度参数")
    arm_test_parser.add_argument("--cur", type=float, default=None, help="电机电流参数")
    arm_test_parser.add_argument("--hold-seconds", type=float, default=None, help="动作目标保持时间")
    arm_test_parser.add_argument("--restore-seconds", type=float, default=None, help="结束姿态发布后的观察时间")
    arm_test_parser.add_argument("--finish-pose", choices=("initial", "baseline", "natural_down"), default=None, help="测试结束后固定到的姿态；initial/baseline=测试开始时 /arm/status 读到的位置")
    arm_test_parser.add_argument("--connect-timeout", type=float, default=None, help="rosbridge 连接超时秒数")
    arm_test_parser.add_argument("--status-timeout", type=float, default=None, help="等待 /arm/status 完整反馈的超时秒数")
    arm_test_parser.add_argument("--feedback-threshold", type=float, default=None, help="判定手臂有动作的最小反馈变化")
    arm_test_parser.add_argument("--hand-delta", type=float, default=None, help="双手 1..5 号通道的小幅握紧变化")
    arm_test_parser.add_argument("--hand-feedback-threshold", type=float, default=None, help="判定灵巧手有动作的最小反馈变化")
    arm_test_parser.add_argument("--arm-only", action="store_true", default=None, help="仅执行旧版手臂测试")
    arm_test_parser.add_argument("--execute", action="store_true", default=None, help="真正发布控制命令")
    arm_test_parser.add_argument("--dry-run", action="store_true", default=None, help="只预览目标，不发布控制命令")
    arm_test_parser.add_argument("--yes", action="store_true", default=None, help="跳过二次确认，配合 --execute 使用")

    replay_parser = subparsers.add_parser("replay", help="回放 VR UDP 数采动作")
    replay_parser.add_argument("input", nargs="?", type=Path, default=None, help="数采 CSV 文件或目录；不传则走配置")
    replay_parser.add_argument("--host", default=None, help="rosbridge 地址")
    replay_parser.add_argument("--port", type=int, default=None, help="rosbridge 端口")
    replay_parser.add_argument("--control-side", choices=("left", "right", "both"), default=None, help="回放控制侧")
    replay_parser.add_argument("--control-mode", choices=("direct", "ik", "raise_template"), default=None, help="direct=骨架直映射；ik=末端位姿 IK；raise_template=立正/侧平举/前平举模板映射")
    replay_parser.add_argument("--ik-backend", choices=("teleop_dls", "tiangong2pro_official", "ubtech_casadi"), default=None, help="IK 求解后端")
    replay_parser.add_argument("--ik-task", choices=("pose", "position_only"), default=None, help="IK 任务类型：pose=官方完整 TCP 位姿 IK；position_only=实验性锁腕位置 IK")
    replay_parser.add_argument("--rate", type=float, default=None, help="回放频率")
    replay_parser.add_argument("--max-frames", type=int, default=None, help="最多回放/预览多少帧")
    replay_parser.add_argument("--stride", type=int, default=None, help="按帧间隔抽样")
    replay_parser.add_argument("--position-scale", type=float, default=None, help="人体相对位移到机器人目标的整体位置增益")
    replay_parser.add_argument("--workspace-calibration", type=Path, default=None, help="可选参考工作空间标定 JSON；缺失时使用默认相对映射")
    replay_parser.add_argument("--wrist-calibration", type=Path, default=None, help="可选参考人体 hand→wrist 控制点标定 JSON；缺失时使用 skeleton 腕点")
    replay_parser.add_argument("--hand-only", action="store_true", default=None, help="只回放双手 IK，强制停发手臂和腰部")
    replay_parser.add_argument("--orientation-scale", type=float, default=None, help="pose 模式的世界系相对手腕旋转增益；默认 0.25 优先保证 TCP 位置")
    replay_parser.add_argument("--max-position-step", type=float, default=None, help="单帧手部位置跳变阈值，单位 m")
    replay_parser.add_argument("--max-angular-step", type=float, default=None, help="单帧手部姿态跳变阈值，单位 rad")
    replay_parser.add_argument("--max-joint-delta-per-step", type=float, default=None, help="IK 命令单帧关节限幅")
    replay_parser.add_argument("--max-command-delta-from-baseline", type=float, default=None, help="相对 baseline 的最大关节偏移")
    add_skeleton_retarget_args(replay_parser)
    add_hand_ik_launcher_args(replay_parser)
    replay_parser.add_argument("--spd", type=float, default=None, help="电机速度参数")
    replay_parser.add_argument("--cur", type=float, default=None, help="电机电流参数")
    replay_parser.add_argument("--connect-timeout", type=float, default=None, help="rosbridge 连接超时秒数")
    replay_parser.add_argument("--status-timeout", type=float, default=None, help="等待 /arm/status 完整反馈的超时秒数")
    replay_parser.add_argument("--restore-seconds", type=float, default=None, help="恢复 baseline 后观察时间")
    replay_parser.add_argument("--prepose", choices=("none", "natural_down"), default=None, help="回放前先进入的机器人基线姿态")
    replay_parser.add_argument("--prepose-seconds", type=float, default=None, help="进入回放基线姿态的等待时间")
    replay_parser.add_argument("--prepose-steps", type=int, default=None, help="进入回放基线姿态的插值步数")
    replay_parser.add_argument("--use-robot-status", action="store_true", default=None, help="dry-run 时也读取真实机器人 baseline，不发布命令")
    replay_parser.add_argument("--allow-risk", action="store_true", default=None, help="允许超过默认数据/命令风险阈值")
    replay_parser.add_argument("--streaming", action="store_true", default=None, help="execute+ik 时边算 IK 边发布")
    replay_parser.add_argument("--execute", action="store_true", default=None, help="真正发布回放命令")
    replay_parser.add_argument("--yes", action="store_true", default=None, help="跳过二次确认，配合 --execute 使用")

    return apply_config(parser.parse_args())


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return copy.deepcopy(DEFAULT_CONFIG)
    with path.expanduser().open("r", encoding="utf-8") as file:
        user_config = json.load(file)
    if not isinstance(user_config, dict):
        raise ValueError(f"配置文件必须是 JSON object: {path}")
    return deep_merge(DEFAULT_CONFIG, user_config)


def cfg_get(config: dict[str, Any], section: str, key: str) -> Any:
    return config.get(section, {}).get(key, DEFAULT_CONFIG[section][key])


def coalesce(current: Any, default: Any) -> Any:
    return default if current is None else current


def resolve_path(value: str | Path | None) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT_DIR / path
    return path


def apply_config(args: argparse.Namespace) -> argparse.Namespace:
    config_path = args.config.expanduser().resolve()
    config = load_config(config_path)
    args.config = config_path
    args.launcher_config = config

    args.python = coalesce(args.python, cfg_get(config, "runtime", "python"))
    args.conda_env = coalesce(args.conda_env, cfg_get(config, "runtime", "conda_env"))
    if args.no_pause is None:
        args.no_pause = not bool(cfg_get(config, "runtime", "pause_after_action"))

    command = args.command
    if command in (None, "menu"):
        return args

    if command == "check":
        args.teleop = coalesce(args.teleop, cfg_get(config, "environment", "basic_include_teleop"))
        return args

    if command == "test":
        args.port = coalesce(args.port, cfg_get(config, "environment", "self_test_port"))
        args.output = resolve_path(coalesce(args.output, cfg_get(config, "environment", "self_test_output")))
        return args

    if command == "visualize":
        args.input = args.input.expanduser()
        args.output = args.output.expanduser()
        return args

    if command == "record":
        args.device_mode = coalesce(args.device_mode, cfg_get(config, "record", "device_mode"))
        args.ip = coalesce(args.ip, cfg_get(config, "record", "ip"))
        args.port = coalesce(args.port, cfg_get(config, "record", "port"))
        args.duration = coalesce(args.duration, cfg_get(config, "record", "duration"))
        args.output = resolve_path(coalesce(args.output, cfg_get(config, "record", "output")))
        args.flush_every = coalesce(args.flush_every, cfg_get(config, "record", "flush_every"))
        args.diagnostic_samples = coalesce(args.diagnostic_samples, cfg_get(config, "record", "diagnostic_samples"))
        args.diagnostic_bytes = coalesce(args.diagnostic_bytes, cfg_get(config, "record", "diagnostic_bytes"))
        args.no_raw = coalesce(args.no_raw, not bool(cfg_get(config, "record", "save_raw")))
        args.no_jsonl = coalesce(args.no_jsonl, not bool(cfg_get(config, "record", "save_jsonl")))
        return args

    if command == "teleop":
        apply_teleop_config(args, config)
        return args

    if command == "wrist-calibrate":
        apply_wrist_calibration_config(args, config)
        return args

    if command == "workspace-calibrate":
        apply_workspace_calibration_config(args, config)
        return args

    if command == "preflight":
        args.host = coalesce(args.host, cfg_get(config, "rosbridge", "host"))
        args.port = coalesce(args.port, cfg_get(config, "rosbridge", "port"))
        args.udp_ip = coalesce(args.udp_ip, cfg_get(config, "record", "ip"))
        args.udp_port = coalesce(args.udp_port, cfg_get(config, "record", "port"))
        return args

    if command in {"arm-test", "robot-test"}:
        apply_arm_test_config(args, config)
        return args

    if command == "replay":
        apply_replay_config(args, config)
        return args

    return args


def config_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def apply_teleop_config(args: argparse.Namespace, config: dict[str, Any]) -> None:
    preset_name = getattr(args, "preset", None)
    if preset_name:
        if preset_name not in TELEOP_PRESETS:
            raise ValueError(f"未知遥操作预设: {preset_name}")
        for key, value in TELEOP_PRESETS[preset_name]["overrides"].items():
            if getattr(args, key, None) is None:
                setattr(args, key, value)

    args.host = coalesce(getattr(args, "host", None), cfg_get(config, "rosbridge", "host"))
    args.port = coalesce(getattr(args, "port", None), cfg_get(config, "rosbridge", "port"))
    args.udp_ip = coalesce(getattr(args, "udp_ip", None), cfg_get(config, "record", "ip"))
    args.udp_port = coalesce(getattr(args, "udp_port", None), cfg_get(config, "record", "port"))
    args.control_port = coalesce(getattr(args, "control_port", None), 18766)
    args.no_hotkeys = bool(getattr(args, "no_hotkeys", False))
    args.device_mode = coalesce(args.device_mode, cfg_get(config, "teleop", "device_mode"))
    args.skip_check = coalesce(args.skip_check, cfg_get(config, "teleop", "skip_check"))
    args.control_side = coalesce(args.control_side, cfg_get(config, "teleop", "control_side"))
    args.control_mode = coalesce(args.control_mode, cfg_get(config, "teleop", "control_mode"))
    args.ik_backend = coalesce(args.ik_backend, cfg_get(config, "teleop", "ik_backend"))
    args.ik_task = coalesce(args.ik_task, cfg_get(config, "teleop", "ik_task"))
    args.position_scale = coalesce(args.position_scale, cfg_get(config, "teleop", "position_scale"))
    args.workspace_calibration = resolve_path(
        coalesce(args.workspace_calibration, cfg_get(config, "workspace_calibration", "calibration_output"))
    )
    args.wrist_calibration = resolve_path(
        coalesce(args.wrist_calibration, cfg_get(config, "wrist_calibration", "calibration_output"))
    )
    args.hand_only = config_bool(coalesce(args.hand_only, cfg_get(config, "teleop", "hand_only")))
    args.orientation_scale = coalesce(args.orientation_scale, cfg_get(config, "teleop", "orientation_scale"))
    safe_teleop = coalesce(args.safe_teleop, cfg_get(config, "teleop", "safe_teleop"))
    args.safe_teleop = "true" if config_bool(safe_teleop) else "false"
    args.safe_rate = coalesce(args.safe_rate, cfg_get(config, "teleop", "safe_rate"))
    args.max_joint_delta_per_step = coalesce(args.max_joint_delta_per_step, cfg_get(config, "teleop", "max_joint_delta_per_step"))
    args.max_command_delta_from_baseline = coalesce(
        args.max_command_delta_from_baseline,
        cfg_get(config, "teleop", "max_command_delta_from_baseline"),
    )
    apply_teleop_startup_config(args, config)
    apply_skeleton_retarget_config(args, config, "teleop")
    apply_hand_ik_config(args, config)
    robot_command = coalesce(args.robot_command, cfg_get(config, "teleop", "robot_command"))
    args.robot_command = "true" if config_bool(robot_command) else "false"


def apply_arm_test_config(args: argparse.Namespace, config: dict[str, Any]) -> None:
    args.host = coalesce(args.host, cfg_get(config, "rosbridge", "host"))
    args.port = coalesce(args.port, cfg_get(config, "rosbridge", "port"))
    args.side = coalesce(args.side, cfg_get(config, "arm_test", "side"))
    args.scale = coalesce(args.scale, cfg_get(config, "arm_test", "scale"))
    args.min_delta = coalesce(args.min_delta, cfg_get(config, "arm_test", "min_delta"))
    args.max_delta = coalesce(args.max_delta, cfg_get(config, "arm_test", "max_delta"))
    args.spd = coalesce(args.spd, cfg_get(config, "arm_test", "spd"))
    args.cur = coalesce(args.cur, cfg_get(config, "arm_test", "cur"))
    args.hold_seconds = coalesce(args.hold_seconds, cfg_get(config, "arm_test", "hold_seconds"))
    args.restore_seconds = coalesce(args.restore_seconds, cfg_get(config, "arm_test", "restore_seconds"))
    args.finish_pose = coalesce(args.finish_pose, cfg_get(config, "arm_test", "finish_pose"))
    args.connect_timeout = coalesce(args.connect_timeout, cfg_get(config, "rosbridge", "connect_timeout"))
    args.status_timeout = coalesce(args.status_timeout, cfg_get(config, "rosbridge", "status_timeout"))
    args.feedback_threshold = coalesce(args.feedback_threshold, cfg_get(config, "arm_test", "feedback_threshold"))
    args.hand_delta = coalesce(args.hand_delta, cfg_get(config, "arm_test", "hand_delta"))
    args.hand_feedback_threshold = coalesce(
        args.hand_feedback_threshold,
        cfg_get(config, "arm_test", "hand_feedback_threshold"),
    )
    args.arm_only = coalesce(args.arm_only, cfg_get(config, "arm_test", "arm_only"))
    args.execute = False if getattr(args, "dry_run", None) else coalesce(args.execute, cfg_get(config, "arm_test", "execute"))
    args.yes = coalesce(args.yes, cfg_get(config, "arm_test", "yes"))


def apply_replay_config(args: argparse.Namespace, config: dict[str, Any]) -> None:
    configured_input = resolve_path(cfg_get(config, "replay", "input"))
    args.input = coalesce(args.input, configured_input)
    args.host = coalesce(args.host, cfg_get(config, "rosbridge", "host"))
    args.port = coalesce(args.port, cfg_get(config, "rosbridge", "port"))
    args.control_side = coalesce(args.control_side, cfg_get(config, "replay", "control_side"))
    args.control_mode = coalesce(args.control_mode, cfg_get(config, "replay", "control_mode"))
    args.ik_backend = coalesce(args.ik_backend, cfg_get(config, "replay", "ik_backend"))
    args.ik_task = coalesce(args.ik_task, cfg_get(config, "replay", "ik_task"))
    args.rate = coalesce(args.rate, cfg_get(config, "replay", "rate"))
    args.max_frames = coalesce(args.max_frames, cfg_get(config, "replay", "max_frames"))
    args.stride = coalesce(args.stride, cfg_get(config, "replay", "stride"))
    args.position_scale = coalesce(args.position_scale, cfg_get(config, "replay", "position_scale"))
    args.workspace_calibration = resolve_path(
        coalesce(args.workspace_calibration, cfg_get(config, "workspace_calibration", "calibration_output"))
    )
    args.wrist_calibration = resolve_path(
        coalesce(args.wrist_calibration, cfg_get(config, "wrist_calibration", "calibration_output"))
    )
    args.hand_only = config_bool(coalesce(args.hand_only, cfg_get(config, "replay", "hand_only")))
    args.orientation_scale = coalesce(args.orientation_scale, cfg_get(config, "replay", "orientation_scale"))
    args.max_position_step = coalesce(args.max_position_step, cfg_get(config, "replay", "max_position_step"))
    args.max_angular_step = coalesce(args.max_angular_step, cfg_get(config, "replay", "max_angular_step"))
    args.max_joint_delta_per_step = coalesce(args.max_joint_delta_per_step, cfg_get(config, "replay", "max_joint_delta_per_step"))
    args.max_command_delta_from_baseline = coalesce(args.max_command_delta_from_baseline, cfg_get(config, "replay", "max_command_delta_from_baseline"))
    apply_skeleton_retarget_config(args, config, "replay")
    apply_hand_ik_config(args, config)
    args.spd = coalesce(args.spd, cfg_get(config, "replay", "spd"))
    args.cur = coalesce(args.cur, cfg_get(config, "replay", "cur"))
    args.connect_timeout = coalesce(args.connect_timeout, cfg_get(config, "rosbridge", "connect_timeout"))
    args.status_timeout = coalesce(args.status_timeout, cfg_get(config, "rosbridge", "status_timeout"))
    args.restore_seconds = coalesce(args.restore_seconds, cfg_get(config, "replay", "restore_seconds"))
    args.prepose = coalesce(args.prepose, cfg_get(config, "replay", "prepose"))
    args.prepose_seconds = coalesce(args.prepose_seconds, cfg_get(config, "replay", "prepose_seconds"))
    args.prepose_steps = coalesce(args.prepose_steps, cfg_get(config, "replay", "prepose_steps"))
    args.use_robot_status = coalesce(args.use_robot_status, cfg_get(config, "replay", "use_robot_status"))
    args.allow_risk = coalesce(args.allow_risk, cfg_get(config, "replay", "allow_risk"))
    args.streaming = coalesce(args.streaming, cfg_get(config, "replay", "streaming"))
    args.execute = coalesce(args.execute, cfg_get(config, "replay", "execute"))
    args.yes = coalesce(args.yes, cfg_get(config, "replay", "yes"))


def apply_wrist_calibration_config(args: argparse.Namespace, config: dict[str, Any]) -> None:
    args.stage = coalesce(getattr(args, "stage", None), "all")
    args.input = resolve_path(getattr(args, "input", None))
    args.device_mode = coalesce(getattr(args, "device_mode", None), cfg_get(config, "wrist_calibration", "device_mode"))
    args.ip = coalesce(getattr(args, "ip", None), cfg_get(config, "wrist_calibration", "ip"))
    args.port = coalesce(getattr(args, "port", None), cfg_get(config, "wrist_calibration", "port"))
    args.side = coalesce(getattr(args, "side", None), cfg_get(config, "wrist_calibration", "side"))
    args.group_seconds = coalesce(getattr(args, "group_seconds", None), cfg_get(config, "wrist_calibration", "group_seconds"))
    args.capture_output = resolve_path(
        coalesce(getattr(args, "capture_output", None), cfg_get(config, "wrist_calibration", "capture_output"))
    )
    args.calibration_output = resolve_path(
        coalesce(getattr(args, "calibration_output", None), cfg_get(config, "wrist_calibration", "calibration_output"))
    )
    for key in (
        "min_samples",
        "min_rotation_excitation",
        "min_rotation_rank",
        "max_outlier_fraction",
        "max_pivot_rms",
        "max_pivot_p95",
        "max_wrist_validation_rms",
        "huber_delta",
    ):
        setattr(args, key, coalesce(getattr(args, key, None), cfg_get(config, "wrist_calibration", key)))


def apply_workspace_calibration_config(args: argparse.Namespace, config: dict[str, Any]) -> None:
    args.stage = coalesce(getattr(args, "stage", None), "all")
    args.input = resolve_path(getattr(args, "input", None))
    args.device_mode = coalesce(getattr(args, "device_mode", None), cfg_get(config, "workspace_calibration", "device_mode"))
    args.ip = coalesce(getattr(args, "ip", None), cfg_get(config, "workspace_calibration", "ip"))
    args.port = coalesce(getattr(args, "port", None), cfg_get(config, "workspace_calibration", "port"))
    args.side = coalesce(getattr(args, "side", None), cfg_get(config, "workspace_calibration", "side"))
    args.capture_output = resolve_path(
        coalesce(getattr(args, "capture_output", None), cfg_get(config, "workspace_calibration", "capture_output"))
    )
    args.calibration_output = resolve_path(
        coalesce(getattr(args, "calibration_output", None), cfg_get(config, "workspace_calibration", "calibration_output"))
    )
    args.wrist_calibration = resolve_path(
        coalesce(getattr(args, "wrist_calibration", None), cfg_get(config, "wrist_calibration", "calibration_output"))
    )
    args.overwrite = config_bool(coalesce(getattr(args, "overwrite", None), cfg_get(config, "workspace_calibration", "overwrite")))
    for key in (
        "capture_rate",
        "home_seconds",
        "move_seconds",
        "hold_seconds",
        "min_direction_displacement",
        "max_direction_rms",
        "min_valid_rate",
        "min_direction_cosine",
        "max_opposite_direction_cosine",
        "position_error_threshold",
        "orientation_error_threshold",
        "joint_margin_rad",
        "safe_boundary_ratio",
        "scan_step",
        "scan_max",
        "control_frame",
        "robot_home_q",
    ):
        setattr(args, key, coalesce(getattr(args, key, None), cfg_get(config, "workspace_calibration", key)))


def command_prefix(args: argparse.Namespace) -> list[str]:
    if getattr(args, "python", None):
        py_path = Path(str(args.python)).expanduser()
        if py_path.is_file():
            return [str(py_path)]
    if getattr(args, "conda_env", None):
        current_env = os.environ.get("CONDA_DEFAULT_ENV")
        if current_env == str(args.conda_env):
            return [sys.executable]
        return ["conda", "run", "--no-capture-output", "-n", str(args.conda_env), "python"]
    return [str(getattr(args, "python", None) or sys.executable)]


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"缺少入口文件: {path}")


def check_import(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def check_environment(include_teleop: bool = False) -> int:
    print(f"ROOT_DIR={ROOT_DIR}")
    print(f"SOURCE_DIR={SOURCE_DIR}")
    print(f"PYTHON={sys.executable}")
    print(f"CONFIG={CONFIG_PATH}")

    ok = True
    for path in (
        SOURCE_DIR,
        RECORDER_ENTRY,
        TELEOP_ENTRY,
        ARM_TEST_ENTRY,
        REPLAY_ENTRY,
        PROTOCOL_ENTRY,
        VISUALIZER_ENTRY,
    ):
        exists = path.exists()
        print(f"CHECK_PATH {'OK' if exists else 'FAIL'} {path}")
        ok = ok and exists

    modules = list(REQUIRED_MODULES)
    if include_teleop:
        modules.extend(TELEOP_REQUIRED_MODULES)

    for module_name in modules:
        exists = check_import(module_name)
        print(f"CHECK_MODULE {'OK' if exists else 'FAIL'} {module_name}")
        ok = ok and exists

    if not ok:
        print("CHECK_RESULT FAIL")
        return 1

    print("CHECK_RESULT OK")
    return 0


def run_child(command: list[str], cwd: Path | None = None) -> int:
    print("RUN", " ".join(str(part) for part in command))
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    return subprocess.call(command, cwd=cwd or SOURCE_DIR, env=env)


def run_preflight_cli(args: argparse.Namespace) -> int:
    require_file(PREFLIGHT_ENTRY)
    command = command_prefix(args) + [
        str(PREFLIGHT_ENTRY),
        "--config", str(args.config),
        "--host", str(args.host),
        "--port", str(args.port),
        "--udp-ip", str(args.udp_ip),
        "--udp-port", str(args.udp_port),
        "--listen-seconds", str(getattr(args, "listen_seconds", 1.0)),
    ]
    if getattr(args, "no_topic_probe", False):
        command.append("--no-topic-probe")
    if getattr(args, "json", False):
        command.append("--json")
    return run_child(command)


def run_web_panel(args: argparse.Namespace) -> int:
    require_file(WEB_PANEL_ENTRY)
    command = command_prefix(args) + [
        str(WEB_PANEL_ENTRY),
        "--host", str(getattr(args, "host", "0.0.0.0")),
        "--port", str(getattr(args, "port", 8780)),
        "--config", str(args.config),
    ]
    return run_child(command, cwd=ROOT_DIR)


def _is_reusable_direct_wrist_calibration(path: Path | None) -> bool:
    if path is None or not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    if payload.get("valid") is not True or payload.get("control_point") != "anatomical_wrist":
        return False
    sides = payload.get("sides")
    if not isinstance(sides, dict):
        return False
    for side in ("left", "right"):
        side_data = sides.get(side)
        if not isinstance(side_data, dict):
            return False
        if side_data.get("valid") is not True or side_data.get("position_source") != "wrist_joint":
            return False
    return True


def run_wrist_calibration(args: argparse.Namespace) -> int:
    require_file(WRIST_CALIBRATION_ENTRY)
    stage = str(args.stage)
    command = command_prefix(args) + [str(WRIST_CALIBRATION_ENTRY), stage]
    if stage in {"analyze", "validate"}:
        input_path = args.input or args.calibration_output
        if input_path is None:
            raise ValueError(f"wrist-calibrate --stage {stage} 需要 --input")
        command.append(str(input_path))
    if stage in {"all", "capture"}:
        command.extend(
            (
                "--ip", str(args.ip),
                "--port", str(args.port),
                "--device-mode", str(args.device_mode),
                "--side", str(args.side),
                "--group-seconds", str(args.group_seconds),
                "--output", str(args.capture_output),
            )
        )
    if stage == "validate":
        command.extend(("--side", str(args.side)))
    if stage in {"all", "analyze"}:
        command.extend(
            (
                "--calibration-output", str(args.calibration_output),
                "--min-samples", str(args.min_samples),
                "--min-rotation-excitation", str(args.min_rotation_excitation),
                "--min-rotation-rank", str(args.min_rotation_rank),
                "--max-outlier-fraction", str(args.max_outlier_fraction),
                "--max-pivot-rms", str(args.max_pivot_rms),
                "--max-pivot-p95", str(args.max_pivot_p95),
                "--max-wrist-validation-rms", str(args.max_wrist_validation_rms),
                "--huber-delta", str(args.huber_delta),
            )
        )
    return run_child(command)


def run_workspace_calibration(args: argparse.Namespace) -> int:
    require_file(WORKSPACE_CALIBRATION_ENTRY)
    command = command_prefix(args) + [
        str(WORKSPACE_CALIBRATION_ENTRY),
        "--stage", str(args.stage),
        "--device-mode", str(args.device_mode),
        "--ip", str(args.ip),
        "--port", str(args.port),
        "--side", str(args.side),
        "--capture-output", str(args.capture_output),
        "--calibration-output", str(args.calibration_output),
        "--capture-rate", str(args.capture_rate),
        "--home-seconds", str(args.home_seconds),
        "--move-seconds", str(args.move_seconds),
        "--hold-seconds", str(args.hold_seconds),
        "--min-direction-displacement", str(args.min_direction_displacement),
        "--max-direction-rms", str(args.max_direction_rms),
        "--min-valid-rate", str(args.min_valid_rate),
        "--min-direction-cosine", str(args.min_direction_cosine),
        "--max-opposite-direction-cosine", str(args.max_opposite_direction_cosine),
        "--position-error-threshold", str(args.position_error_threshold),
        "--orientation-error-threshold", str(args.orientation_error_threshold),
        "--joint-margin-rad", str(args.joint_margin_rad),
        "--safe-boundary-ratio", str(args.safe_boundary_ratio),
        "--scan-step", str(args.scan_step),
        "--scan-max", str(args.scan_max),
        "--control-frame", str(args.control_frame),
    ]
    if args.input is not None:
        command.extend(("--input", str(args.input)))
    if args.wrist_calibration is not None:
        command.extend(("--wrist-calibration", str(args.wrist_calibration)))
    if args.overwrite:
        command.append("--overwrite")
    if args.robot_home_q:
        command.append("--robot-home-q")
        command.extend(str(value) for value in args.robot_home_q)
    return run_child(command)


def run_combined_calibration(args: argparse.Namespace) -> int:
    config = args.launcher_config
    wrist_path = resolve_path(cfg_get(config, "wrist_calibration", "calibration_output"))
    final_path = resolve_path(cfg_get(config, "workspace_calibration", "calibration_output"))
    if wrist_path is None or final_path is None:
        raise ValueError("标定输出路径未配置")

    reusable = _is_reusable_direct_wrist_calibration(wrist_path)
    wrist_args = make_menu_args(
        args,
        "wrist-calibrate",
        stage="validate" if reusable else "all",
        input=wrist_path if reusable else None,
        device_mode=getattr(args, "device_mode", None),
        ip=getattr(args, "ip", None),
        port=getattr(args, "port", None),
    )
    wrist_code = run_wrist_calibration(wrist_args)
    if wrist_code != 0:
        return wrist_code

    final_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path = final_path.with_name(f".{final_path.stem}.{int(time.time() * 1_000_000)}.candidate.json")
    workspace_args = make_menu_args(
        args,
        "workspace-calibrate",
        stage="all",
        wrist_calibration=wrist_path,
        calibration_output=candidate_path,
        overwrite=True,
        device_mode=getattr(args, "device_mode", None),
        ip=getattr(args, "ip", None),
        port=getattr(args, "port", None),
    )
    try:
        ws_code = run_workspace_calibration(workspace_args)
        if ws_code == 0 and candidate_path.is_file():
            os.replace(candidate_path, final_path)
            return 0
        return ws_code if ws_code != 0 else 1
    finally:
        candidate_path.unlink(missing_ok=True)


def run_record(args: argparse.Namespace) -> int:
    require_file(RECORDER_ENTRY)
    command = command_prefix(args) + [
        str(RECORDER_ENTRY),
        "--device-mode",
        str(args.device_mode),
        "--ip",
        str(args.ip),
        "--port",
        str(args.port),
        "--output",
        str(args.output),
        "--flush-every",
        str(args.flush_every),
        "--diagnostic-samples",
        str(args.diagnostic_samples),
        "--diagnostic-bytes",
        str(args.diagnostic_bytes),
    ]
    if args.duration is not None:
        command += ["--duration", str(args.duration)]
    if args.no_raw:
        command.append("--no-raw")
    if args.no_jsonl:
        command.append("--no-jsonl")
    return run_child(command)


def run_visualize(args: argparse.Namespace) -> int:
    require_file(VISUALIZER_ENTRY)
    command = [
        sys.executable,
        str(VISUALIZER_ENTRY),
        str(args.input),
        "--output", str(args.output),
        "--session", str(args.session),
        "--max-points", str(args.max_points),
    ]
    if args.open:
        command.append("--open")
    return run_child(command)


def run_teleop(args: argparse.Namespace) -> int:
    require_file(TELEOP_ENTRY)
    if args.device_mode == "controller":
        print(
            "TELEOP_UNSUPPORTED_DEVICE_MODE controller: 已识别现场 C8 FF 帧，"
            "但厂商字段布局尚未验证。为避免生成错误关节命令，实时遥操作已拒绝启动。"
        )
        print(
            "请先执行: python run_ik.py record --device-mode controller --duration 10"
        )
        return 2
    if not args.skip_check:
        check_code = check_environment(include_teleop=True)
        if check_code != 0:
            print("遥操作依赖检查未通过。若你已在 ROS2 环境中启动，可在配置 teleop.skip_check=true 跳过。")
            return check_code
    command = command_prefix(args) + [
        str(TELEOP_ENTRY),
        "--host", str(args.host),
        "--port", str(args.port),
        "--udp-ip", str(args.udp_ip),
        "--udp-port", str(args.udp_port),
        "--control-port", str(args.control_port),
        "--device-mode", str(args.device_mode),
        "--control-side", str(args.control_side),
        "--control-mode", str(args.control_mode),
        "--ik-backend", str(args.ik_backend),
        "--ik-task", str(args.ik_task),
        "--position-scale", str(args.position_scale),
        "--orientation-scale", str(args.orientation_scale),
        "--safe-teleop", str(args.safe_teleop),
        "--safe-rate", str(args.safe_rate),
        "--max-joint-delta-per-step", str(args.max_joint_delta_per_step),
        "--max-command-delta-from-baseline", str(args.max_command_delta_from_baseline),
        "--hand-control-json", json.dumps(args.launcher_config["hand_control"], separators=(",", ":")),
        "--robot-command", str(args.robot_command),
    ]
    if getattr(args, "no_hotkeys", False):
        command.append("--no-hotkeys")
    if args.workspace_calibration is not None and args.workspace_calibration.is_file():
        command.extend(("--workspace-calibration", str(args.workspace_calibration)))
    if args.wrist_calibration is not None and args.wrist_calibration.is_file():
        command.extend(("--wrist-calibration", str(args.wrist_calibration)))
    append_teleop_startup_cli(command, args)
    append_skeleton_retarget_cli(command, args)
    append_hand_ik_cli(command, args)
    if args.hand_only:
        command.append("--hand-only")
    return run_child(command)


def run_arm_test(args: argparse.Namespace) -> int:
    require_file(ARM_TEST_ENTRY)
    command = command_prefix(args) + [
        str(ARM_TEST_ENTRY),
        "--host",
        str(args.host),
        "--port",
        str(args.port),
        "--side",
        str(args.side),
        "--scale",
        str(args.scale),
        "--min-delta",
        str(args.min_delta),
        "--max-delta",
        str(args.max_delta),
        "--spd",
        str(args.spd),
        "--cur",
        str(args.cur),
        "--hold-seconds",
        str(args.hold_seconds),
        "--restore-seconds",
        str(args.restore_seconds),
        "--finish-pose",
        str(args.finish_pose),
        "--connect-timeout",
        str(args.connect_timeout),
        "--status-timeout",
        str(args.status_timeout),
        "--feedback-threshold",
        str(args.feedback_threshold),
        "--hand-delta",
        str(args.hand_delta),
        "--hand-feedback-threshold",
        str(args.hand_feedback_threshold),
    ]
    if args.arm_only:
        command.append("--arm-only")
    if args.execute:
        command.append("--execute")
    if args.yes:
        command.append("--yes")
    return run_child(command)


def is_replay_candidate(path: Path) -> bool:
    parts = set(path.resolve().parts)
    return "self_test" not in parts


def latest_capture_session(args: argparse.Namespace) -> Path | None:
    config = args.launcher_config
    roots = [
        resolve_path(cfg_get(config, "record", "output")),
        ROOT_DIR / "data" / "launcher_test",
        DEFAULT_CAPTURE_DIR,
    ]
    candidates: list[Path] = []
    for root in roots:
        if root is None or not root.exists() or not is_replay_candidate(root):
            continue
        candidates.extend(path for path in root.glob("vr_*.csv") if path.is_file() and is_replay_candidate(path))
        for path in root.iterdir():
            if path.is_dir() and is_replay_candidate(path):
                csv_files = sorted(
                    (item for item in path.glob("vr_*.csv") if is_replay_candidate(item)),
                    key=lambda item: item.stat().st_mtime,
                    reverse=True,
                )
                if csv_files:
                    candidates.append(csv_files[0])
                elif (path / "frames.jsonl").is_file():
                    candidates.append(path)
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: item.stat().st_mtime, reverse=True)[0]


def resolve_replay_input(args: argparse.Namespace) -> Path | None:
    if args.input is not None:
        return Path(args.input).expanduser()
    if bool(cfg_get(args.launcher_config, "replay", "use_latest_capture")):
        selected = latest_capture_session(args)
        if selected is not None:
            print(f"使用最新数采 session: {selected}")
        return selected
    return None


def run_replay(args: argparse.Namespace) -> int:
    require_file(REPLAY_ENTRY)
    input_path = resolve_replay_input(args)
    if input_path is None:
        print("未配置 replay.input，也没有找到可回放的 vr_*.csv。请先数采，或在 run_ik_config.json 里设置 replay.input。")
        return 1

    command = command_prefix(args) + [
        str(REPLAY_ENTRY),
        str(input_path),
        "--host",
        str(args.host),
        "--port",
        str(args.port),
        "--control-side",
        str(args.control_side),
        "--control-mode",
        str(args.control_mode),
        "--ik-backend",
        str(args.ik_backend),
        "--ik-task",
        str(args.ik_task),
        "--rate",
        str(args.rate),
        "--stride",
        str(args.stride),
        "--position-scale",
        str(args.position_scale),
        "--orientation-scale",
        str(args.orientation_scale),
        "--max-position-step",
        str(args.max_position_step),
        "--max-angular-step",
        str(args.max_angular_step),
        "--max-joint-delta-per-step",
        str(args.max_joint_delta_per_step),
        "--max-command-delta-from-baseline",
        str(args.max_command_delta_from_baseline),
        "--hand-control-json",
        json.dumps(args.launcher_config["hand_control"], separators=(",", ":")),
        "--spd",
        str(args.spd),
        "--cur",
        str(args.cur),
        "--connect-timeout",
        str(args.connect_timeout),
        "--status-timeout",
        str(args.status_timeout),
        "--restore-seconds",
        str(args.restore_seconds),
        "--prepose",
        str(args.prepose),
        "--prepose-seconds",
        str(args.prepose_seconds),
        "--prepose-steps",
        str(args.prepose_steps),
    ]
    if args.workspace_calibration is not None and args.workspace_calibration.is_file():
        command.extend(("--workspace-calibration", str(args.workspace_calibration)))
    if args.wrist_calibration is not None and args.wrist_calibration.is_file():
        command.extend(("--wrist-calibration", str(args.wrist_calibration)))
    append_skeleton_retarget_cli(command, args)
    append_hand_ik_cli(command, args)
    if args.hand_only:
        command.append("--hand-only")
    if args.max_frames is not None:
        command += ["--max-frames", str(args.max_frames)]
    if args.use_robot_status:
        command.append("--use-robot-status")
    if args.allow_risk:
        command.append("--allow-risk")
    if args.streaming:
        command.append("--streaming")
    if args.execute:
        command.append("--execute")
    if args.yes:
        command.append("--yes")
    return run_child(command)


def run_compile_check(args: argparse.Namespace) -> int:
    files = [
        PROTOCOL_ENTRY,
        SOURCE_DIR / "mocap_csv_format.py",
        RECORDER_ENTRY,
        TELEOP_ENTRY,
        ARM_TEST_ENTRY,
        REPLAY_ENTRY,
        SOURCE_DIR / "teleop_direct_retarget.py",
        SOURCE_DIR / "teleop_hand_ik.py",
        SOURCE_DIR / "teleop_hand_control.py",
        SOURCE_DIR / "revo2_hand_ik_worker.py",
        SOURCE_DIR / "teleop_ik_adapters.py",
        SOURCE_DIR / "teleop_ik_core.py",
        SOURCE_DIR / "teleop_ik_ubtech_casadi.py",
        SOURCE_DIR / "teleop_ik_types.py",
        SOURCE_DIR / "teleop_mocap_calibration.py",
        SOURCE_DIR / "teleop_wrist_calibration.py",
        SOURCE_DIR / "teleop_startup_pose.py",
        SOURCE_DIR / "teleop_raise_template.py",
        SOURCE_DIR / "teleop_robot_constants.py",
        SOURCE_DIR / "teleop_joint_schema.py",
        VISUALIZER_ENTRY,
    ]
    command = command_prefix(args) + ["-m", "py_compile", *[str(path) for path in files]]
    return run_child(command)


def build_fake_mocap_packet() -> bytes:
    fmt = "<BBHHI 3f 188f 6H 6H 141f I"
    values: list[Any] = [1, 2, 3, 4, 123456]
    values += [0.0, 0.0, 0.0]
    rotations = [0.0] * 188
    positions = [0.0] * 141
    rotations[5 * 4 + 3] = 1.0
    rotations[9 * 4 + 3] = 1.0
    positions[5 * 3:5 * 3 + 3] = [0.1, 0.2, 0.3]
    positions[9 * 3:9 * 3 + 3] = [0.4, 0.5, 0.6]
    values.extend(rotations)
    values.extend([0] * 6)
    values.extend([0] * 6)
    values.extend(positions)
    values.append(789)
    return struct.pack(fmt, *values)


def send_fake_udp(port: int) -> None:
    time.sleep(0.5)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        packet = build_fake_mocap_packet()
        for _ in range(30):
            sock.sendto(packet, ("127.0.0.1", port))
            time.sleep(0.1)
        print(f"TEST_UDP_SENT bytes={len(packet)} port={port}")
    finally:
        sock.close()


def latest_session_meta(output: Path) -> dict[str, Any] | None:
    root = output.expanduser().resolve()
    if not root.exists():
        return None
    meta_files = sorted(root.glob("*.meta.json"), key=lambda item: item.stat().st_mtime, reverse=True)
    if not meta_files:
        return None
    with meta_files[0].open("r", encoding="utf-8") as file:
        return json.load(file)


def run_udp_record_test(args: argparse.Namespace) -> int:
    thread = threading.Thread(target=send_fake_udp, args=(args.port,), daemon=True)
    thread.start()
    command = command_prefix(args) + [
        str(RECORDER_ENTRY),
        "--ip",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--duration",
        "4.0",
        "--output",
        str(args.output),
        "--flush-every",
        "1",
    ]
    code = run_child(command)
    if code != 0:
        return code

    meta = latest_session_meta(args.output)
    valid_packets = 0 if meta is None else int(meta.get("valid_packets", 0))
    if valid_packets <= 0:
        print("TEST_RESULT FAIL udp_record_valid_packets=0")
        return 1
    print(f"TEST_UDP_VALID_PACKETS {valid_packets}")
    return 0


def run_test(args: argparse.Namespace) -> int:
    check_code = check_environment(include_teleop=False)
    if check_code != 0:
        return check_code

    compile_code = run_compile_check(args)
    if compile_code != 0:
        print("TEST_RESULT FAIL compile")
        return compile_code

    record_code = run_udp_record_test(args)
    if record_code != 0:
        print("TEST_RESULT FAIL udp_record")
        return record_code

    print("TEST_RESULT OK")
    return 0


def prompt_text(label: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default not in (None, "") else ""
    try:
        value = input(f"{label}{suffix}: ").strip()
    except EOFError:
        if default is not None:
            print(str(default))
            return str(default)
        return ""
    if value == "" and default is not None:
        return str(default)
    return value


def prompt_device_mode(default: str) -> str:
    labels = {"1": "glove", "2": "controller", "3": "auto"}
    reverse = {value: key for key, value in labels.items()}
    while True:
        print("设备模式: 1=手套 glove，2=手柄 controller，3=自动识别 auto")
        value = prompt_text("选择设备模式", reverse.get(default, "1"))
        mode = labels.get(value, value.strip().lower())
        if mode in labels.values():
            return mode
        print("设备模式必须是 1/2/3 或 glove/controller/auto。")


def make_menu_args(base: argparse.Namespace, command: str, **values: Any) -> argparse.Namespace:
    args = argparse.Namespace(
        command=command,
        config=getattr(base, "config", CONFIG_PATH),
        launcher_config=base.launcher_config,
        python=getattr(base, "python", sys.executable),
        conda_env=getattr(base, "conda_env", None),
        no_pause=getattr(base, "no_pause", False),
        **values,
    )

    def ensure_none_fields(*names: str) -> None:
        for name in names:
            if not hasattr(args, name):
                setattr(args, name, None)

    if command == "arm-test":
        ensure_none_fields(
            "host",
            "port",
            "side",
            "scale",
            "min_delta",
            "max_delta",
            "spd",
            "cur",
            "hold_seconds",
            "restore_seconds",
            "finish_pose",
            "connect_timeout",
            "status_timeout",
            "feedback_threshold",
            "hand_delta",
            "hand_feedback_threshold",
            "arm_only",
            "execute",
            "dry_run",
            "yes",
        )
        apply_arm_test_config(args, base.launcher_config)
    elif command == "replay":
        ensure_none_fields(
            "input",
            "host",
            "port",
            "control_side",
            "control_mode",
            "ik_backend",
            "ik_task",
            "rate",
            "max_frames",
            "stride",
            "position_scale",
            "workspace_calibration",
            "wrist_calibration",
            "hand_only",
            "orientation_scale",
            "max_position_step",
            "max_angular_step",
            "max_joint_delta_per_step",
            "max_command_delta_from_baseline",
            "spd",
            "cur",
            "connect_timeout",
            "status_timeout",
            "restore_seconds",
            "prepose",
            "prepose_seconds",
            "prepose_steps",
            "use_robot_status",
            "allow_risk",
            "streaming",
            "execute",
            "yes",
        )
        ensure_none_fields(*SKELETON_CONFIG_KEYS)
        ensure_none_fields(
            "hand_ik_compute",
            "hand_ik_sdk_root",
            "hand_ik_sdk_config",
            "hand_ik_library",
            "hand_ik_timeout",
            "hand_ik_diagnostic_csv",
        )
        apply_replay_config(args, base.launcher_config)
    elif command == "record":
        args.device_mode = coalesce(
            getattr(args, "device_mode", None),
            cfg_get(base.launcher_config, "record", "device_mode"),
        )
        args.ip = cfg_get(base.launcher_config, "record", "ip")
        args.port = cfg_get(base.launcher_config, "record", "port")
        args.duration = cfg_get(base.launcher_config, "record", "duration")
        args.output = resolve_path(cfg_get(base.launcher_config, "record", "output"))
        args.flush_every = cfg_get(base.launcher_config, "record", "flush_every")
        args.diagnostic_samples = cfg_get(base.launcher_config, "record", "diagnostic_samples")
        args.diagnostic_bytes = cfg_get(base.launcher_config, "record", "diagnostic_bytes")
        args.no_raw = not bool(cfg_get(base.launcher_config, "record", "save_raw"))
        args.no_jsonl = not bool(cfg_get(base.launcher_config, "record", "save_jsonl"))
    elif command == "teleop":
        ensure_none_fields(
            "preset",
            "host",
            "port",
            "udp_ip",
            "udp_port",
            "control_port",
            "no_hotkeys",
            "device_mode",
            "skip_check",
            "control_side",
            "control_mode",
            "ik_backend",
            "ik_task",
            "position_scale",
            "workspace_calibration",
            "wrist_calibration",
            "hand_only",
            "orientation_scale",
            "safe_teleop",
            "safe_rate",
            "max_joint_delta_per_step",
            "max_command_delta_from_baseline",
            "robot_command",
        )
        ensure_none_fields(*TELEOP_STARTUP_CONFIG_KEYS)
        ensure_none_fields(*SKELETON_CONFIG_KEYS)
        ensure_none_fields(
            "hand_ik_compute",
            "hand_ik_sdk_root",
            "hand_ik_sdk_config",
            "hand_ik_library",
            "hand_ik_timeout",
            "hand_ik_diagnostic_csv",
        )
        apply_teleop_config(args, base.launcher_config)
    elif command == "wrist-calibrate":
        ensure_none_fields(
            "stage",
            "input",
            "device_mode",
            "ip",
            "port",
            "side",
            "group_seconds",
            "capture_output",
            "calibration_output",
        )
        apply_wrist_calibration_config(args, base.launcher_config)
    elif command == "workspace-calibrate":
        ensure_none_fields(
            "stage",
            "input",
            "device_mode",
            "ip",
            "port",
            "side",
            "capture_output",
            "calibration_output",
            "wrist_calibration",
            "overwrite",
        )
        apply_workspace_calibration_config(args, base.launcher_config)
    elif command == "preflight":
        args.host = coalesce(getattr(args, "host", None), cfg_get(base.launcher_config, "rosbridge", "host"))
        args.port = coalesce(getattr(args, "port", None), cfg_get(base.launcher_config, "rosbridge", "port"))
        args.udp_ip = coalesce(getattr(args, "udp_ip", None), cfg_get(base.launcher_config, "record", "ip"))
        args.udp_port = coalesce(getattr(args, "udp_port", None), cfg_get(base.launcher_config, "record", "port"))
        args.listen_seconds = coalesce(getattr(args, "listen_seconds", None), 1.0)
        args.no_topic_probe = bool(getattr(args, "no_topic_probe", False))
        args.json = bool(getattr(args, "json", False))
    elif command == "test":
        args.port = cfg_get(base.launcher_config, "environment", "self_test_port")
        args.output = resolve_path(cfg_get(base.launcher_config, "environment", "self_test_output"))
    return args


def save_launcher_config(config_path: Path, config: dict[str, Any]) -> None:
    tmp_path = config_path.with_name(f".{config_path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(config, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp_path, config_path)


def run_menu_record(base: argparse.Namespace) -> int:
    config = base.launcher_config
    device_mode = prompt_device_mode(str(cfg_get(config, "record", "device_mode")))
    print(
        "数采配置: "
        f"device_mode={device_mode}, "
        f"UDP={cfg_get(config, 'record', 'ip')}:{cfg_get(config, 'record', 'port')}, "
        f"duration={cfg_get(config, 'record', 'duration')}, "
        f"output={resolve_path(cfg_get(config, 'record', 'output'))}"
    )
    return run_record(make_menu_args(base, "record", device_mode=device_mode))


def run_menu_replay(base: argparse.Namespace) -> int:
    config = base.launcher_config
    mode = "真机回放" if cfg_get(config, "replay", "execute") else "数据检查 + 命令预览"
    print(
        "回放配置: "
        f"mode={mode}, side={cfg_get(config, 'replay', 'control_side')}, "
        f"control_mode={cfg_get(config, 'replay', 'control_mode')}, "
        f"ik_backend={cfg_get(config, 'replay', 'ik_backend')}, "
        f"ik_task={cfg_get(config, 'replay', 'ik_task')}, "
        f"streaming={cfg_get(config, 'replay', 'streaming')}, "
        f"position_scale={cfg_get(config, 'replay', 'position_scale')}, "
        f"orientation_scale={cfg_get(config, 'replay', 'orientation_scale')}, "
        f"rate={cfg_get(config, 'replay', 'rate')}, max_frames={cfg_get(config, 'replay', 'max_frames')}, "
        f"rosbridge={cfg_get(config, 'rosbridge', 'host')}:{cfg_get(config, 'rosbridge', 'port')}"
    )
    return run_replay(make_menu_args(base, "replay"))


def run_menu_visualize(base: argparse.Namespace) -> int:
    return run_visualize(
        make_menu_args(
            base,
            "visualize",
            input=SOURCE_DIR / "log" / "mocap_ik_bridge.log",
            output=ROOT_DIR / "data" / "visualization" / "joint_commands.html",
            session="latest",
            max_points=5000,
            open=True,
        )
    )


def run_menu_arm_test(base: argparse.Namespace) -> int:
    config = base.launcher_config
    print(
        "手臂与双灵巧手链路检测会顺序发布小幅测试动作，并分别恢复测试开始时读取的基线。"
        f" side={cfg_get(config, 'arm_test', 'side')}, "
        f"finish_pose={cfg_get(config, 'arm_test', 'finish_pose')}, "
        f"rosbridge={cfg_get(config, 'rosbridge', 'host')}:{cfg_get(config, 'rosbridge', 'port')}"
    )
    return run_arm_test(make_menu_args(base, "arm-test"))


def run_menu_teleop(base: argparse.Namespace, preset: str | None = None) -> int:
    config = base.launcher_config
    args = make_menu_args(base, "teleop", preset=preset)
    preset_label = TELEOP_PRESETS[preset]["label"] if preset else "按当前 run_ik_config.json 配置"
    print(
        f"\n即将启动实时动捕遥操作 [{preset_label}]\n"
        f"  机器人 rosbridge : {args.host}:{args.port}\n"
        f"  动捕 UDP 监听    : {args.udp_ip}:{args.udp_port} ({args.device_mode})\n"
        f"  控制侧 / 仅手部  : {args.control_side} / hand_only={args.hand_only}\n"
        f"  位置 / 旋转缩放  : {args.position_scale} / {args.orientation_scale}\n"
        f"  安全限速 / 步长  : safe={args.safe_teleop}, {args.safe_rate}Hz, max_step={args.max_joint_delta_per_step} rad\n"
        f"  真机指令下发     : {'开启' if args.robot_command == 'true' else '关闭（演练模式）'}\n"
        "  运行中热键       : [空格]=暂停/恢复(离合器) | [R]=重设零位 | [+/-]=调缩放 | [1/2/3]=切臂 | [E]=急停 | [Q]=退出"
    )
    return run_teleop(args)


def run_menu_presets(base: argparse.Namespace) -> int:
    preset_keys = list(TELEOP_PRESETS.keys())
    print("\n=== 选择场景预设 ===")
    for idx, key in enumerate(preset_keys, start=1):
        item = TELEOP_PRESETS[key]
        print(f"{idx}. {item['label']} — {item['description']}")
    print("0. 返回主菜单")
    choice = prompt_text("选择预设编号", "1")
    if choice == "0":
        return 0
    if not choice.isdigit() or not (1 <= int(choice) <= len(preset_keys)):
        print("未知预设编号。")
        return 1
    return run_menu_teleop(base, preset=preset_keys[int(choice) - 1])


def run_menu_quick_config(base: argparse.Namespace) -> int:
    config = base.launcher_config
    print("\n=== 快速修改常用配置（直接回车保持不变）===")
    rb_host = prompt_text("机器人 Rosbridge IP", str(cfg_get(config, "rosbridge", "host")))
    rb_port = prompt_text("机器人 Rosbridge 端口", str(cfg_get(config, "rosbridge", "port")))
    udp_port = prompt_text("动捕手套 UDP 端口", str(cfg_get(config, "record", "port")))
    side = prompt_text("默认控制侧 (both/left/right)", str(cfg_get(config, "teleop", "control_side")))
    pos_scale = prompt_text("位置缩放 position_scale (0.2~1.2)", str(cfg_get(config, "teleop", "position_scale")))
    ori_scale = prompt_text("旋转缩放 orientation_scale (0.0~1.0)", str(cfg_get(config, "teleop", "orientation_scale")))
    safe_rate = prompt_text("安全发布频率 safe_rate (Hz)", str(cfg_get(config, "teleop", "safe_rate")))
    max_step = prompt_text("单步最大关节变化 max_joint_delta_per_step (rad)", str(cfg_get(config, "teleop", "max_joint_delta_per_step")))
    robot_cmd = prompt_text("开启真机下发 robot_command (true/false)", str(cfg_get(config, "teleop", "robot_command")).lower())
    hand_pub = prompt_text("开启灵巧手下发 hand_control.publish (true/false)", str(cfg_get(config, "hand_control", "publish")).lower())

    try:
        config["rosbridge"]["host"] = rb_host.strip()
        config["rosbridge"]["port"] = int(rb_port)
        config["record"]["port"] = int(udp_port)
        if side.strip() in {"both", "left", "right"}:
            config["teleop"]["control_side"] = side.strip()
        config["teleop"]["position_scale"] = float(pos_scale)
        config["teleop"]["orientation_scale"] = float(ori_scale)
        config["teleop"]["safe_rate"] = float(safe_rate)
        config["teleop"]["max_joint_delta_per_step"] = float(max_step)
        config["teleop"]["robot_command"] = config_bool(robot_cmd)
        config["hand_control"]["publish"] = config_bool(hand_pub)
        save_launcher_config(base.config, config)
        print(f"配置已保存到 {base.config}")
        return 0
    except Exception as exc:
        print(f"保存配置失败: {exc}")
        return 1


def print_menu(base: argparse.Namespace) -> None:
    cfg = base.launcher_config
    rb = f"{cfg_get(cfg, 'rosbridge', 'host')}:{cfg_get(cfg, 'rosbridge', 'port')}"
    udp = f"{cfg_get(cfg, 'record', 'ip')}:{cfg_get(cfg, 'record', 'port')}"
    pub_tag = "真机下发" if cfg_get(cfg, "teleop", "robot_command") else "演练不下发"
    print("\n==========================================")
    print("       天工 动捕遥操作 一键控制台")
    print("==========================================")
    print(f"  机器人: {rb} | 动捕UDP: {udp} | 模式: {pub_tag}")
    print(f"  Web面板: http://<本机IP>:8780")
    print("------------------------------------------")
    print("  1. 一键开始遥操作（按当前配置直接启动）")
    print("  2. 场景预设启动（安全双臂 / 流畅双臂 / 单臂 / 仅手 / 离线演练）")
    print("  3. 启动前一键体检（2秒全链路绿/红灯）")
    print("  4. 一键标定（手腕 + 工作空间向导）")
    print("  5. 工具箱（数采 / 回放 / 关节曲线 / 链路测试）")
    print("  6. 快速修改常用配置并保存")
    print("  7. 启动 Web 可视化遥控面板（前台）")
    print("  0. 退出")


def print_tools_menu() -> None:
    print("\n=== 工具箱 ===")
    print("1. VR UDP 数采")
    print("2. 数采动作回放")
    print("3. 查看最近一次关节角曲线")
    print("4. 手臂与双灵巧手链路测试（小幅动作并自动复位）")
    print("5. 基础依赖检查 + 编译与模拟 UDP 自测")
    print("0. 返回主菜单")


def wait_after_action(base: argparse.Namespace) -> None:
    if not getattr(base, "no_pause", False):
        try:
            input("\n操作结束，按回车返回菜单...")
        except EOFError:
            pass


def run_tools_menu(base: argparse.Namespace) -> int:
    while True:
        print_tools_menu()
        choice = prompt_text("选择工具项", "0")
        if choice == "0":
            return 0
        if choice == "1":
            code = run_menu_record(base)
        elif choice == "2":
            code = run_menu_replay(base)
        elif choice == "3":
            code = run_menu_visualize(base)
        elif choice == "4":
            code = run_menu_arm_test(base)
        elif choice == "5":
            code = run_test(make_menu_args(base, "test"))
        else:
            print("未知选项。")
            continue

        print(f"MENU_ACTION_EXIT_CODE {code}")
        wait_after_action(base)


def run_interactive_menu(base: argparse.Namespace) -> int:
    while True:
        print_menu(base)
        choice = prompt_text("选择操作", "1")
        if choice == "0":
            return 0
        if choice == "1":
            code = run_menu_teleop(base)
        elif choice == "2":
            code = run_menu_presets(base)
        elif choice == "3":
            code = run_preflight_cli(make_menu_args(base, "preflight"))
        elif choice == "4":
            code = run_combined_calibration(base)
        elif choice == "5":
            code = run_tools_menu(base)
        elif choice == "6":
            code = run_menu_quick_config(base)
        elif choice == "7":
            code = run_web_panel(make_menu_args(base, "web", host="0.0.0.0", port=8780))
        else:
            print("未知选项。")
            continue

        print(f"MENU_ACTION_EXIT_CODE {code}")
        wait_after_action(base)


def main() -> int:
    args = parse_args()
    if args.command is None or args.command == "menu":
        return run_interactive_menu(args)
    if args.command == "preflight":
        return run_preflight_cli(args)
    if args.command == "web":
        return run_web_panel(args)
    if args.command == "calibrate":
        return run_combined_calibration(args)
    if args.command == "wrist-calibrate":
        return run_wrist_calibration(args)
    if args.command == "workspace-calibrate":
        return run_workspace_calibration(args)
    if args.command == "check":
        return check_environment(include_teleop=args.teleop)
    if args.command == "test":
        return run_test(args)
    if args.command == "visualize":
        return run_visualize(args)
    if args.command == "record":
        return run_record(args)
    if args.command == "teleop":
        return run_teleop(args)
    if args.command in {"arm-test", "robot-test"}:
        return run_arm_test(args)
    if args.command == "replay":
        return run_replay(args)
    raise ValueError(f"未知命令: {args.command}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n操作已停止。")
        raise SystemExit(130) from None