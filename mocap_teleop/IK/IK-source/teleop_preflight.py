from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any


SOURCE_DIR = Path(__file__).resolve().parent
ROOT_DIR = SOURCE_DIR.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "run_ik_config.json"

REQUIRED_MODULES = ("numpy", "scipy", "roslibpy", "rclpy", "pinocchio", "casadi")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_path(root: Path, value: str | Path | None) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload if isinstance(payload, dict) else {}


def check_python_deps() -> dict[str, Any]:
    missing = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]
    if missing:
        return {
            "id": "python_deps",
            "title": "Python 与 ROS2/IK 依赖",
            "status": "fail",
            "detail": f"缺少依赖模块: {', '.join(missing)}",
            "data": {"missing": missing, "python": sys.executable},
        }
    return {
        "id": "python_deps",
        "title": "Python 与 ROS2/IK 依赖",
        "status": "ok",
        "detail": f"全部核心模块就绪 ({', '.join(REQUIRED_MODULES)})",
        "data": {"missing": [], "python": sys.executable},
    }


def check_ik_assets() -> dict[str, Any]:
    official_root = (
        ROOT_DIR.parent.parent
        / "tiangong2pro_ik_v0.2 2"
        / "tiangong2pro_ik_v0.2"
        / "tiangong2pro_ik"
    )
    urdf_path = official_root / "tienkung2_pro" / "urdf" / "tiangong2.0_pro.urdf"
    so_path = official_root / ".casadi_cache" / "ik_solver.so"
    missing: list[str] = []
    if not urdf_path.is_file():
        missing.append(f"URDF({urdf_path})")
    if not so_path.is_file():
        missing.append(f"ik_solver.so({so_path})")
    if missing:
        return {
            "id": "ik_assets",
            "title": "官方 IK 求解器与 URDF",
            "status": "fail",
            "detail": f"缺失文件: {', '.join(missing)}",
            "data": {"urdf": str(urdf_path), "solver_so": str(so_path)},
        }
    return {
        "id": "ik_assets",
        "title": "官方 IK 求解器与 URDF",
        "status": "ok",
        "detail": f"预编译求解器与 URDF 就绪 ({so_path.stat().st_size // 1024} KB)",
        "data": {"urdf": str(urdf_path), "solver_so": str(so_path)},
    }


def _inspect_calibration_json(path: Path | None) -> tuple[bool, str]:
    if path is None or not path.is_file():
        return False, "未找到文件（将使用默认相对映射）"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"JSON 解析失败: {exc}"
    if not isinstance(payload, dict):
        return False, "格式错误"
    if payload.get("valid") is not True:
        return False, "valid != true（建议重新标定）"
    return True, f"已验证 ({path.name})"


def check_calibrations(config: dict[str, Any], root_dir: Path = ROOT_DIR) -> dict[str, Any]:
    ws_path = _resolve_path(
        root_dir,
        config.get("workspace_calibration", {}).get("calibration_output", "data/workspace_calibration/calibration.json"),
    )
    wrist_path = _resolve_path(
        root_dir,
        config.get("wrist_calibration", {}).get("calibration_output", "data/wrist_calibration/calibration.json"),
    )
    ws_ok, ws_msg = _inspect_calibration_json(ws_path)
    wrist_ok, wrist_msg = _inspect_calibration_json(wrist_path)
    if ws_ok and wrist_ok:
        status = "ok"
        detail = f"工作空间与手腕标定均有效"
    elif ws_ok or wrist_ok:
        status = "warn"
        detail = f"工作空间: {ws_msg}；手腕: {wrist_msg}"
    else:
        status = "warn"
        detail = f"暂无有效标定，将使用默认相对映射（可运行一键标定提升精度）"
    return {
        "id": "calibrations",
        "title": "工作空间与手腕标定",
        "status": status,
        "detail": detail,
        "data": {
            "workspace_ok": ws_ok,
            "workspace_path": str(ws_path) if ws_path else None,
            "wrist_ok": wrist_ok,
            "wrist_path": str(wrist_path) if wrist_path else None,
        },
    }


def check_hand_sdk(config: dict[str, Any], root_dir: Path = ROOT_DIR) -> dict[str, Any]:
    hand_cfg = config.get("hand_ik", {})
    if not hand_cfg.get("compute", True):
        return {
            "id": "hand_sdk",
            "title": "Revo2 灵巧手 IK SDK",
            "status": "ok",
            "detail": "当前配置未启用灵巧手计算 (hand_ik.compute=false)",
            "data": {"enabled": False},
        }
    sdk_config = _resolve_path(
        root_dir,
        hand_cfg.get("sdk_config", "vendor/revo2_hand_ik_sdk/bin/conf/mocap_ik/mocap_ik_revo2_dual_hand_sdk.json"),
    )
    sdk_lib = _resolve_path(
        root_dir,
        hand_cfg.get("library", "vendor/revo2_hand_ik_sdk/lib/librevo2_ik_sdk.so.0.10.35"),
    )
    missing: list[str] = []
    if sdk_config is None or not sdk_config.is_file():
        missing.append("sdk_config")
    if sdk_lib is None or not sdk_lib.is_file():
        missing.append("library")
    if missing:
        return {
            "id": "hand_sdk",
            "title": "Revo2 灵巧手 IK SDK",
            "status": "warn",
            "detail": f"缺少灵巧手 SDK 文件: {', '.join(missing)}（双臂仍可运行）",
            "data": {"enabled": True, "missing": missing},
        }
    return {
        "id": "hand_sdk",
        "title": "Revo2 灵巧手 IK SDK",
        "status": "ok",
        "detail": f"SDK 配置与动态库就绪 ({sdk_lib.name})",
        "data": {"enabled": True, "library": str(sdk_lib)},
    }


def _probe_rosbridge_topics(host: str, port: int, timeout_s: float = 1.5) -> dict[str, Any]:
    """Read-only probe of /arm/status and /waist/status. Never advertises or publishes."""
    info: dict[str, Any] = {
        "arm_status": False,
        "arm_alarms": [],
        "waist_status": False,
        "waist_alarm": None,
        "error": None,
    }
    try:
        import roslibpy
    except Exception as exc:
        info["error"] = f"roslibpy 不可用: {exc}"
        return info

    arm_event = threading.Event()
    waist_event = threading.Event()
    client = roslibpy.Ros(host=host, port=port)
    arm_sub = None
    waist_sub = None
    try:
        client.run(timeout=max(0.8, timeout_s))
        if not client.is_connected:
            info["error"] = "WebSocket 握手未就绪"
            return info

        def on_arm(msg: dict[str, Any]) -> None:
            status = msg.get("status", [])
            if isinstance(status, list) and len(status) >= 14:
                alarms = [
                    (int(item.get("name", -1)), int(item.get("error", 0)))
                    for item in status
                    if int(item.get("error", 0)) != 0
                ]
                info["arm_status"] = True
                info["arm_alarms"] = alarms
                arm_event.set()

        def on_waist(msg: dict[str, Any]) -> None:
            status = msg.get("status", [])
            if isinstance(status, list):
                for item in status:
                    if int(item.get("name", -1)) == 31:
                        info["waist_status"] = True
                        err = int(item.get("error", 0))
                        info["waist_alarm"] = err if err != 0 else None
                        waist_event.set()
                        return

        arm_sub = roslibpy.Topic(client, "/arm/status", "bodyctrl_msgs/msg/MotorStatusMsg")
        waist_sub = roslibpy.Topic(client, "/waist/status", "bodyctrl_msgs/msg/MotorStatusMsg")
        arm_sub.subscribe(on_arm)
        waist_sub.subscribe(on_waist)

        deadline = time.monotonic() + max(0.5, timeout_s)
        while time.monotonic() < deadline:
            if arm_event.is_set() and waist_event.is_set():
                break
            time.sleep(0.05)
    except Exception as exc:
        info["error"] = str(exc)
    finally:
        for sub in (arm_sub, waist_sub):
            if sub is not None:
                try:
                    sub.unsubscribe()
                except Exception:
                    pass
        try:
            client.terminate()
        except Exception:
            pass
    return info


def check_rosbridge(
    host: str,
    port: int,
    tcp_timeout_s: float = 1.2,
    probe_topics: bool = True,
) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        with socket.create_connection((host, int(port)), timeout=tcp_timeout_s):
            rtt_ms = (time.perf_counter() - start) * 1000.0
    except OSError as exc:
        return {
            "id": "rosbridge",
            "title": "机器人 Rosbridge 通信",
            "status": "fail",
            "detail": f"无法连接 {host}:{port} ({exc})；请检查机器人开机、网线/IP 或 rosbridge 服务",
            "data": {"host": host, "port": int(port), "tcp_ok": False},
        }

    if not probe_topics:
        return {
            "id": "rosbridge",
            "title": "机器人 Rosbridge 通信",
            "status": "ok",
            "detail": f"TCP 连通 {host}:{port} ({rtt_ms:.1f} ms)",
            "data": {"host": host, "port": int(port), "tcp_ok": True, "rtt_ms": round(rtt_ms, 2)},
        }

    topic_info = _probe_rosbridge_topics(host, int(port), timeout_s=1.5)
    arm_ok = bool(topic_info["arm_status"])
    waist_ok = bool(topic_info["waist_status"])
    alarms = topic_info["arm_alarms"]
    waist_alarm = topic_info["waist_alarm"]
    data = {
        "host": host,
        "port": int(port),
        "tcp_ok": True,
        "rtt_ms": round(rtt_ms, 2),
        **topic_info,
    }
    if alarms or waist_alarm:
        return {
            "id": "rosbridge",
            "title": "机器人 Rosbridge 通信",
            "status": "fail",
            "detail": f"已连上 {host}:{port}，但检测到电机告警: arm={alarms}, waist={waist_alarm}",
            "data": data,
        }
    if arm_ok and waist_ok:
        return {
            "id": "rosbridge",
            "title": "机器人 Rosbridge 通信",
            "status": "ok",
            "detail": f"连通 {host}:{port} ({rtt_ms:.1f} ms)，/arm/status 与 /waist/status 反馈正常无告警",
            "data": data,
        }
    if arm_ok:
        return {
            "id": "rosbridge",
            "title": "机器人 Rosbridge 通信",
            "status": "warn",
            "detail": f"连通 {host}:{port}，/arm/status 正常，未收到 /waist/status（官方 IK 需要腰部反馈）",
            "data": data,
        }
    err_note = f" ({topic_info['error']})" if topic_info.get("error") else ""
    return {
        "id": "rosbridge",
        "title": "机器人 Rosbridge 通信",
        "status": "warn",
        "detail": f"TCP 连通 {host}:{port} ({rtt_ms:.1f} ms)，但 1.5s 内未收到 /arm/status 反馈{err_note}",
        "data": data,
    }


def _query_running_teleop_status(control_port: int) -> dict[str, Any] | None:
    if control_port <= 0:
        return None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{control_port}/status", timeout=0.6) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return None


def check_mocap_udp(
    ip: str,
    port: int,
    device_mode: str = "glove",
    listen_seconds: float = 1.0,
    control_port: int = 18766,
) -> dict[str, Any]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((ip, int(port)))
    except OSError as exc:
        sock.close()
        live = _query_running_teleop_status(control_port)
        if live is not None:
            udp_info = live.get("udp", {})
            hz = float(udp_info.get("hz", 0.0) or 0.0)
            age = udp_info.get("age_s")
            if hz > 0.0 and (age is None or age < 1.0):
                return {
                    "id": "mocap_udp",
                    "title": "动捕手套 UDP 数据流",
                    "status": "ok",
                    "detail": f"遥操作节点已占用 UDP {port}，当前实时频率约 {hz:.1f} Hz",
                    "data": {"port": int(port), "occupied_by_teleop": True, "hz": hz},
                }
            return {
                "id": "mocap_udp",
                "title": "动捕手套 UDP 数据流",
                "status": "warn",
                "detail": f"遥操作节点已监听 UDP {port}，当前未收到动捕数据包（请检查 VR/手套推流）",
                "data": {"port": int(port), "occupied_by_teleop": True, "hz": hz},
            }
        return {
            "id": "mocap_udp",
            "title": "动捕手套 UDP 数据流",
            "status": "warn",
            "detail": f"UDP 端口 {ip}:{port} 已被其他进程占用 ({exc})",
            "data": {"port": int(port), "occupied": True},
        }

    valid_packets = 0
    invalid_packets = 0
    raw_packets = 0
    first_ts: float | None = None
    last_ts: float | None = None
    parser = None
    try:
        if str(SOURCE_DIR) not in sys.path:
            sys.path.insert(0, str(SOURCE_DIR))
        from teleop_mocap_protocol import parse_mocap_packet

        parser = parse_mocap_packet
    except Exception:
        parser = None

    try:
        sock.settimeout(0.15)
        deadline = time.monotonic() + max(0.2, float(listen_seconds))
        while time.monotonic() < deadline:
            try:
                data, _ = sock.recvfrom(65535)
            except socket.timeout:
                continue
            now = time.monotonic()
            raw_packets += 1
            if parser is not None:
                try:
                    parser(data, time.time(), device_mode=device_mode)
                    valid_packets += 1
                except Exception:
                    invalid_packets += 1
                    continue
            else:
                valid_packets += 1
            if first_ts is None:
                first_ts = now
            last_ts = now
    finally:
        sock.close()

    span = max(0.05, (last_ts - first_ts) if (first_ts is not None and last_ts is not None and last_ts > first_ts) else float(listen_seconds))
    hz = (valid_packets - 1) / span if valid_packets >= 2 else (valid_packets / float(listen_seconds) if valid_packets else 0.0)
    data = {
        "ip": ip,
        "port": int(port),
        "raw_packets": raw_packets,
        "valid_packets": valid_packets,
        "invalid_packets": invalid_packets,
        "hz": round(hz, 1),
    }
    if valid_packets > 0:
        return {
            "id": "mocap_udp",
            "title": "动捕手套 UDP 数据流",
            "status": "ok",
            "detail": f"UDP {port} 收到 {valid_packets} 帧有效动捕数据（约 {hz:.1f} Hz）",
            "data": data,
        }
    if invalid_packets > 0:
        return {
            "id": "mocap_udp",
            "title": "动捕手套 UDP 数据流",
            "status": "warn",
            "detail": f"UDP {port} 收到 {invalid_packets} 个包但协议不匹配 (device_mode={device_mode})",
            "data": data,
        }
    return {
        "id": "mocap_udp",
        "title": "动捕手套 UDP 数据流",
        "status": "warn",
        "detail": f"UDP {port} 在 {listen_seconds:.1f}s 内未收到数据（穿戴动捕并开启推流后将自动接收）",
        "data": data,
    }


def run_preflight(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    host: str | None = None,
    port: int | None = None,
    udp_ip: str | None = None,
    udp_port: int | None = None,
    device_mode: str | None = None,
    control_port: int = 18766,
    listen_seconds: float = 1.0,
    probe_topics: bool = True,
) -> dict[str, Any]:
    config = _load_config(config_path)
    rb_cfg = config.get("rosbridge", {})
    rec_cfg = config.get("record", {})
    teleop_cfg = config.get("teleop", {})

    target_host = str(host or rb_cfg.get("host", "192.168.1.110"))
    target_port = int(port or rb_cfg.get("port", 9091))
    target_udp_ip = str(udp_ip or rec_cfg.get("ip", "0.0.0.0"))
    target_udp_port = int(udp_port or rec_cfg.get("port", 15000))
    target_device_mode = str(device_mode or teleop_cfg.get("device_mode", "glove"))

    checks = [
        check_python_deps(),
        check_ik_assets(),
        check_calibrations(config, root_dir=config_path.resolve().parent if config_path.is_file() else ROOT_DIR),
        check_hand_sdk(config, root_dir=config_path.resolve().parent if config_path.is_file() else ROOT_DIR),
        check_rosbridge(target_host, target_port, probe_topics=probe_topics),
        check_mocap_udp(
            target_udp_ip,
            target_udp_port,
            device_mode=target_device_mode,
            listen_seconds=listen_seconds,
            control_port=control_port,
        ),
    ]
    fail_count = sum(1 for item in checks if item["status"] == "fail")
    warn_count = sum(1 for item in checks if item["status"] == "warn")
    ok_count = sum(1 for item in checks if item["status"] == "ok")
    overall_ok = fail_count == 0
    if fail_count > 0:
        summary = f"发现 {fail_count} 项阻断问题、{warn_count} 项提醒，建议处理后再上真机"
    elif warn_count > 0:
        summary = f"核心就绪（{ok_count} 绿灯 / {warn_count} 提醒），可启动遥操作"
    else:
        summary = f"全部 {ok_count} 项绿灯通过，随时可以开始遥操作"
    return {
        "ok": overall_ok,
        "summary": summary,
        "checked_at": _utc_now(),
        "counts": {"ok": ok_count, "warn": warn_count, "fail": fail_count},
        "checks": checks,
    }


def format_preflight_report(report: dict[str, Any]) -> str:
    badges = {"ok": "[OK  ]", "warn": "[WARN]", "fail": "[FAIL]"}
    lines = ["=== 动捕遥操作启动前一键体检 ==="]
    for item in report.get("checks", []):
        badge = badges.get(item.get("status", "warn"), "[INFO]")
        lines.append(f"  {badge} {item.get('title')}: {item.get('detail')}")
    lines.append(f"体检结论: {report.get('summary')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="动捕遥操作启动前 2 秒快速体检（只读，不下发任何运动指令）")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--udp-ip", default=None)
    parser.add_argument("--udp-port", type=int, default=None)
    parser.add_argument("--device-mode", default=None)
    parser.add_argument("--control-port", type=int, default=18766)
    parser.add_argument("--listen-seconds", type=float, default=1.0)
    parser.add_argument("--no-topic-probe", action="store_true")
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式结果")
    args = parser.parse_args(argv)

    report = run_preflight(
        args.config,
        host=args.host,
        port=args.port,
        udp_ip=args.udp_ip,
        udp_port=args.udp_port,
        device_mode=args.device_mode,
        control_port=args.control_port,
        listen_seconds=args.listen_seconds,
        probe_topics=not args.no_topic_probe,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_preflight_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
