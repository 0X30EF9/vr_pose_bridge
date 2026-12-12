#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = ROOT_DIR / "IK-source"
DEFAULT_CONFIG_PATH = ROOT_DIR / "run_ik_config.json"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import run_ik  # noqa: E402
import teleop_preflight  # noqa: E402


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 0.6,
) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class TeleopManager:
    """管理单个实时动捕遥操作子进程、体检与配置读写。"""

    def __init__(
        self,
        config_path: Path = DEFAULT_CONFIG_PATH,
        control_port: int = 18766,
    ) -> None:
        self.config_path = config_path.expanduser().resolve()
        self.control_port = int(control_port)
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.current_preset: str | None = None
        self.last_exit_code: int | None = None
        self.started_at: float | None = None
        self.logs: deque[str] = deque(maxlen=250)
        self.last_preflight: dict[str, Any] | None = None

    def _append_log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self.lock:
            self.logs.append(f"[{ts}] {line.rstrip()}")

    def is_running(self) -> bool:
        with self.lock:
            if self.proc is None:
                return False
            code = self.proc.poll()
            if code is not None:
                self.last_exit_code = code
                self.proc = None
                return False
            return True

    def load_config(self) -> dict[str, Any]:
        return run_ik.load_config(self.config_path)

    def get_editable_config(self) -> dict[str, Any]:
        cfg = self.load_config()
        return {
            "rosbridge_host": str(run_ik.cfg_get(cfg, "rosbridge", "host")),
            "rosbridge_port": int(run_ik.cfg_get(cfg, "rosbridge", "port")),
            "udp_ip": str(run_ik.cfg_get(cfg, "record", "ip")),
            "udp_port": int(run_ik.cfg_get(cfg, "record", "port")),
            "device_mode": str(run_ik.cfg_get(cfg, "teleop", "device_mode")),
            "control_side": str(run_ik.cfg_get(cfg, "teleop", "control_side")),
            "position_scale": float(run_ik.cfg_get(cfg, "teleop", "position_scale")),
            "orientation_scale": float(run_ik.cfg_get(cfg, "teleop", "orientation_scale")),
            "safe_teleop": bool(run_ik.cfg_get(cfg, "teleop", "safe_teleop")),
            "safe_rate": float(run_ik.cfg_get(cfg, "teleop", "safe_rate")),
            "max_joint_delta_per_step": float(run_ik.cfg_get(cfg, "teleop", "max_joint_delta_per_step")),
            "startup_hold_seconds": float(run_ik.cfg_get(cfg, "teleop", "startup_hold_seconds")),
            "robot_command": bool(run_ik.cfg_get(cfg, "teleop", "robot_command")),
            "hand_publish": bool(run_ik.cfg_get(cfg, "hand_control", "publish")),
        }

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        cfg = self.load_config()
        if "rosbridge_host" in updates:
            cfg["rosbridge"]["host"] = str(updates["rosbridge_host"]).strip()
        if "rosbridge_port" in updates:
            cfg["rosbridge"]["port"] = int(updates["rosbridge_port"])
        if "udp_ip" in updates:
            cfg["record"]["ip"] = str(updates["udp_ip"]).strip()
        if "udp_port" in updates:
            cfg["record"]["port"] = int(updates["udp_port"])
        if "device_mode" in updates and str(updates["device_mode"]) in {"glove", "auto"}:
            cfg["teleop"]["device_mode"] = str(updates["device_mode"])
        if "control_side" in updates and str(updates["control_side"]) in {"both", "left", "right"}:
            cfg["teleop"]["control_side"] = str(updates["control_side"])
        if "position_scale" in updates:
            cfg["teleop"]["position_scale"] = max(0.1, min(1.5, float(updates["position_scale"])))
        if "orientation_scale" in updates:
            cfg["teleop"]["orientation_scale"] = max(0.0, min(1.0, float(updates["orientation_scale"])))
        if "safe_teleop" in updates:
            cfg["teleop"]["safe_teleop"] = run_ik.config_bool(updates["safe_teleop"])
        if "safe_rate" in updates:
            cfg["teleop"]["safe_rate"] = max(1.0, min(30.0, float(updates["safe_rate"])))
        if "max_joint_delta_per_step" in updates:
            cfg["teleop"]["max_joint_delta_per_step"] = max(0.01, min(0.20, float(updates["max_joint_delta_per_step"])))
        if "startup_hold_seconds" in updates:
            cfg["teleop"]["startup_hold_seconds"] = max(0.5, min(5.0, float(updates["startup_hold_seconds"])))
        if "robot_command" in updates:
            cfg["teleop"]["robot_command"] = run_ik.config_bool(updates["robot_command"])
        if "hand_publish" in updates:
            cfg["hand_control"]["publish"] = run_ik.config_bool(updates["hand_publish"])
        run_ik.save_launcher_config(self.config_path, cfg)
        self._append_log("已保存最新配置到 run_ik_config.json")
        return {"ok": True, "config": self.get_editable_config()}

    def run_preflight(self, probe_topics: bool = True, listen_seconds: float = 1.0) -> dict[str, Any]:
        report = teleop_preflight.run_preflight(
            self.config_path,
            control_port=self.control_port,
            listen_seconds=listen_seconds,
            probe_topics=probe_topics,
        )
        with self.lock:
            self.last_preflight = report
        self._append_log(f"一键体检完成: {report['summary']}")
        return report

    def build_teleop_command(self, preset: str | None = None) -> list[str]:
        cfg = self.load_config()
        base = argparse.Namespace(
            config=self.config_path,
            launcher_config=cfg,
            python=run_ik.cfg_get(cfg, "runtime", "python"),
            conda_env=run_ik.cfg_get(cfg, "runtime", "conda_env"),
            no_pause=True,
        )
        args = run_ik.make_menu_args(
            base,
            "teleop",
            preset=preset if preset else None,
            control_port=self.control_port,
            no_hotkeys=True,
            skip_check=True,
        )
        command = run_ik.command_prefix(args) + [
            str(run_ik.TELEOP_ENTRY),
            "--host", str(args.host),
            "--port", str(args.port),
            "--udp-ip", str(args.udp_ip),
            "--udp-port", str(args.udp_port),
            "--control-port", str(args.control_port),
            "--no-hotkeys",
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
            "--hand-control-json", json.dumps(cfg["hand_control"], separators=(",", ":")),
            "--robot-command", str(args.robot_command),
        ]
        if args.workspace_calibration is not None and args.workspace_calibration.is_file():
            command.extend(("--workspace-calibration", str(args.workspace_calibration)))
        if args.wrist_calibration is not None and args.wrist_calibration.is_file():
            command.extend(("--wrist-calibration", str(args.wrist_calibration)))
        run_ik.append_teleop_startup_cli(command, args)
        run_ik.append_skeleton_retarget_cli(command, args)
        run_ik.append_hand_ik_cli(command, args)
        if args.hand_only:
            command.append("--hand-only")
        return command

    def start(self, preset: str | None = None) -> dict[str, Any]:
        if self.is_running():
            return {"ok": False, "error": "遥操作节点已在运行中，请先停止后再重新启动"}
        if preset and preset not in run_ik.TELEOP_PRESETS:
            return {"ok": False, "error": f"未知预设: {preset}"}
        command = self.build_teleop_command(preset=preset)
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        with self.lock:
            self.logs.clear()
            self.last_exit_code = None
            self.current_preset = preset or "custom"
            self.started_at = time.time()
            self.proc = subprocess.Popen(
                command,
                cwd=SOURCE_DIR,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            proc = self.proc
        self._append_log(f"已启动遥操作 (预设={preset or '当前配置'}, PID={proc.pid})")
        reader = threading.Thread(target=self._read_output, args=(proc,), daemon=True)
        reader.start()
        return {"ok": True, "pid": proc.pid, "preset": self.current_preset}

    def _read_output(self, proc: subprocess.Popen[str]) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                self._append_log(line)
        except Exception:
            pass
        finally:
            code = proc.wait()
            with self.lock:
                if self.proc is proc:
                    self.proc = None
                    self.last_exit_code = code
            self._append_log(f"遥操作进程已退出 (exit_code={code})")

    def stop(self) -> dict[str, Any]:
        with self.lock:
            proc = self.proc
        if proc is None or proc.poll() is not None:
            with self.lock:
                self.proc = None
            return {"ok": True, "stopped": True, "message": "当前没有运行中的遥操作进程"}
        try:
            _http_json("POST", f"http://127.0.0.1:{self.control_port}/action", {"action": "stop"}, timeout=0.6)
        except Exception:
            pass
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            try:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=2.5)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()
        with self.lock:
            if self.proc is proc:
                self.last_exit_code = proc.poll()
                self.proc = None
        self._append_log("已安全停止遥操作进程")
        return {"ok": True, "stopped": True}

    def control(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = str(payload.get("action", "")).strip().lower()
        if action == "stop":
            return self.stop()
        if not self.is_running():
            # 也允许控制外部 CLI 启动的遥操作节点（只要 18766 在线）
            pass
        try:
            return _http_json(
                "POST",
                f"http://127.0.0.1:{self.control_port}/action",
                payload,
                timeout=1.0,
            )
        except Exception as exc:
            if action == "estop" and self.is_running():
                self.stop()
                return {"ok": True, "estop": True, "fallback_stopped": True}
            return {"ok": False, "error": f"未能连接遥操作控制端口 ({self.control_port}): {exc}"}

    def query_node_status(self) -> dict[str, Any] | None:
        if self.control_port <= 0:
            return None
        try:
            return _http_json("GET", f"http://127.0.0.1:{self.control_port}/status", timeout=0.4)
        except Exception:
            return None

    def get_state(self) -> dict[str, Any]:
        running = self.is_running()
        node_status = self.query_node_status()
        with self.lock:
            pid = self.proc.pid if self.proc is not None else None
            preset = self.current_preset
            exit_code = self.last_exit_code
            logs = list(self.logs)[-120:]
            last_preflight = self.last_preflight
        presets = [
            {
                "id": key,
                "label": item["label"],
                "description": item["description"],
                "overrides": item["overrides"],
            }
            for key, item in run_ik.TELEOP_PRESETS.items()
        ]
        if node_status is not None:
            overall_state = node_status.get("state", "running")
        elif running:
            overall_state = "starting"
        else:
            overall_state = "idle"
        return {
            "ok": True,
            "process_running": running or (node_status is not None),
            "managed_process": running,
            "pid": pid,
            "preset": preset,
            "last_exit_code": exit_code,
            "overall_state": overall_state,
            "node_status": node_status,
            "config": self.get_editable_config(),
            "presets": presets,
            "last_preflight": last_preflight,
            "logs": logs,
        }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>天工动捕遥操作控制台</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-2: #162033;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --blue: #3b82f6;
    --indigo: #6366f1;
    --teal: #14b8a6;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  .wrap { max-width: 1220px; margin: 0 auto; padding: 16px; }
  .header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding: 14px 18px; background: var(--panel);
    border: 1px solid var(--border); border-radius: 14px; margin-bottom: 14px;
  }
  .title { font-size: 20px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .badge {
    padding: 5px 12px; border-radius: 999px; font-size: 13px; font-weight: 700;
    background: #334155; color: #e2e8f0;
  }
  .badge.idle { background: #334155; color: #cbd5e1; }
  .badge.starting, .badge.waiting_mocap, .badge.waiting_robot { background: #1d4ed8; color: #eff6ff; }
  .badge.aligning { background: #b45309; color: #fef3c7; }
  .badge.running, .badge.hand_only { background: #15803d; color: #dcfce7; }
  .badge.paused { background: #d97706; color: #fffbeb; }
  .badge.estop { background: #b91c1c; color: #fee2e2; animation: pulse 1s infinite; }
  @keyframes pulse { 50% { opacity: 0.65; } }
  .meta-pills { display: flex; flex-wrap: wrap; gap: 8px; font-size: 13px; color: var(--muted); }
  .pill { background: var(--panel-2); border: 1px solid var(--border); padding: 4px 10px; border-radius: 8px; }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 16px; margin-bottom: 14px;
  }
  .card h2 { margin: 0 0 12px; font-size: 15px; color: #cbd5e1; font-weight: 600; display: flex; justify-content: space-between; align-items: center; }

  .action-bar { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
  button {
    border: none; border-radius: 11px; padding: 13px 14px; font-size: 15px; font-weight: 700;
    cursor: pointer; color: #fff; transition: transform .08s, opacity .15s, filter .15s;
  }
  button:hover:not(:disabled) { filter: brightness(1.1); }
  button:active:not(:disabled) { transform: scale(0.98); }
  button:disabled { opacity: 0.42; cursor: not-allowed; }
  .btn-start { background: var(--green); color: #052e16; }
  .btn-clutch { background: var(--amber); color: #1c1917; }
  .btn-clutch.resume { background: var(--blue); color: #fff; }
  .btn-rezero { background: var(--indigo); }
  .btn-estop { background: var(--red); }
  .btn-stop { background: #475569; }
  .btn-check { background: var(--teal); color: #042f2e; }
  .btn-sm { padding: 8px 12px; font-size: 13px; border-radius: 8px; }

  .align-box {
    display: none; background: #451a03; border: 1px solid #f59e0b; border-radius: 12px;
    padding: 14px 16px; margin-bottom: 14px;
  }
  .align-box.show { display: block; }
  .align-title { font-size: 16px; font-weight: 700; color: #fde68a; margin-bottom: 8px; }
  .progress-track { height: 12px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-bottom: 8px; }
  .progress-fill { height: 100%; background: linear-gradient(90deg, #f59e0b, #22c55e); width: 0%; transition: width .2s; }
  .align-hints { font-size: 14px; color: #fef3c7; }

  .presets { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; }
  .preset {
    background: var(--panel-2); border: 2px solid var(--border); border-radius: 11px;
    padding: 11px 12px; cursor: pointer; transition: border-color .15s, background .15s;
  }
  .preset:hover { border-color: #64748b; }
  .preset.selected { border-color: var(--green); background: #143026; }
  .preset-name { font-weight: 700; font-size: 14px; margin-bottom: 4px; }
  .preset-desc { font-size: 12px; color: var(--muted); }

  .grid-2 { display: grid; grid-template-columns: 1.2fr 1fr; gap: 14px; }
  @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }

  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(125px, 1fr)); gap: 8px; margin-bottom: 12px; }
  .metric { background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px; }
  .metric-k { font-size: 12px; color: var(--muted); }
  .metric-v { font-size: 18px; font-weight: 700; margin-top: 2px; }
  .ok { color: #4ade80; } .warn { color: #fbbf24; } .fail { color: #f87171; }

  .live-controls { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; padding: 10px 12px; background: var(--panel-2); border-radius: 10px; border: 1px solid var(--border); margin-bottom: 12px; }
  .live-controls label { font-size: 13px; color: var(--muted); display: flex; align-items: center; gap: 8px; }
  .side-btns { display: flex; gap: 6px; }
  .side-btn { background: #334155; padding: 6px 11px; font-size: 13px; border-radius: 8px; }
  .side-btn.active { background: var(--blue); }

  .preflight-list { display: grid; gap: 7px; }
  .pf-item {
    display: flex; align-items: flex-start; gap: 10px; padding: 9px 11px;
    background: var(--panel-2); border-radius: 9px; border-left: 4px solid #64748b; font-size: 13px;
  }
  .pf-item.ok { border-left-color: var(--green); }
  .pf-item.warn { border-left-color: var(--amber); }
  .pf-item.fail { border-left-color: var(--red); }
  .pf-tag { font-weight: 700; min-width: 48px; }

  .cfg-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; }
  .field label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .field input, .field select {
    width: 100%; background: var(--panel-2); border: 1px solid var(--border); color: var(--text);
    padding: 8px 10px; border-radius: 8px; font-size: 13px;
  }
  .field-check { display: flex; align-items: center; gap: 8px; padding-top: 18px; font-size: 13px; }
  .field-check input { width: auto; }

  .joints-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; }
  .joint-box { background: var(--panel-2); border: 1px solid var(--border); border-radius: 9px; padding: 9px; }
  .joint-row { display: flex; justify-content: space-between; padding: 2px 0; border-bottom: 1px dashed #253247; }
  .joint-row:last-child { border-bottom: none; }

  pre.logs {
    background: #020617; color: #cbd5e1; border: 1px solid var(--border); border-radius: 10px;
    padding: 10px; height: 220px; overflow-y: auto; margin: 0; font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace; white-space: pre-wrap; word-break: break-all;
  }
  .toast {
    position: fixed; right: 18px; bottom: 18px; background: #0f172a; border: 1px solid var(--teal);
    color: #e2e8f0; padding: 10px 14px; border-radius: 10px; font-size: 13px; display: none; z-index: 99;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }
  .hint-foot { font-size: 12px; color: var(--muted); margin-top: 6px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div class="title">
      <span>天工动捕遥操作控制台</span>
      <span id="stateBadge" class="badge idle">待机</span>
    </div>
    <div class="meta-pills">
      <span class="pill" id="pillRobot">机器人: --</span>
      <span class="pill" id="pillUdp">动捕UDP: --</span>
      <span class="pill" id="pillMode">模式: --</span>
    </div>
  </div>

  <div id="alignBox" class="align-box">
    <div class="align-title">正在进行自然下垂零位对齐 — 请双臂自然下垂保持静止</div>
    <div class="progress-track"><div id="alignFill" class="progress-fill"></div></div>
    <div id="alignHints" class="align-hints">等待动捕与机器人反馈...</div>
  </div>

  <div class="card">
    <h2>
      <span>核心操作</span>
      <span style="font-size:12px;color:var(--muted)">快捷键: 空格=离合器暂停/恢复 | Esc=急停</span>
    </h2>
    <div class="action-bar">
      <button id="btnStart" class="btn-start" onclick="startTeleop()">开始遥操作</button>
      <button id="btnClutch" class="btn-clutch" onclick="toggleClutch()" disabled>暂停（离合器）</button>
      <button id="btnRezero" class="btn-rezero" onclick="sendControl({action:'rezero'})" disabled>重设零位（无跳变）</button>
      <button id="btnEstop" class="btn-estop" onclick="triggerEstop()" disabled>急停 E-STOP</button>
      <button id="btnStop" class="btn-stop" onclick="stopTeleop()" disabled>停止退出</button>
      <button id="btnPreflight" class="btn-check" onclick="runPreflight()">一键体检 (2s)</button>
    </div>
  </div>

  <div class="card">
    <h2><span>1. 选择一键场景预设</span><span style="font-size:12px;color:var(--muted)" id="selectedPresetHint"></span></h2>
    <div id="presetsGrid" class="presets"></div>
  </div>

  <div class="grid-2">
    <div>
      <div class="card">
        <h2><span>2. 实时遥测与在线微调</span><span id="warnLine" style="font-size:12px;color:#fbbf24"></span></h2>
        <div class="live-controls">
          <label>位置缩放:
            <input id="liveScale" type="range" min="0.20" max="1.20" step="0.05" value="0.65" oninput="document.getElementById('liveScaleVal').textContent=Number(this.value).toFixed(2)+'x'" onchange="sendControl({action:'set_scale', value:Number(this.value)})" />
            <strong id="liveScaleVal">0.65x</strong>
          </label>
          <div class="side-btns">
            <button class="side-btn" id="side_left" onclick="sendControl({action:'set_side', side:'left'})">仅左臂</button>
            <button class="side-btn" id="side_both" onclick="sendControl({action:'set_side', side:'both'})">双臂</button>
            <button class="side-btn" id="side_right" onclick="sendControl({action:'set_side', side:'right'})">仅右臂</button>
          </div>
        </div>
        <div class="metrics">
          <div class="metric"><div class="metric-k">动捕频率</div><div class="metric-v" id="mUdpHz">-- Hz</div></div>
          <div class="metric"><div class="metric-k">IK 单帧耗时</div><div class="metric-v" id="mIkMs">-- ms</div></div>
          <div class="metric"><div class="metric-k">已下发 / 拦截</div><div class="metric-v" id="mFrames">0 / 0</div></div>
          <div class="metric"><div class="metric-k">手臂 / 腰部反馈</div><div class="metric-v" id="mRobotFb">--</div></div>
          <div class="metric"><div class="metric-k">灵巧手反馈</div><div class="metric-v" id="mHandFb">--</div></div>
          <div class="metric"><div class="metric-k">腕部残差 (mm)</div><div class="metric-v" id="mWristErr">--</div></div>
        </div>
        <div class="joints-grid">
          <div class="joint-box">
            <div style="font-weight:700;margin-bottom:5px;color:#93c5fd">左臂关节 (rad)</div>
            <div id="leftJoints">等待反馈...</div>
          </div>
          <div class="joint-box">
            <div style="font-weight:700;margin-bottom:5px;color:#fca5a5">右臂关节 (rad)</div>
            <div id="rightJoints">等待反馈...</div>
          </div>
        </div>
      </div>

      <div class="card">
        <h2><span>实时运行日志</span><span style="font-size:12px;color:var(--muted)">最近 120 行</span></h2>
        <pre id="logBox" class="logs">等待启动遥操作...</pre>
      </div>
    </div>

    <div>
      <div class="card">
        <h2><span>3. 启动前一键体检</span><span id="pfSummary" style="font-size:12px;color:var(--muted)">点击上方“一键体检”</span></h2>
        <div id="preflightList" class="preflight-list">
          <div class="pf-item"><span class="pf-tag">提示</span><span>启动前点一次“一键体检”，2 秒内检查 Python/ROS2、官方 IK、标定文件、灵巧手 SDK、机器人连接和动捕 UDP 推流。</span></div>
        </div>
      </div>

      <div class="card">
        <h2>
          <span>4. 常用配置（保存至 run_ik_config.json）</span>
          <button class="btn-sm btn-check" onclick="saveConfig()">保存配置</button>
        </h2>
        <div class="cfg-grid">
          <div class="field"><label>机器人 Rosbridge IP</label><input id="cfg_host" /></div>
          <div class="field"><label>Rosbridge 端口</label><input id="cfg_port" type="number" /></div>
          <div class="field"><label>动捕 UDP 端口</label><input id="cfg_udp_port" type="number" /></div>
          <div class="field"><label>默认控制侧</label>
            <select id="cfg_side"><option value="both">双臂 (both)</option><option value="left">仅左臂 (left)</option><option value="right">仅右臂 (right)</option></select>
          </div>
          <div class="field"><label>位置缩放 (0.1~1.5)</label><input id="cfg_pos_scale" type="number" step="0.05" /></div>
          <div class="field"><label>旋转缩放 (0.0~1.0)</label><input id="cfg_ori_scale" type="number" step="0.05" /></div>
          <div class="field"><label>安全发布频率 (Hz)</label><input id="cfg_safe_rate" type="number" step="1" /></div>
          <div class="field"><label>单步限幅 (rad)</label><input id="cfg_max_step" type="number" step="0.01" /></div>
          <div class="field-check"><input id="cfg_robot_cmd" type="checkbox" /><label for="cfg_robot_cmd" style="margin:0">开启真机指令下发</label></div>
          <div class="field-check"><input id="cfg_hand_pub" type="checkbox" /><label for="cfg_hand_pub" style="margin:0">开启灵巧手下发</label></div>
        </div>
        <div class="hint-foot">提示：若使用“场景预设”启动，将优先使用预设里的速度和控制侧参数，同时沿用这里的机器人 IP 与 UDP 端口。</div>
      </div>
    </div>
  </div>
</div>
<div id="toast" class="toast"></div>

<script>
const STATE_LABELS = {
  idle: '待机',
  starting: '启动中...',
  waiting_mocap: '等待动捕推流',
  waiting_robot: '等待机器人反馈',
  aligning: '自然下垂对齐中',
  running: '遥操作运行中',
  hand_only: '仅灵巧手运行中',
  paused: '已暂停（离合器分离）',
  estop: '急停激活！'
};
const JOINT_NAMES = ['肩Pitch','肩Roll','肩Yaw','肘Pitch','肘Yaw','腕Pitch','腕Roll'];

let selectedPreset = 'safe_both';
let configLoaded = false;
let latestState = null;

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = 'none'; }, 3000);
}

async function api(path, method = 'GET', body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  const resp = await fetch(path, opts);
  return await resp.json();
}

function renderPresets(presets) {
  const grid = document.getElementById('presetsGrid');
  if (grid.childElementCount === presets.length + 1) return;
  const all = [
    ...presets,
    { id: '', label: '按当前配置文件启动', description: '完全按照下方 run_ik_config.json 参数启动，不套用预设覆盖' }
  ];
  grid.innerHTML = all.map(p => `
    <div class="preset ${selectedPreset === p.id ? 'selected' : ''}" data-id="${p.id}" onclick="selectPreset('${p.id}')">
      <div class="preset-name">${p.label}</div>
      <div class="preset-desc">${p.description}</div>
    </div>
  `).join('');
  updatePresetHint(all);
}

function selectPreset(id) {
  selectedPreset = id;
  document.querySelectorAll('.preset').forEach(el => {
    el.classList.toggle('selected', el.getAttribute('data-id') === id);
  });
  const el = document.querySelector(`.preset[data-id="${id}"] .preset-name`);
  document.getElementById('selectedPresetHint').textContent = el ? `已选: ${el.textContent}` : '';
}

function updatePresetHint(all) {
  const found = all.find(p => p.id === selectedPreset);
  if (found) document.getElementById('selectedPresetHint').textContent = `已选: ${found.label}`;
}

function renderPreflight(report) {
  if (!report) return;
  document.getElementById('pfSummary').textContent = report.summary || '';
  const mapTag = { ok: '绿灯', warn: '提醒', fail: '异常' };
  document.getElementById('preflightList').innerHTML = (report.checks || []).map(c => `
    <div class="pf-item ${c.status}">
      <span class="pf-tag ${c.status}">${mapTag[c.status] || c.status}</span>
      <div><strong>${c.title}</strong><div style="color:var(--muted)">${c.detail}</div></div>
    </div>
  `).join('');
}

function fillConfigForm(cfg) {
  if (!cfg || configLoaded) return;
  document.getElementById('cfg_host').value = cfg.rosbridge_host ?? '';
  document.getElementById('cfg_port').value = cfg.rosbridge_port ?? 9091;
  document.getElementById('cfg_udp_port').value = cfg.udp_port ?? 15000;
  document.getElementById('cfg_side').value = cfg.control_side ?? 'both';
  document.getElementById('cfg_pos_scale').value = cfg.position_scale ?? 0.65;
  document.getElementById('cfg_ori_scale').value = cfg.orientation_scale ?? 0.35;
  document.getElementById('cfg_safe_rate').value = cfg.safe_rate ?? 8.0;
  document.getElementById('cfg_max_step').value = cfg.max_joint_delta_per_step ?? 0.06;
  document.getElementById('cfg_robot_cmd').checked = !!cfg.robot_command;
  document.getElementById('cfg_hand_pub').checked = !!cfg.hand_publish;
  configLoaded = true;
}

function renderJoints(elId, arr) {
  const el = document.getElementById(elId);
  if (!arr || arr.length < 7) {
    el.textContent = '等待机器人 /arm/status 反馈...';
    return;
  }
  el.innerHTML = JOINT_NAMES.map((name, i) => `
    <div class="joint-row"><span>${name}</span><span>${Number(arr[i]).toFixed(3)}</span></div>
  `).join('');
}

async function pollState() {
  try {
    const data = await api('/api/state');
    latestState = data;
    renderPresets(data.presets || []);
    fillConfigForm(data.config);
    if (data.last_preflight) renderPreflight(data.last_preflight);

    const st = data.overall_state || 'idle';
    const badge = document.getElementById('stateBadge');
    badge.className = 'badge ' + st;
    badge.textContent = STATE_LABELS[st] || st;

    const cfg = data.config || {};
    const ns = data.node_status;
    document.getElementById('pillRobot').textContent = `机器人: ${cfg.rosbridge_host}:${cfg.rosbridge_port}`;
    document.getElementById('pillUdp').textContent = `动捕UDP: ${cfg.udp_port}`;
    document.getElementById('pillMode').textContent = ns
      ? (ns.robot_command_enabled ? `真机下发 (${ns.control_side})` : '离线演练(不下发)')
      : (cfg.robot_command ? '配置: 真机下发' : '配置: 离线演练');

    const running = !!data.process_running;
    document.getElementById('btnStart').disabled = running;
    document.getElementById('btnStop').disabled = !running;
    document.getElementById('btnClutch').disabled = !ns;
    document.getElementById('btnRezero').disabled = !ns || !!ns.estop;
    document.getElementById('btnEstop').disabled = !running;

    const clutchBtn = document.getElementById('btnClutch');
    if (ns && ns.estop) {
      clutchBtn.textContent = '解除急停';
      clutchBtn.className = 'btn-clutch resume';
    } else if (ns && ns.paused) {
      clutchBtn.textContent = '恢复跟随（无跳变）';
      clutchBtn.className = 'btn-clutch resume';
    } else {
      clutchBtn.textContent = '暂停（离合器）';
      clutchBtn.className = 'btn-clutch';
    }

    const alignBox = document.getElementById('alignBox');
    if (ns && !ns.hand_only && !ns.startup_locked) {
      alignBox.classList.add('show');
      const pct = Math.round(((ns.startup && ns.startup.progress) || 0) * 100);
      document.getElementById('alignFill').style.width = pct + '%';
      const hints = (ns.startup && ns.startup.hints_zh) || ['请保持自然下垂'];
      document.getElementById('alignHints').textContent = `[${pct}%] ` + hints.join(' ｜ ');
    } else {
      alignBox.classList.remove('show');
    }

    if (ns) {
      document.getElementById('mUdpHz').textContent = `${ns.udp.hz ?? 0} Hz`;
      document.getElementById('mIkMs').textContent = ns.metrics.last_ik_cost_ms != null ? `${ns.metrics.last_ik_cost_ms} ms` : '-- ms';
      document.getElementById('mFrames').textContent = `${ns.metrics.frames_published} / ${ns.metrics.frames_rejected}`;
      const armOk = ns.robot_state.arm_ready;
      const waistOk = ns.robot_state.waist_ready;
      document.getElementById('mRobotFb').innerHTML = `<span class="${armOk?'ok':'warn'}">臂${armOk?'正常':'缺失'}</span> / <span class="${waistOk?'ok':'warn'}">腰${waistOk?'正常':'缺失'}</span>`;
      const lh = ns.robot_state.hand_ready.left, rh = ns.robot_state.hand_ready.right;
      document.getElementById('mHandFb').innerHTML = `<span class="${lh?'ok':'warn'}">左${lh?'正常':'--'}</span> / <span class="${rh?'ok':'warn'}">右${rh?'正常':'--'}</span>`;
      const we = ns.metrics.last_wrist_errors_mm || {};
      const errParts = Object.entries(we).map(([k,v]) => `${k==='left'?'左':'右'}${v}`);
      document.getElementById('mWristErr').textContent = errParts.length ? errParts.join(' / ') : '--';
      document.getElementById('warnLine').textContent = ns.metrics.last_warning || '';

      const activeSlider = document.activeElement === document.getElementById('liveScale');
      if (!activeSlider) {
        document.getElementById('liveScale').value = ns.position_scale;
        document.getElementById('liveScaleVal').textContent = Number(ns.position_scale).toFixed(2) + 'x';
      }
      ['left','both','right'].forEach(s => {
        document.getElementById('side_' + s).classList.toggle('active', ns.control_side === s);
      });
      const q = ns.robot_state.arm_q;
      if (q && q.length >= 14) {
        renderJoints('leftJoints', q.slice(0, 7));
        renderJoints('rightJoints', q.slice(7, 14));
      }
    } else {
      document.getElementById('warnLine').textContent = '';
    }

    const logBox = document.getElementById('logBox');
    const newLogs = (data.logs || []).join('\n') || '等待启动遥操作...';
    if (logBox.textContent !== newLogs) {
      const atBottom = logBox.scrollTop + logBox.clientHeight >= logBox.scrollHeight - 24;
      logBox.textContent = newLogs;
      if (atBottom) logBox.scrollTop = logBox.scrollHeight;
    }
  } catch (e) {
    // ignore transient poll errors
  }
}

async function startTeleop() {
  const res = await api('/api/start', 'POST', { preset: selectedPreset || null });
  toast(res.ok ? '遥操作已启动' : ('启动失败: ' + res.error));
  pollState();
}

async function stopTeleop() {
  const res = await api('/api/stop', 'POST', {});
  toast(res.ok ? '已停止遥操作' : ('停止失败: ' + res.error));
  pollState();
}

async function toggleClutch() {
  const ns = latestState && latestState.node_status;
  if (ns && ns.estop) {
    await sendControl({ action: 'clear_estop' });
  } else {
    await sendControl({ action: 'toggle_pause' });
  }
}

async function triggerEstop() {
  await sendControl({ action: 'estop' });
}

async function sendControl(payload) {
  const res = await api('/api/control', 'POST', payload);
  toast(res.ok ? `已执行: ${payload.action}` : ('操作失败: ' + res.error));
  pollState();
}

async function runPreflight() {
  const btn = document.getElementById('btnPreflight');
  btn.disabled = true;
  btn.textContent = '体检中...';
  try {
    const res = await api('/api/preflight', 'POST', {});
    renderPreflight(res);
    toast(res.summary || '体检完成');
  } finally {
    btn.disabled = false;
    btn.textContent = '一键体检 (2s)';
  }
}

async function saveConfig() {
  const payload = {
    rosbridge_host: document.getElementById('cfg_host').value,
    rosbridge_port: Number(document.getElementById('cfg_port').value),
    udp_port: Number(document.getElementById('cfg_udp_port').value),
    control_side: document.getElementById('cfg_side').value,
    position_scale: Number(document.getElementById('cfg_pos_scale').value),
    orientation_scale: Number(document.getElementById('cfg_ori_scale').value),
    safe_rate: Number(document.getElementById('cfg_safe_rate').value),
    max_joint_delta_per_step: Number(document.getElementById('cfg_max_step').value),
    robot_command: document.getElementById('cfg_robot_cmd').checked,
    hand_publish: document.getElementById('cfg_hand_pub').checked
  };
  const res = await api('/api/config', 'POST', payload);
  toast(res.ok ? '配置已保存（下次启动生效）' : ('保存失败: ' + res.error));
  configLoaded = false;
  pollState();
}

document.addEventListener('keydown', (e) => {
  const tag = (e.target && e.target.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
  if (e.code === 'Space' && latestState && latestState.node_status) {
    e.preventDefault();
    toggleClutch();
  } else if (e.code === 'Escape' && latestState && latestState.process_running) {
    e.preventDefault();
    triggerEstop();
  }
});

pollState();
setInterval(pollState, 500);
</script>
</body>
</html>
"""


def build_web_handler(manager: TeleopManager):
    class WebHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(max(0, min(length, 131072)))
            if not body:
                return {}
            parsed = json.loads(body.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in {"/", "/index.html"}:
                self._send_bytes(200, "text/html; charset=utf-8", INDEX_HTML.encode("utf-8"))
                return
            if path == "/api/state":
                self._send_json(200, manager.get_state())
                return
            if path == "/api/config":
                self._send_json(200, {"ok": True, "config": manager.get_editable_config()})
                return
            if path == "/health":
                self._send_json(200, {"ok": True, "service": "tianyi-teleop-web"})
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
                if path == "/api/preflight":
                    probe_topics = bool(body.get("probe_topics", True))
                    listen_seconds = float(body.get("listen_seconds", 1.0))
                    self._send_json(200, manager.run_preflight(probe_topics=probe_topics, listen_seconds=listen_seconds))
                    return
                if path == "/api/start":
                    preset = body.get("preset")
                    self._send_json(200, manager.start(preset=preset if preset else None))
                    return
                if path == "/api/stop":
                    self._send_json(200, manager.stop())
                    return
                if path == "/api/control":
                    self._send_json(200, manager.control(body))
                    return
                if path == "/api/config":
                    self._send_json(200, manager.update_config(body))
                    return
                self._send_json(404, {"ok": False, "error": "not_found"})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    return WebHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8780,
    config_path: Path = DEFAULT_CONFIG_PATH,
    control_port: int = 18766,
) -> tuple[ThreadingHTTPServer, TeleopManager]:
    manager = TeleopManager(config_path=config_path, control_port=control_port)
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((host, int(port)), build_web_handler(manager))
    return server, manager


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="天工动捕遥操作本地 Web 控制台")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--control-port", type=int, default=18766)
    args = parser.parse_args(argv)

    server, manager = create_server(
        host=args.host,
        port=args.port,
        config_path=args.config,
        control_port=args.control_port,
    )

    def _handle_signal(signum: int, _frame: Any) -> None:
        print(f"\n收到信号 {signum}，正在关闭 Web 控制台与遥操作进程...", flush=True)
        manager.stop()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    print(f"TELEOP_WEB_READY http://{args.host}:{args.port} (config={args.config})", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        manager.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
