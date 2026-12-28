# Real-Hardware 6-DoF VR Controller Teleoperation Validation (CVTE CARM A3)

To validate `vr_pose_bridge`'s Unity/OpenXR VR controller teleoperation pipeline end-to-end on real robotic hardware—not just in offline URDF simulation—we connected the unmodified `parse_controller_packet` + `VrControllerRetargeter` + `platform_ik` Pinocchio LM backend onto a real **6-DoF CVTE CARM A3 collaborative arm** (`A3_DM86_C`, firmware `1.0.260819`).

## 1. Architecture & Reproducibility

All validation artifacts live under [`examples/carm_a3_validation/`](../examples/carm_a3_validation/):

- [`carm_a3.urdf`](../examples/carm_a3_validation/carm_a3.urdf): Analytic 6-DoF URDF of CVTE CARM A3 verified against 100 random real-controller `forward_kine` queries (`0.003 mm` mean FK error).
- [`carm_a3_teleop_validation.py`](../examples/carm_a3_validation/carm_a3_teleop_validation.py): Wraps CARM A3's `platform_ik` LM solver into `vr_pose_bridge`'s 14-slot solver contract (`CarmA3SingleArmSolver`) and drives real localhost **Unity JSON UDP packets** (`coordinate_system = "unity"`, `50 Hz`) across a 4-phase teleoperation sequence:
  1. **Phase 1 — Clutch #1 (`activation_id=1`, 161 steps, 3.22 s)**: Simultaneous 3D relative translation + wrist roll/pitch/yaw (`±9°`) inside safe overhead workspace (`z ∈ [0.394, 0.419] m`).
  2. **Phase 2 — Unclutched Hand Teleport & Zero-Jump Re-Anchor (`15 frames`)**: Grip released (`enabled=False`) while virtual Unity controller moves `+180 mm / +35°`; verifies 100% command suppression and `0.0000 rad` joint jump upon Clutch #2 re-engagement (`activation_id=2`).
  3. **Phase 3 — Clutch #2 (`activation_id=2`, 161 steps, 3.22 s)**: Smooth 6-DoF figure-8 return to `HOME_Q`.
  4. **Phase 4 — Tracking-Loss Safety Latch (`10 frames`)**: Injects `tracked=False`, verifies `right_tracking_lost` invalidation, confirms commands remain blocked when `tracked` flickers back `True` without grip release, and verifies clean recovery only after explicit `enabled=False -> True`.

Reproduce the full UDP → Retarget → IK → Safety pipeline offline (no hardware required):

```bash
PLATFORM_IK_ROOT=/path/to/platform_ik \
  python examples/carm_a3_validation/carm_a3_teleop_validation.py
```

## 2. Measured Results (2026-12-28)

### A. End-to-End Software Pipeline (Real Localhost UDP Loopback, 347 Frames)

Source: [`examples/carm_a3_validation/offline_pipeline_report.json`](../examples/carm_a3_validation/offline_pipeline_report.json)

| Metric | Measured Value |
| :--- | :--- |
| UDP → Parse → Retarget → `platform_ik` LM → Safety Latency | **`0.513 ms`** median / `0.884 ms` P95 (`1.726 ms` max) |
| `platform_ik` LM Solve Time | **`0.120 ms`** median / `0.200 ms` P95 |
| Planned 6-DoF SE(3) Accuracy | **`0.0070 mm`** pos RMSE (`0.0141 mm` max) / **`0.0005°`** ori RMSE (`0.0012°` max) |
| Max Joint Step vs Velocity Guard (`0.48 rad/s @ 50 Hz`) | `0.00586 rad` (strictly `< 0.00960 rad` limit; `0` clipped steps) |
| Unclutched Suppression / Clutch Re-Anchor Jump | `15/15` suppressed / `3/3` re-anchors at **`0.0000 rad`** jump |
| Tracking-Loss & Flicker Safety Latch | `3/3` loss blocked, `3/3` flicker-without-release blocked, explicit release re-arm **PASS** |

### B. Live Real-Hardware Execution on CVTE CARM A3 (`track_joint @ 50 Hz`, `speed_level = 1.0`)

Source: [`examples/carm_a3_validation/real_hardware_report.json`](../examples/carm_a3_validation/real_hardware_report.json)

| Metric | Measured Real-Hardware Value |
| :--- | :--- |
| Streamed Trajectory & Actual Control Rate | `322` active steps at **`50.00 Hz`** (`loop_dt` median `20.00 ms`, P95 `20.14 ms`) |
| 6-DoF Position Tracking RMSE (140 ms servo-lag compensated) | **`3.692 mm`** (`Phase 1: 3.411 mm`, `Phase 3: 3.953 mm`) |
| 6-DoF Orientation Tracking RMSE (140 ms servo-lag compensated) | **`0.563°`** (`max 0.829°`; `Phase 1: 0.565°`, `Phase 3: 0.561°`) |
| Post-Settle Clutch Re-Anchor Joint Continuity (`0.35 s` hold) | **`0.252°`** max joint delta vs Clutch #2 first waypoint |
| Safety Incidents / E-Stop / Limit Violations | **0** (smooth return to `HOME_Q` verified) |

> **Hardware Note**: At the conservative validation speed setting (`speed_level = 1.0`), CARM A3's internal `track_joint` position filter introduces `~140 ms` interpolation lag during motion; during the `0.35 s` unclutched hold between Phase 1 and Phase 3, the arm smoothly finishes settling onto the final Phase 1 command (`5.042 mm` settling travel) and converges to within `0.252°` of the Clutch #2 re-anchor pose before resuming.
