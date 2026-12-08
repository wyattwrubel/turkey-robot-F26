"""
PanelDiagnostics.py — System Diagnostics

Owns everything related to the diagnostics panel:
  - Receiving sensor data (UWB, IMU, fused pose) and writing it to shared state
  - Receiving MacroState channel messages and updating sys_state
  - Receiving VisionObject channel messages and broadcasting them to clients

Inbound receivers (subscribe in main.py):
    pose_pub.subscribe(ui.diagnostics.RobotPose_Receiver)
    uwb_pub.subscribe(ui.diagnostics.UWB_Sensors_Receiver)
    imu_pub.subscribe(ui.diagnostics.Accelerometer_Receiver)
    macrostate_pub.subscribe(ui.diagnostics.MacroState_Receiver)
    vision_pub.subscribe(ui.diagnostics.VisionObject_Receiver)
    geofence_pub.subscribe(ui.Geofence_Receiver)       (contract C4)

No outbound publishing — diagnostics is display only.
"""

import math
import time

import numpy as np

from Robot import Robot


class PanelDiagnostics:

    def __init__(self, robot: Robot):
        self._robot = robot

    # ── Inbound receivers ─────────────────────────────────────────────────────

    async def RobotPose_Receiver(self, data) -> None:
        """
        Fused pose estimate.
        Expected: 1×3 array [X (m), Y (m), theta (rad)]
        """
        arr = np.asarray(data, dtype=float).flatten()
        if arr.size >= 3:
            self._robot.set_robot_pose(arr[0], arr[1], arr[2])
            self._robot.mark_seen("drivetrain")   # RobotPose comes only from the drivetrain
        else:
            print(f"[UI RobotPose_Receiver] Invalid Data '{data}'")   

    async def CanineAngle_Receiver(self, data) -> None:
        """
        Reported servo angles from canine driver
        Name: "FrontLeft", "FrontRight", "RearLeft", "RearRight", "Head"
        Angle: float (theta)
        """
        Name = data.get("Name", "")
        Angle = data.get("Angle", "")

        if Name is not None and Angle is not None:
            self._robot.set_servo(Name, Angle)
            self._robot.mark_seen("servos")
            # 12-08: real servos report the board link live, so the SERVOS light goes red on a
            # drop and green again when ServoDriver reconnects (None = simulated: leave it)
            link = data.get("Link")
            if link is not None:
                self._robot.set_sources({"servos": "real" if link else "missing"})
        else:
            print(f"[UI CanineAngle_Receiver] Invalid Data '{data}'")   

    async def CaninePose_Receiver(self, data) -> None: 
        """
        Recceives poses from state planner: 
        Id: "System" 
        Type: "Pose" 
        Data: IdlePose, AlertPo se, AggressivePose, WalkGait, ExcitedGait, AlertStep
        """

        Type = data.get("Type", "")
        Data = data.get("Data", "")
        if(Type == "Audio"):
            self._robot.set_audio(Data)

        LegalPoses = {"Stop", "IdlePose", "AlertPose", "AggressivePose", "WalkGait", "ExcitedGait", "AlertStep", "HeadScan"}
        if Data in LegalPoses and Type == "Pose": 
            self._robot.set_pose_cmd(Data)
            
    async def UWB_Sensors_Receiver(self, data) -> None:
        """
        Raw UWB position.
        Expected: 1×2 array [UWB_X (m), UWB_Y (m)]
        """
        arr = np.asarray(data, dtype=float).flatten()
        if arr.size >= 2:
            self._robot.set_uwb(arr[0], arr[1])
            self._robot.mark_seen("gps")          # W26 named this UWB; it's the GPS now
        else:
            print(f"[UI UWB_Sensors_Receiver] Invalid Data '{data}'")   

    async def Accelerometer_Receiver(self, data) -> None:
        """
        Raw IMU heading.
        Expected: 1×1 array [theta (rad)]
        """
        arr = np.asarray(data, dtype=float).flatten()
        if arr.size >= 1:
            self._robot.set_imu(arr[0])
            self._robot.mark_seen("imu")
        else:
            print(f"[UI Accelerometer_Receiver] Invalid Data '{data}'")    

    async def MacroState_Receiver(self, data: dict) -> None:
        """
        High-level system state from state planner.

          Id="Scan"     → sys_state = "Scanning"
          Id="Chase"    → sys_state = "Chase"
          Id="Alert"    → sys_state = "Alert"
          Id="Deter"    → sys_state = "Deter"      (deter mode: turkey confirmed, head + bark)
          Id="DeterIdle"→ sys_state = "DeterIdle"  (deter mode: armed, no turkey)
          Id="UnlockUI" → sys_state = "Scanning"  (auto mode restored)
        """

        mainstates = {
            "Scan":      "Scanning",
            "Chase":     "Chase",
            "Alert":     "Alert",
            "Deter":     "Deter",       # ModuleDeter (profile deter)
            "DeterIdle": "DeterIdle",
        }
        
        allowed_substates = {
            "TravelWaypoint", "StationaryScan", "StationaryCrouch", 
            "AggressivePursuit",  "BurstAttack", "GrowlAndChase", 
            "WatchfulDog", "TerritorialWarning", "ShortWarningBurst", "Stop"
        }

        state = mainstates.get(data.get("Id", ""))
        substate = data.get("Id", "")
        if state:
            self._robot.set_sys_state(state)
        elif (substate in allowed_substates):
            self._robot.set_sub_state(substate)
        else:
            print(f"[UI MacroState_Receiver] Invalid Data '{data}'")    

    async def VisionObject_Receiver(self, data: dict, broadcast_fn) -> None:
        """
        Detected object positions — broadcast directly to clients for map display.

          Turkeys: T×3 array [x, y, angle_rad]
          Humans:  P×3 array [x, y, angle_rad]

        broadcast_fn — pass CDSControlServer._broadcast
        """
        turkeys = np.asarray(data.get("Turkeys", []), dtype=float)
        humans  = np.asarray(data.get("Humans",  []), dtype=float)
        msg = {
            "type":    "vision",
            "turkeys": turkeys.tolist() if turkeys.size > 0 else [],
            "humans":  humans.tolist()  if humans.size  > 0 else [],
        }
        meta = data.get("Meta")   # onboard detector only (contract C2); the page shows it
        if meta:
            msg["meta"] = {
                "backend":    meta.get("backend"),
                "fps":        meta.get("fps"),
                "confidence": [float(c) for c in meta.get("confidence", [])],
                # per-turkey camera range for the Turkey Distance card (12-07)
                "range_m":    [float(r) for r in meta.get("range_m", [])],
            }
        await broadcast_fn(msg)

    async def Geofence_Receiver(self, data: dict, broadcast_fn) -> None:
        """
        Robot geofence state (contract C4), forwarded to the page's GEOFENCE dot:
          {"Id": "Geofence", "State": ..., "DistToEdge_m": ..., "Fix": ..., ...}
        """
        dist = data.get("DistToEdge_m")
        if not isinstance(dist, (int, float)) or not math.isfinite(dist):
            dist = None          # "unknown" carries NaN, which the page's JSON.parse rejects
        await broadcast_fn({
            "type":  "geofence",
            "state": data.get("State"),
            "dist":  dist,
            "fix":   data.get("Fix"),
        })

    _lidar_sent = 0.0
    LIDAR_UI_HZ = 30

    async def Lidar_Receiver(self, data: dict, broadcast_fn) -> None:
        """
        LiDAR summaries (Sensors/LidarPublisher.py, config/lidar.py RATE_HZ) for the page's LIDAR
        dot and the live LiDAR view (the binned scan). Every one marks the source as alive; the
        page gets at most LIDAR_UI_HZ a second (was 5 until 12-07; 30 for a smooth view, his ask).
          {"Id": "Lidar", "Front_m": ..., "Nearest_m": ..., "Bearing_deg": ..., "Points": ...}
        """
        self._robot.mark_seen("lidar")
        now = time.monotonic()
        if now - self._lidar_sent < 1.0 / self.LIDAR_UI_HZ - 0.002:   # 2 ms slack for jitter
            return
        self._lidar_sent = now
        await broadcast_fn({
            "type":    "lidar",
            "front":   data.get("Front_m"),
            # straight from the sensor since 12-07 (his call); robot-frame value if a sim lacks it
            "nearest": data.get("NearestRaw_m", data.get("Nearest_m")),
            "bearing": data.get("NearestRawBearing_deg", data.get("Bearing_deg")),
            "points":  data.get("Points"),
            "mode":    data.get("Mode"),
            "scan":    data.get("Scan"),
        })

    async def Slip_Receiver(self, data: dict) -> None: 
        """
        Slipping Reporting From Drivetrain: 
        0: No slip
        1: Warning of Slip
        2: Heavy slip, requires manual inspection
        """
        arr = np.asarray(data, dtype=float).flatten()
        if arr.size >= 1:
            self._robot.set_drivetrain_status(arr[0])
        else:
            print(f"[UI Slip_Receiver] Invalid Data '{data}'")

    async def MotionCommand_Receiver(self, data: dict) -> None:
        """
        Id: "Orient", "Move"
        Cmd: 1 x 3 numpy: [X, Y, theta]

        Id: "SpeedCap"
        Cmd: 1 x 1 numpy: [motor speed (m/s)]
        """

        id  = data.get("Id",  "")
        cmd = data.get("Cmd", "")

        if id == "Move":
            target = np.asarray(cmd, dtype=float).flatten()
            self._robot.set_target(target[0], target[1], 0, nav_type="Move")
        elif id == "Orient":
            target = np.asarray(cmd, dtype=float).flatten()
            self._robot.set_target(target[0], target[1], target[2], nav_type="Orient")
        elif id == "SpeedCap":
            speed = float(np.asarray(cmd, dtype=float).flatten()[0])
            self._robot.set_planner_cap(speed)          # not the slider (12-08)
        else:
            print(f"[UI MotionCommand_Receiver] Unknown Id '{id}'")

    async def TrajectoryTracker_Receiver(self, data: dict) -> None:
        """
        Receives MPC Feedback Protocol 6B messages from TrajectoryTracker.

        6.1  Id: "Reference"      — full reference trajectory on move command
        6.2  Id: "FeedbackMPC"    — live lookahead horizon each timestep
        6.3  Id: "ClearTrajectory"— destination reached, clear display
        """
        id  = data.get("Id", "")
        cmd = data.get("Cmd", None)

        if id == "Reference":
            arr = np.asarray(cmd, dtype=float)
            self._robot.set_reference_trajectory(arr)
        elif id == "FeedbackMPC":
            arr = np.asarray(cmd, dtype=float)
            self._robot.set_mpc_horizon(arr)
        elif id == "ClearTrajectory":
            self._robot.clear_trajectories()
        else:
            print(f"[UI TrajectoryTracker_Receiver] Unknown Id '{id}'")

    async def DriveCommand_Receiver(self, data:dict) -> None: 
        """
        Receives drive commands for display on UI
        Id: "System"
        Cmd: 1 x 2 numpy array [Left Motor Speed, Right Motor Speed]        
        """

        cmd = data.get("Cmd", None)
        if cmd: 
            self._robot.cmd_left = cmd[0]
            self._robot.cmd_right = cmd[1]
