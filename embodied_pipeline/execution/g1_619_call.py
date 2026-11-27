"""619 G1 single numeric-goal call (2026-11-27 joint-test note v2), no GUI.

Implements the group-2 side of "给组2_619_G1联调方式_20261127_v2.txt" on top of the
existing NavigationClient (TCP bridge) and Ros2NavigationClient (ROS2 Action).
One operator-entered stand pose per approval, sent at most once, never retried.
No scene-object binding, three-stage plan, BBOX policy or start pose is needed.

Boundaries kept explicit in every record:
  * s_* are zeros recorded as the request start, not a measured pose and never
    used to reset localisation; the reference point is the MID-360/FAST-LIO IMU.
  * result 4 + success + "arrived" only returns control to the task layer; it is
    not a tolerance/physical-stop acceptance and implies nothing about grasping.
  * v2 sections 7-9: the stand pose needs a human-confirmed >= 0.45 m clearance
    (no map clearance data here, so the human source is recorded); the navigation
    side runs static_test (no dynamic avoidance); reason-specific host decisions
    and "two consecutive failures -> stop and ask a human" hold further sends.
  * the bridge token is never written; the log refuses any line containing it.
"""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import threading
import uuid

from .._legacy import ROOT
from . import field_pending
from .tcp_protocol import FIELD_LIMITS, POSE_KEYS, clean, validate_goal

FRAME_619 = "d3_619_slam_world_x_forward_y_left_z_up_m"
DEFAULT_PENDING = ROOT / "outputs/field_control_state/pending_client.json"
DEFAULT_HOST = "192.168.123.164"
DEFAULT_PORT = 8888
TOKEN_ENV = "FIELD_BRIDGE_TOKEN"
ACTION_NAME = "/nav/navigate_to"
ACTION_TYPE = "nav_interfaces/action/NavigateTo"
LOG_NAME = "g1_619_calls.jsonl"
SPEC_NOTE = "给组2_619_G1联调方式_20261127_v2.txt"
TRANSPORTS = ("tcp", "ros2")
MAX_SOURCE_ACTION_ID = 128
TERMINAL_KINDS = ("result", "goal_rejected", "dispatch_rejected")
MIN_CLEARANCE_M = 0.45  # v2 section 9 hard requirement for the stand pose.
# v2 section 8 reasons seen on the robot -> host decision. Unlisted reasons keep
# their raw string and fall back to the generic failure branch (stop, ask).
STOP_ASK_REASONS = ("start_in_obstacle", "coarse_turn_align_limit", "fine_passage_blocked")
ADMISSION_REASONS = ("start_failed",)
RESET_REAUTHORISE_REASONS = ("fine_lateral_exceeded",)
UNKNOWN_EFFECT_REASONS = ("timeout",)
MAX_CONSECUTIVE_FAILURES = 2
NOT_COUNTED_AS_FAILURE = ("arrived", "cancelled")


def now():
    return datetime.now(timezone.utc).isoformat()


def map_bounds():
    """Client-side copy of an old 619 grid extent; advisory only, never a gate."""
    from ..ui.navigation_plot import Grid
    grid = Grid()
    return {"x": grid.bounds[:2], "y": grid.bounds[2:], "grid_sha256": grid.sha256,
            "basis": "client_copy_of_old_619_grid_extent_advisory_not_a_send_condition"}


def extent_note(goal, bounds):
    """Advisory text when the stand pose lies outside the local map copy."""
    if not bounds:
        return None
    (x0, x1), (y0, y1) = bounds["x"], bounds["y"]
    if x0 <= goal["g_x"] <= x1 and y0 <= goal["g_y"] <= y1:
        return None
    return (f"提示：({goal['g_x']}, {goal['g_y']}) 在本地旧 619 地图副本范围 x[{x0:.2f},{x1:.2f}] "
            f"y[{y0:.2f},{y1:.2f}] 之外；请再核对数值与坐标系。仅提示，不阻止人工站位。")


def parse_number(text, name):
    text = (text or "").strip()
    if not text:
        raise ValueError(f"请填写 {name}；没有默认目标，不沿用历史桌点。")
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{name} 不是数字：{text!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} 必须是有限数值。")
    return value


def build_goal(gx, gy, gyaw):
    """Return the exact 16 NavigateTo fields from operator text inputs."""
    x, y = parse_number(gx, "目标 X (m)"), parse_number(gy, "目标 Y (m)")
    yaw = parse_number(gyaw, "目标 yaw (rad)")
    if abs(yaw) > math.pi:
        raise ValueError("yaw 必须是弧度且在 [-pi, pi] 内；不自动换算角度。")
    goal = {p + k: 0.0 for p in ("s_", "g_") for k in POSE_KEYS}
    goal.update(g_x=x, g_y=y, g_yaw=yaw, **FIELD_LIMITS)
    return goal


def check_source_action_id(text):
    value = (text or "").strip()
    if not value:
        raise ValueError("请填写 Agent 调用编号 source_action_id。")
    if len(value) > MAX_SOURCE_ACTION_ID or any(ord(c) < 32 for c in value):
        raise ValueError("source_action_id 过长或含控制字符。")
    return value


def check_request_id(text):
    value = (text or "").strip()
    if not value:
        return None
    try:
        canonical = str(uuid.UUID(value))
    except ValueError:
        canonical = None
    if canonical != value:
        raise ValueError("request_id 须为小写规范 UUID（如 "
                         "123e4567-e89b-12d3-a456-426614174000），或留空由客户端生成。")
    return value


def check_clearance(value_text, source_text):
    """Human clearance evidence; never defaulted, never taken from history."""
    value = parse_number(value_text, "人工确认离桌/墙/沙发净空 (m)")
    if value < MIN_CLEARANCE_M:
        raise ValueError(f"净空 {value} m < {MIN_CLEARANCE_M} m（v2 第九节硬要求）；"
                         "更贴近须先与导航侧另行确认，本入口不发送。")
    source = (source_text or "").strip()
    if len(source) < 2:
        raise ValueError("请写明净空由谁、如何确认（如双方现场卷尺/目测）；"
                         "本客户端无地图净空数据，不能默认确认。")
    return {"clearance_m": value, "source": source,
            "basis": "human_confirmed_by_both_sides_no_client_map_clearance_data"}


def handshake_report(status, transport):
    """Read-only checks (spec section 3.1) and the extra send-stage gate."""
    status = status or {}
    tcp = transport == "tcp"
    checks = {
        "coordinate_frame_is_619": status.get("coordinate_frame") == FRAME_619,
        "action_available": status.get("action_available") is True,
        "fallback_false": status.get("fallback") is False,
    }
    send = {"motion_enabled": status.get("motion_enabled") is True,
            "bridge_not_busy": status.get("busy") is False}
    problems = [k for k, ok in checks.items() if not ok]
    send_problems = problems + [k for k, ok in send.items() if not ok]
    return {
        "transport": transport, "read_only_checks": checks, "send_checks": send,
        "read_only_ok": not problems, "send_ok": not send_problems,
        "problems": problems, "send_problems": send_problems,
        "coordinate_frame_reported": status.get("coordinate_frame"),
        "frame_basis": ("reported_by_tcp_bridge" if tcp else
                        "declared_by_this_client_ros2_cannot_verify_619_map_operator_required"),
        "busy_scope": ("bridge_own_unresolved_goal_only_external_ros_or_rviz_not_seen" if tcp
                       else "this_client_only_external_goals_not_observed"),
    }


def classify(row):
    """Spec section 5 branches. Unknown reason strings are kept, never dropped."""
    kind, data = row.get("type"), row.get("data") or {}
    base = {"event": kind, "request_id": row.get("request_id"),
            "physical_arrival_independently_verified": False}
    if kind == "goal_reserved":
        return {**base, "code": "reserved", "terminal": False,
                "label": "网桥已保留请求，尚不等于 ROS 接受"}
    if kind == "goal_accepted":
        return {**base, "code": "accepted", "terminal": False,
                "label": "ROS 已接受，继续等待 result"}
    if kind == "feedback":
        return {**base, "code": "running", "terminal": False,
                "label": "执行中反馈；反馈不代表任务结束"}
    if kind == "goal_rejected":
        return {**base, "code": "rejected_by_ros", "terminal": True, "wait_for_result": False,
                "label": "ROS 拒绝请求；不会有该请求的 result，回到任务层"}
    if kind == "dispatch_rejected":
        return {**base, "code": "rejected_by_bridge", "terminal": True, "wait_for_result": False,
                "not_sent_to_ros": data.get("not_sent_to_ros") is True,
                "label": "网桥拒绝，未发送到 ROS；回到任务层"}
    if kind == "result":
        status = data.get("ros_goal_status")
        raw_result = data.get("result")
        result = raw_result if isinstance(raw_result, dict) else {}
        success, reason = result.get("success"), result.get("reason")
        out = {**base, "terminal": True, "wait_for_result": False,
               "ros_goal_status": status, "success": success, "reason": reason}
        contradictory = "终态应答矛盾或无效；按未知处理，不当成功、不自动重试"
        if not isinstance(raw_result, dict) or not isinstance(success, bool):
            return {**out, "code": "unknown", "malformed": True, "label": contradictory}
        if status in (5, 6) and (success is True or reason == "arrived"):
            return {**out, "code": "unknown", "contradictory": True, "label": contradictory}
        if status == 4 and success is True and reason == "arrived":
            return {**out, "code": "arrived",
                    "label": "导航流程完成并下发停止；交回任务层判断下一步"
                             "（不等于满足 pos_tol/yaw_tol，不保证物理停稳，不推断抓取）"}
        if status == 6 and success is False and reason in UNKNOWN_EFFECT_REASONS:
            return {**out, "code": "timeout_effect_unknown",
                    "label": "总超时：保留原始终态，实际效果未知，先核查位姿再问人"}
        if status == 6 and success is False:
            return {**out, "code": "failed", "label": f"执行失败，原始 reason={reason!r}"
                    "（success=false 时机器人也可能实际已到位，勿判为导航坏了）"}
        if status == 5:
            return {**out, "code": "cancelled", "label": f"取消终态，reason={reason!r}"}
        return {**out, "code": "unknown", "label": contradictory}
    if kind in ("execution_state_unknown", "connection_lost"):
        return {**base, "code": "unknown", "terminal": kind == "connection_lost",
                "label": "执行状态可能未知；先现场核查，不自动补发",
                "detail": data.get("error") or data.get("reason")}
    if kind in ("cancel_requested", "cancel_ack"):
        return {**base, "code": "cancel_" + ("ack" if kind == "cancel_ack" else "requested"),
                "terminal": False, "label": "取消请求/应答不等于身体已停稳"}
    if kind == "ignored_terminal":
        return {**base, "code": "ignored", "terminal": False,
                "label": "身份/坐标系不符的终态已丢弃，仍等待本请求终态",
                "detail": data.get("reason")}
    return {**base, "code": "info", "terminal": False, "label": str(kind)}


def host_decision(verdict):
    """v2 sections 7/8: what the host must do next. Never an automatic resend."""
    code, reason = verdict.get("code"), verdict.get("reason")
    if code == "arrived":
        return {"action": "return_to_task_layer", "hold": None,
                "text": "读 final_pose，由任务层判断下一步"}
    if code in ("rejected_by_ros", "rejected_by_bridge") or reason in ADMISSION_REASONS:
        return {"action": "check_logs_do_not_resend_same_goal", "hold": None, "block_same_goal": True,
                "text": "准入被拒：查导航侧日志，不重发同一目标"}
    if code == "cancelled":
        return {"action": "record_cancel_confirm_stop_on_site", "hold": None,
                "text": "取消终态：记录原因，现场确认实际停止"}
    if code == "failed" and reason in RESET_REAUTHORISE_REASONS:
        return {"action": "manual_reset_then_reauthorise_once", "hold": "manual_reset_required",
                "allow_same_goal_once_more": True,
                "text": "精调横偏超门：人工复位并记录后，可重新逐次授权再发一次"}
    if code == "failed" and reason in STOP_ASK_REASONS:
        return {"action": "stop_ask_human_no_retry", "hold": "ask_human", "block_same_goal": True,
                "text": f"{reason}：不重试，停下问人（检查障碍/卡住）"}
    if code == "timeout_effect_unknown":
        return {"action": "verify_pose_then_ask_human", "hold": "unknown_effect",
                "text": "超时：效果未知，先核查位姿，再问人"}
    if code == "unknown":
        return {"action": "verify_state_then_ask_human", "hold": "unknown_effect",
                "text": "状态未知：先核查，再问人，不自动补发"}
    return {"action": "stop_ask_human_no_retry", "hold": "ask_human",
            "text": f"执行失败 reason={reason!r}：保留原始终态，停下问人"}


def goal_key(goal):
    return (goal["g_x"], goal["g_y"], goal["g_yaw"])


class CallLog:
    """Exclusive fresh run directory; append-only readable JSONL; never the token."""
    def __init__(self, parent, secrets=()):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.folder = Path(parent) / f"g1_619_{stamp}_{uuid.uuid4().hex[:8]}"
        self.folder.mkdir(parents=True, exist_ok=False)
        self.path = self.folder / LOG_NAME
        self.secrets = tuple(s for s in secrets if s)
        self.lock = threading.Lock()

    def write(self, row):
        value = {"logged_utc": now(), **clean(row)}
        line = json.dumps(value, ensure_ascii=False, allow_nan=False)
        if any(secret in line for secret in self.secrets):
            raise ValueError("拒绝写日志：内容含连接口令。")
        with self.lock, self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line + "\n")
        return value


class G1Controller:
    """State for one panel: handshake, one approved goal at a time, host holds.

    The client callback runs on a background thread and only enqueues; the GUI
    thread calls pump(), so ordering, staleness, holds and logging stay serial.
    """
    def __init__(self, log_parent, ros2_runtime_dir, tcp_factory=None, ros2_factory=None,
                 pending_path=None):
        import queue
        self.events = queue.Queue()
        self.log_parent, self.ros2_runtime_dir = Path(log_parent), Path(ros2_runtime_dir)
        self.tcp_factory, self.ros2_factory = tcp_factory, ros2_factory
        # Callable so the console and tests resolve the one shared file at use time.
        self.pending_path = pending_path or (lambda: DEFAULT_PENDING)
        self.client, self.transport, self.connection_id = None, None, None
        self.status, self.report, self.log = None, None, None
        self.trip, self.trips, self.used_request_ids = None, 0, set()
        self.holds = {}  # name -> detail; any hold blocks sending until a human clears it.
        self.consecutive_failures = 0
        self.blocked_goals, self.reset_counts = set(), {}
        self.last_terminal, self.last_terminal_row, self.action_goal_uuid = None, None, None
        held = field_pending.read_pending(self.pending_path())
        if held is not None and held.get("owner") == field_pending.G1_NUMERIC_OWNER:
            # Window restart with our own unresolved send: never assume it finished.
            self.holds["unresolved_previous_send"] = {
                "text": "上次窗口的请求无终态记录：" + field_pending.describe(held) + "；现场核查后解除"}

    def pending(self):
        return field_pending.read_pending(self.pending_path())

    # -- connection -------------------------------------------------------
    def connected(self):
        return self.client is not None and not self.client.closed.is_set()

    def ensure_log(self, token=None):
        if self.log is None:
            self.log = CallLog(self.log_parent, secrets=(token,) if token else ())
        elif token:
            self.log.secrets = tuple(set(self.log.secrets) | {token})
        return self.log

    def connect(self, transport, host=None, port=None, token=None):
        if transport not in TRANSPORTS:
            raise ValueError("未知接法；不自动降级。")
        if self.connected():
            raise ValueError("已有连接；请先断开。")
        if self.trip is not None:
            raise ValueError("上一趟尚无终态；不能更换连接。")
        if transport == "tcp":
            token = token or os.environ.get(TOKEN_ENV, "")
            if len(token) < 24:
                raise ValueError("请在隐藏框输入口令，或由现场人员设置 FIELD_BRIDGE_TOKEN"
                                 "（网桥要求至少 24 字符）。")
            host = (host or "").strip()
            if not host:
                raise ValueError("请填写网桥 IP。")
            port = int(port)
            if not 0 < port < 65536:
                raise ValueError("端口无效。")
        else:
            token = None
        log = self.ensure_log(token)
        cid = self.connection_id = uuid.uuid4().hex
        callback = lambda row: self.events.put({**row, "client_connection_id": cid})
        if transport == "tcp":
            from .tcp_client import NavigationClient
            client = (self.tcp_factory or NavigationClient)(callback)
        else:
            from .ros2_client import Ros2NavigationClient
            factory = self.ros2_factory or (lambda cb: Ros2NavigationClient(cb, self.ros2_runtime_dir))
            client = factory(callback)
        self.client, self.transport, self.status, self.report = client, transport, None, None
        log.write({"type": "connect_requested", "transport": transport, "client_connection_id": cid,
                   "host": host, "port": port, "action_name": ACTION_NAME,
                   "action_type": ACTION_TYPE, "expected_coordinate_frame": FRAME_619,
                   "ros_domain_id_required": 0 if transport == "ros2" else None,
                   "token_source": "hidden_input_or_env_not_logged" if transport == "tcp" else None,
                   "note": "只读握手，不发送导航目标；定位/BEV READY/ICP 自检归导航侧"})

        def worker():
            try:
                if transport == "tcp":
                    client.connect(host, port, token)
                else:
                    client.connect(FRAME_619)
            except Exception as exc:
                try:
                    client.close()
                except Exception:
                    pass
                self.events.put({"type": "connect_failed", "client_connection_id": cid,
                                 "data": {"error": f"{type(exc).__name__}: {exc}"}})
        threading.Thread(target=worker, daemon=True).start()
        return cid

    def disconnect(self):
        if self.client is not None:
            self.client.close()

    def touch(self):
        if self.client is not None and hasattr(self.client, "touch"):
            self.client.touch()

    # -- sending ----------------------------------------------------------
    def prepare(self, gx, gy, gyaw, source_action_id, request_id, clearance_m,
                clearance_source, advisory_bounds=None):
        """Validate one candidate request from operator inputs; does not send."""
        goal = build_goal(gx, gy, gyaw)
        clearance = check_clearance(clearance_m, clearance_source)
        action = check_source_action_id(source_action_id)
        rid = check_request_id(request_id)
        if rid is not None and rid in self.used_request_ids:
            raise ValueError("该 request_id 已在本窗口用过；不复用历史请求。")
        if goal_key(goal) in self.blocked_goals:
            raise ValueError("该目标此前被拒/判定不重试；不重发同一目标，请与导航侧重新确认站位。")
        request = {"coordinate_frame": FRAME_619, "source_action_id": action, "goal": goal}
        validate_goal({"operator_confirmed": True, "request_id": rid or str(uuid.uuid4()),
                       **request})
        return {"request": request, "request_id": rid, "clearance": clearance,
                "extent_advisory": extent_note(goal, advisory_bounds),
                "raw_inputs": {"gx": gx, "gy": gy, "gyaw": gyaw,
                               "source_action_id": source_action_id, "request_id": request_id,
                               "clearance_m": clearance_m, "clearance_source": clearance_source}}

    def send_blockers(self, operator_confirmed, frame_confirmed):
        out = []
        if not self.connected() or self.status is None:
            out.append("未完成只读握手")
        elif not (self.report or {}).get("send_ok"):
            out.append("握手未满足发送条件：" + ",".join(self.report["send_problems"]))
        if self.trip is not None:
            out.append("上一趟尚无终态")
        held = self.pending()
        if held is not None:
            out.append("共享在途锁未释放：" + field_pending.describe(held))
        for name, detail in self.holds.items():
            out.append(f"需现场处理后解除：{name}（{detail.get('text', '')}）")
        if operator_confirmed is not True:
            out.append("现场人员未确认遥控器/净空/环境与姿态")
        if frame_confirmed is not True:
            out.append("未确认 619 地图与参考点")
        return out

    def send_once(self, candidate, operator_confirmed, frame_confirmed, approval):
        """Send exactly one approved goal. `approval` is the dialog's explicit yes."""
        if approval is not True:
            raise ValueError("未获本次逐次批准；不发送。")
        blockers = self.send_blockers(operator_confirmed, frame_confirmed)
        if blockers:
            raise ValueError("；".join(blockers))
        key = goal_key(candidate["request"]["goal"])
        if key in self.blocked_goals:
            raise ValueError("该目标已判定不重发。")
        rid = candidate["request_id"] or str(uuid.uuid4())
        if rid in self.used_request_ids:
            raise ValueError("request_id 已用过；不重发。")
        try:
            # The one durable lock shared with legacy navigation and V4 hand-off.
            field_pending.reserve_pending(self.pending_path(), {
                "request_id": rid, "owner": field_pending.G1_NUMERIC_OWNER,
                "source_action_id": candidate["request"]["source_action_id"],
                "run_dir": str(self.log.folder), "status": "send_reserved_result_unknown",
                "reserved_utc": now()})
        except FileExistsError:
            raise ValueError("共享在途锁已被占用：" + field_pending.describe(self.pending())
                             + "；不发送。") from None
        self.used_request_ids.add(rid)  # Consumed before send: a failed send is never retried.
        self.trips += 1
        self.action_goal_uuid = None
        self.trip = {"trip": self.trips, "request_id": rid, "goal_key": list(key),
                     "source_action_id": candidate["request"]["source_action_id"],
                     "transport": self.transport, "client_connection_id": self.connection_id,
                     "sent_utc": now(), "events": 0, "outcome": None}
        self.log.write({
            "type": "agent_call", "trip": self.trips, "request_id": rid,
            "request_id_source": "agent" if candidate["request_id"] else "client_generated",
            "source_action_id": candidate["request"]["source_action_id"],
            "transport": self.transport, "client_connection_id": self.connection_id,
            "raw_inputs": candidate["raw_inputs"], "coordinate_frame": FRAME_619,
            "goal16": candidate["request"]["goal"], "clearance": candidate["clearance"],
            "map_extent_advisory": candidate.get("extent_advisory"),
            "shared_pending_lock": str(self.pending_path()),
            "operator_confirmed": True, "frame_confirmed": True,
            "operator_confirmation_scope": "遥控器在手、周围净空、无人员/桌椅变动、姿态正常；"
                                           "导航侧为 static_test，无动态避障",
            "approval": "operator_dialog_single_use",
            "start_fields_zero_not_measured_not_used_for_relocalisation": True,
            "reference_point": "MID-360/FAST-LIO IMU; no body-reference conversion",
            "pos_tol_note": "0.05 只影响 result 验收标志；arrived 不代表满足 pos_tol",
            "consecutive_failures_before_send": self.consecutive_failures,
            "host_clock_note": "logged_utc 为本机墙钟；联调前与机器人对时（差 <1 s）",
            "handshake_at_send": self.report, "spec": SPEC_NOTE})
        try:
            sent = self.client.navigate(candidate["request"], request_id=rid)
        except Exception as exc:
            reserved = getattr(self.client, "active", None) == rid
            self.log.write({"type": "send_exception", "trip": self.trips, "request_id": rid,
                            "error": f"{type(exc).__name__}: {exc}", "automatic_retry": False,
                            "delivery": "uncertain_awaiting_terminal" if reserved else "not_sent"})
            if not reserved:
                self.trip = None
                field_pending.release_pending(self.pending_path(), rid,
                                              field_pending.G1_NUMERIC_OWNER)
            raise
        if sent != rid:
            self.holds["unknown_effect"] = {"text": "客户端返回的 request_id 不一致"}
            raise ValueError("客户端返回的 request_id 不一致；按未知处理。")
        if key in self.reset_counts:
            self.reset_counts[key] += 1  # Re-send after a recorded manual reset.
        return rid

    def cancel(self):
        if self.client is not None and self.trip is not None:
            self.client.cancel()
            self.log.write({"type": "operator_cancel_requested", "request_id": self.trip["request_id"],
                            "note": "取消请求不等于身体已停稳"})

    def record_next_step(self, text):
        text = (text or "").strip()
        if not text:
            raise ValueError("请填写 Agent 下一步。")
        if self.last_terminal is None:
            raise ValueError("尚无终态可对应；Agent 下一步在本趟回到任务层后记录。")
        row = {"type": "agent_next_step", "trip": self.last_terminal["trip"],
               "request_id": self.last_terminal["request_id"],
               "outcome_code": self.last_terminal["outcome"]["code"],
               "host_decision": self.last_terminal.get("host_decision"),
               "agent_next_step": text, "decided_utc": now(),
               "note": "由组2宿主记录；客户端不代写 Agent 决策"}
        self.log.write(row)
        return row

    def resolve_holds(self, note):
        """A human writes what was checked/reset; this is not a success claim."""
        note = (note or "").strip()
        if not note:
            raise ValueError("请写明现场核查/复位/问人结论。")
        if not self.holds:
            raise ValueError("当前没有需要解除的停止条件。")
        if self.trip is not None and self.connected():
            raise ValueError("本连接仍在等待该请求终态；先等终态或断开。")
        if self.connected():
            status = self.status or {}
            busy = (getattr(self.client, "active", None) or status.get("busy") is True
                    or status.get("active_request_id"))
            if busy:
                raise ValueError("服务端/本地连接仍报告 active/busy（active_request_id="
                                 f"{status.get('active_request_id')!r}）；不能解除本地未决，"
                                 "先等终态或现场核查。")
        cleared = dict(self.holds)
        archived = None
        held = self.pending()
        if held is not None and held.get("owner") == field_pending.G1_NUMERIC_OWNER:
            archived = field_pending.archive_pending(self.pending_path(),
                                                     field_pending.G1_NUMERIC_OWNER)
        self.ensure_log().write({"type": "operator_resolved_holds", "cleared": cleared, "note": note,
                                 "previous_request_id": (self.trip or self.last_terminal or {})
                                 .get("request_id"),
                                 "own_pending_lock_archived_to": str(archived) if archived else None,
                                 "other_page_pending_untouched": field_pending.describe(self.pending()),
                                 "not_a_success_claim": True,
                                 "next_send_still_requires_new_approval": True})
        if self.trip is not None:  # Disconnected while waiting: close the trip as unknown.
            self.last_terminal = {**self.trip, "outcome": {"code": "unknown"}}
            self.trip = None
        if "consecutive_failures" in cleared:
            self.consecutive_failures = 0
        self.holds = {}
        return cleared

    # -- event pump (GUI thread) -----------------------------------------
    def pump(self):
        """Process queued client events; return [(row, classification)] applied."""
        out = []
        while not self.events.empty():
            row = self.events.get_nowait()
            if row.get("client_connection_id") != self.connection_id:
                continue  # Stale connection; never applied.
            kind = row.get("type")
            if kind in ("hello", "status"):
                self.status = row
                report = handshake_report(row, self.transport)
                if kind == "hello" or report != self.report:
                    self.log.write({"type": "handshake" if kind == "hello" else "status_change",
                                    "transport": self.transport, "status": row, "report": report})
                self.report = report
                out.append((row, {"code": kind, "terminal": False}))
                continue
            if kind == "connect_failed":
                self.log.write({"type": "connect_failed", **row})
                self.client = None
                out.append((row, {"code": "connect_failed", "terminal": False}))
                continue
            trip = self.trip
            if kind != "connection_lost" and (trip is None or row.get("request_id") != trip["request_id"]):
                self.log.write({"type": "ignored_event", "reason": "no_matching_open_request",
                                "received": row})
                continue
            if row.get("ros_action_goal_uuid"):
                self.action_goal_uuid = row["ros_action_goal_uuid"]
            verdict = classify(row)
            self.log.write({"type": "navigation_event", "trip": trip["trip"] if trip else None,
                            "transport": self.transport, "raw": row, "classification": verdict,
                            "ros_action_goal_uuid": self.action_goal_uuid})
            if trip is not None:
                trip["events"] += 1
                if kind == "execution_state_unknown":
                    decision = host_decision(verdict)
                    self.holds["unknown_effect"] = {"text": "execution_state_unknown：先核查再问人",
                                                    "request_id": trip["request_id"]}
                    self.log.write({"type": "host_decision_pending_verification",
                                    "trip": trip["trip"], "request_id": trip["request_id"],
                                    "host_decision": decision,
                                    "request_still_open_awaiting_late_terminal": True,
                                    "pending_lock_kept": True, "auto_resend": False,
                                    "utc": now()})
                if kind in TERMINAL_KINDS or kind == "connection_lost":
                    self.finish(trip, verdict, row)
            out.append((row, verdict))
        return out

    def finish(self, trip, verdict, row=None):
        decision = host_decision(verdict)
        key = tuple(trip["goal_key"])
        code = verdict["code"]
        if code == "arrived":
            self.consecutive_failures = 0
        elif code not in NOT_COUNTED_AS_FAILURE:
            self.consecutive_failures += 1
        if decision.get("block_same_goal"):
            self.blocked_goals.add(key)
        if decision.get("allow_same_goal_once_more"):
            if self.reset_counts.get(key, 0) >= 1:  # Already re-sent once after a reset.
                self.blocked_goals.add(key)
            else:
                self.reset_counts.setdefault(key, 0)
        if decision["hold"]:
            self.holds[decision["hold"]] = {"text": decision["text"], "request_id": trip["request_id"]}
        if code != "unknown" and code != "timeout_effect_unknown":
            # Terminal ROS answer: release our own reservation; unknown keeps it.
            field_pending.release_pending(self.pending_path(), trip["request_id"],
                                          field_pending.G1_NUMERIC_OWNER)
        if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            self.holds["consecutive_failures"] = {
                "text": f"连续 {self.consecutive_failures} 次失败（跨目标计数），停下问人"}
        trip = {**trip, "outcome": verdict, "host_decision": decision, "terminal_utc": now(),
                "ros_action_goal_uuid": self.action_goal_uuid,
                "consecutive_failures": self.consecutive_failures,
                "holds_after": sorted(self.holds)}
        self.log.write({"type": "trip_summary", **trip, "automatic_retry": False,
                        "returned_to_task_layer": True,
                        "grasp_or_physical_acceptance_inferred": False})
        # The exact raw row that closed this trip: consumers correlate by identity,
        # never by "latest event in the batch".
        self.last_terminal, self.last_terminal_row, self.trip = trip, row, None
