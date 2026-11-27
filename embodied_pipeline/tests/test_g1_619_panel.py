"""619 G1 numeric-goal tab (joint-test note v2): real Tk console, both transports
faked below the real clients. No network, WSL, subprocess, robot or API.

TCP: the real NavigationClient talks to an in-memory socket (hello/status/events).
ROS2: the real Ros2NavigationClient + BridgeCore with a fake ROS driver.
"""
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
from types import SimpleNamespace
import tkinter as tk
import unittest
import uuid
from unittest.mock import Mock, patch

from embodied_pipeline.execution import field_pending, g1_619_call as g1
from embodied_pipeline.execution.ros2_client import Ros2NavigationClient
from embodied_pipeline.execution.tcp_protocol import FIELD_LIMITS, PROTOCOL, encode
from embodied_pipeline.ui import field_backend, g1_619_panel as g1panel
from embodied_pipeline.ui import navigation_controls as nav
from embodied_pipeline.ui.field_console import Console, main

GUARDS = ExitStack()
TOKEN = "t0ken-for-offline-tests-only-xyz"  # >= 24 chars, must never be logged


def forbidden(*args, **kwargs):
    raise AssertionError("Offline tests prohibit network/process execution")


def setUpModule():
    for target in ("socket.create_connection", "socket.socket.connect",
                   "urllib.request.urlopen", "subprocess.Popen", "subprocess.run"):
        GUARDS.enter_context(patch(target, side_effect=forbidden))


def tearDownModule():
    GUARDS.close()


HELLO = {"type": "hello", "fallback": False, "ros_domain_id": 0, "action_name": "/nav/navigate_to",
         "motion_request_parameters": FIELD_LIMITS, "coordinate_frame": g1.FRAME_619,
         "motion_enabled": True, "action_available": True, "busy": False}


class FakeBridgeSocket:
    """In-memory socket speaking nebula.navigation.tcp.v1 to the real client."""
    def __init__(self, hello):
        self.cond = threading.Condition()
        self.buf, self.sent, self.closed = bytearray(), [], False
        self.status = {**hello, "type": "status"}
        self.feed(hello)

    def feed(self, row):
        with self.cond:
            self.buf += encode({"protocol": PROTOCOL, **row})
            self.cond.notify_all()

    def recv(self, n):
        with self.cond:
            if not self.buf and not self.closed:
                self.cond.wait(.05)
            if self.closed:
                return b""
            if not self.buf:
                raise socket.timeout()
            data = bytes(self.buf[:n])
            del self.buf[:n]
            return data

    def sendall(self, data):
        for line in data.decode().splitlines():
            row = json.loads(line)
            self.sent.append(row)
            if row.get("type") == "status":
                self.feed(self.status)

    def settimeout(self, value):
        pass

    def drop(self):
        with self.cond:
            self.closed = True
            self.cond.notify_all()

    close = drop

    def navigates(self):
        return [r for r in self.sent if r.get("type") == "navigate"]


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.pending = self.root / "pending_client.json"
        self.stack.enter_context(patch.object(nav, "PENDING", self.pending))
        self.stack.enter_context(patch.object(g1panel, "LOG_PARENT", self.root / "runs"))
        self.stack.enter_context(patch.object(g1panel, "ROS2_RUNTIME", self.root / "ros2"))
        self.ask = self.stack.enter_context(patch.object(g1panel.messagebox, "askyesno", return_value=True))
        self.showerror = self.stack.enter_context(patch.object(nav.messagebox, "showerror"))
        self.stack.enter_context(patch.dict(os.environ, {"ROS_DOMAIN_ID": "0"}))
        os.environ.pop(g1.TOKEN_ENV, None)
        self.tk = tk.Tk()
        self.tk.withdraw()
        self.addCleanup(self.cleanup_tk)
        self.app = Console(self.tk, field_backend.DEFAULT_SCENE)
        self.panel = self.app.g1_panel
        self.ctl = self.panel.ctl

    def cleanup_tk(self):
        if self.ctl.client is not None:
            try:
                self.ctl.client.close()
            except Exception:
                pass
        for handle in self.tk.tk.call("after", "info"):
            self.tk.tk.call("after", "cancel", handle)
        self.tk.destroy()

    def until(self, condition, timeout=6):
        end = time.monotonic() + timeout
        while not condition() and time.monotonic() < end:
            self.tk.update()
            time.sleep(.01)
        self.tk.update()
        self.assertTrue(condition(), self.panel.outcome.get() + " | " + self.panel.handshake.get())

    def fill(self, x="-2.60", y="0.20", yaw="1.5708", action="g2_20261127_01", rid="",
             clearance="0.45", source="导航侧与组2 现场卷尺确认"):
        values = dict(gx=x, gy=y, gyaw=yaw, source_action_id=action, request_id=rid,
                      clearance_m=clearance, clearance_source=source)
        for key, value in values.items():
            self.panel.inputs[key].set(value)
        self.panel.operator_ok.set(True)
        self.panel.frame_ok.set(True)
        self.tk.update()

    def log_rows(self):
        return [json.loads(line) for line in self.ctl.log.path.read_text(encoding="utf-8").splitlines()]


class TcpTests(Base):
    def setUp(self):
        super().setUp()
        self.bridge = FakeBridgeSocket(HELLO)
        self.stack.enter_context(patch("socket.create_connection", return_value=self.bridge))

    def connect(self):
        self.panel.transport.set("TCP 网桥")
        self.panel.token.set(TOKEN)
        self.panel.connect_button.invoke()
        self.until(lambda: (self.ctl.report or {}).get("send_ok"))
        self.assertEqual(self.bridge.navigates(), [])  # Handshake is read-only.
        self.assertEqual(self.panel.token.get(), "")

    def send(self, **inputs):
        self.fill(**inputs)
        self.until(lambda: self.panel.send_button.instate(["!disabled"]))
        before = len(self.bridge.navigates())
        self.panel.send_button.invoke()
        self.assertEqual(len(self.bridge.navigates()), before + 1, self.panel.outcome.get())
        return self.bridge.navigates()[-1]

    def answer(self, packet, kind, data=None, frame=g1.FRAME_619):
        self.bridge.feed({"type": kind, "request_id": packet["request_id"],
                          "coordinate_frame": frame, "data": data or {}})

    def result(self, packet, status, success, reason, frame=g1.FRAME_619):
        self.answer(packet, "result", {"ros_goal_status": status, "result": {
            "success": success, "reason": reason, "final_pose": {"x": -2.6},
            "internal_error": -1.0, "elapsed": 12.0, "uncertainty": -1.0,
            "blocked_distance": -1.0, "blocked_bearing": 0.0}}, frame)

    def test_tab_starts_empty_and_send_disabled(self):
        for key in ("gx", "gy", "gyaw", "request_id", "clearance_m", "clearance_source"):
            self.assertEqual(self.panel.inputs[key].get(), "")
        self.assertEqual(self.panel.host.get(), "192.168.123.164")
        self.assertEqual(self.panel.port.get(), "8888")
        self.tk.update()
        self.assertTrue(self.panel.send_button.instate(["disabled"]))
        self.assertIsNone(self.ctl.client)

    def test_buttons_disabled_at_construction_before_first_poll(self):
        # A fresh panel, inspected without running the Tk loop (no poll has happened).
        frame = tk.Frame(self.tk)
        panel = g1panel.G1Panel(frame, self.app)
        for name in ("send_button", "cancel_button", "disconnect_button",
                     "resolve_button", "next_button"):
            self.assertTrue(getattr(panel, name).instate(["disabled"]), name)
        self.assertTrue(panel.connect_button.instate(["!disabled"]))

    def test_happy_path_exact_goal16_single_send_and_log(self):
        self.connect()
        rid = str(uuid.uuid4())
        packet = self.send(rid=rid)
        self.assertEqual(packet["request_id"], rid)
        self.assertEqual(packet["source_action_id"], "g2_20261127_01")
        self.assertEqual(packet["coordinate_frame"], g1.FRAME_619)
        self.assertIs(packet["operator_confirmed"], True)
        expected = {p + k: 0.0 for p in ("s_", "g_") for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        expected.update(g_x=-2.6, g_y=0.2, g_yaw=1.5708, **FIELD_LIMITS)
        self.assertEqual(packet["goal"], expected)
        self.assertEqual(field_pending.read_pending(self.pending)["owner"], field_pending.G1_NUMERIC_OWNER)
        # Inputs are cleared, confirmations reset, and a second click sends nothing.
        self.assertEqual(self.panel.inputs["gx"].get(), "")
        self.assertFalse(self.panel.operator_ok.get())
        self.panel.send_button.invoke()
        self.assertEqual(len(self.bridge.navigates()), 1)
        for kind in ("goal_reserved", "goal_accepted"):
            self.answer(packet, kind)
        self.answer(packet, "feedback", {"stage": "coarse", "remaining_dist": 1.2,
                                         "remaining_yaw": .3, "current_pose": {"x": 0}})
        self.result(packet, 4, True, "arrived")
        self.until(lambda: self.ctl.last_terminal is not None)
        self.assertEqual(self.ctl.last_terminal["outcome"]["code"], "arrived")
        self.assertEqual(self.ctl.last_terminal["host_decision"]["action"], "return_to_task_layer")
        self.assertFalse(self.pending.exists())
        self.assertEqual(self.ctl.holds, {})
        self.panel.next_step.set("交回任务层：读取 final_pose 后规划下一桌")
        self.panel.next_button.invoke()
        rows = self.log_rows()
        types = [r["type"] for r in rows]
        for needed in ("handshake", "agent_call", "navigation_event", "trip_summary", "agent_next_step"):
            self.assertIn(needed, types)
        call = next(r for r in rows if r["type"] == "agent_call")
        self.assertEqual(call["goal16"], expected)
        self.assertEqual(call["clearance"]["clearance_m"], .45)
        self.assertTrue(call["start_fields_zero_not_measured_not_used_for_relocalisation"])
        feedback = next(r for r in rows if r["type"] == "navigation_event" and r["raw"]["type"] == "feedback")
        self.assertEqual(feedback["raw"]["data"]["remaining_yaw"], .3)
        summary = next(r for r in rows if r["type"] == "trip_summary")
        self.assertFalse(summary["grasp_or_physical_acceptance_inferred"])
        self.assertNotIn(TOKEN, self.ctl.log.path.read_text(encoding="utf-8"))
        self.assertTrue(self.ctl.log.folder.name.startswith("g1_619_"))

    def test_token_from_environment_and_never_logged(self):
        with patch.dict(os.environ, {g1.TOKEN_ENV: TOKEN}):
            self.panel.connect_button.invoke()
            self.until(lambda: self.ctl.report is not None)
        self.assertEqual(self.bridge.sent[0]["token"], TOKEN)
        self.assertNotIn(TOKEN, self.ctl.log.path.read_text(encoding="utf-8"))

    def test_read_only_checks_report_wrong_frame_fallback_and_motion(self):
        self.bridge.buf.clear()
        self.bridge.feed({**HELLO, "coordinate_frame": "d3_803_x", "motion_enabled": False})
        self.bridge.status = {**HELLO, "type": "status", "coordinate_frame": "d3_803_x",
                              "motion_enabled": False}
        self.panel.token.set(TOKEN)
        self.panel.connect_button.invoke()
        self.until(lambda: self.ctl.report is not None)
        self.assertFalse(self.ctl.report["read_only_ok"])
        self.assertIn("coordinate_frame_is_619", self.ctl.report["problems"])
        self.assertIn("motion_enabled", self.ctl.report["send_problems"])
        self.fill()
        self.assertTrue(self.panel.send_button.instate(["disabled"]))
        with self.assertRaises(ValueError):
            self.panel.send()
        self.assertEqual(self.bridge.navigates(), [])

    def test_unconfirmed_or_declined_never_send(self):
        self.connect()
        self.fill()
        self.panel.frame_ok.set(False)
        with self.assertRaisesRegex(ValueError, "619 地图"):
            self.panel.send()
        self.fill()
        self.ask.return_value = False
        with self.assertRaisesRegex(ValueError, "逐次批准"):
            self.panel.send()
        self.assertEqual(self.bridge.navigates(), [])
        self.assertFalse(self.pending.exists())

    def test_editing_an_input_resets_confirmations(self):
        self.connect()
        self.fill()
        self.panel.inputs["gx"].set("-2.5")
        self.assertFalse(self.panel.operator_ok.get())
        self.assertFalse(self.panel.frame_ok.get())

    def test_rejection_ends_trip_without_waiting_and_blocks_same_goal(self):
        self.connect()
        packet = self.send()
        self.answer(packet, "goal_rejected", {"ros_goal_accepted": False})
        self.until(lambda: self.ctl.last_terminal is not None)
        self.assertIsNone(self.ctl.trip)
        self.assertEqual(self.ctl.last_terminal["outcome"]["code"], "rejected_by_ros")
        self.assertFalse(self.pending.exists())
        with self.assertRaisesRegex(ValueError, "不重发同一目标"):
            self.fill()
            self.panel.send()
        packet2 = self.send(x="-2.40", action="g2_02")
        self.answer(packet2, "dispatch_rejected", {"not_sent_to_ros": True})
        self.until(lambda: self.ctl.last_terminal["request_id"] == packet2["request_id"])
        self.assertTrue(self.ctl.last_terminal["outcome"]["not_sent_to_ros"])
        # Two non-success outcomes across different goals: stop and ask a human.
        self.assertIn("consecutive_failures", self.ctl.holds)
        self.fill(x="-2.20", action="g2_03")
        self.assertTrue(self.panel.send_button.instate(["disabled"]))
        self.panel.hold_note.set("已问导航侧：旧 BEV 残留，已重启")
        self.panel.resolve_button.invoke()
        self.assertEqual(self.ctl.holds, {})
        self.assertEqual(self.ctl.consecutive_failures, 0)

    def test_wrong_frame_terminal_ignored_then_correct_result_kept(self):
        self.connect()
        packet = self.send()
        self.answer(packet, "goal_accepted")
        self.result(packet, 4, True, "arrived", frame="wrong_frame")
        self.until(lambda: any(r["type"] == "navigation_event" and r["raw"]["type"] == "ignored_terminal"
                               for r in self.log_rows()))
        self.assertIsNotNone(self.ctl.trip)
        self.assertTrue(self.pending.exists())
        self.result(packet, 6, False, "fine_passage_blocked")
        self.until(lambda: self.ctl.last_terminal is not None)
        self.assertEqual(self.ctl.last_terminal["outcome"]["reason"], "fine_passage_blocked")
        self.assertEqual(self.ctl.last_terminal["host_decision"]["action"], "stop_ask_human_no_retry")
        self.assertIn("ask_human", self.ctl.holds)

    def test_timeout_keeps_raw_terminal_and_shared_lock(self):
        self.connect()
        packet = self.send()
        self.result(packet, 6, False, "timeout")
        self.until(lambda: self.ctl.last_terminal is not None)
        verdict = self.ctl.last_terminal["outcome"]
        self.assertEqual((verdict["code"], verdict["ros_goal_status"], verdict["reason"]),
                         ("timeout_effect_unknown", 6, "timeout"))
        self.assertIn("unknown_effect", self.ctl.holds)
        self.assertTrue(self.pending.exists())  # Effect unknown: lock kept for verification.
        # The server still reports busy/active: the local hold may not be released.
        self.bridge.status = {**self.bridge.status, "busy": True,
                              "active_request_id": packet["request_id"]}
        self.bridge.feed(self.bridge.status)
        self.until(lambda: (self.ctl.status or {}).get("busy") is True)
        self.panel.hold_note.set("现场看起来静止")
        with self.assertRaisesRegex(ValueError, "active/busy"):
            self.panel.resolve()
        self.assertTrue(self.pending.exists())
        self.assertIn("unknown_effect", self.ctl.holds)
        self.bridge.status = {**self.bridge.status, "busy": False, "active_request_id": None}
        self.bridge.feed(self.bridge.status)
        self.until(lambda: (self.ctl.status or {}).get("busy") is False)
        self.panel.hold_note.set("现场核查位姿：未到位，机器人静止")
        self.panel.resolve_button.invoke()
        self.assertFalse(self.pending.exists())
        self.assertTrue(list(self.root.glob("operator_cleared_*.json")))

    def test_execution_state_unknown_logs_decision_and_keeps_request_open(self):
        self.connect()
        packet = self.send()
        self.answer(packet, "goal_accepted")
        self.answer(packet, "execution_state_unknown", {"error": "cancel_unconfirmed"})
        self.until(lambda: any(r["type"] == "host_decision_pending_verification"
                               for r in self.log_rows()))
        row = [r for r in self.log_rows() if r["type"] == "host_decision_pending_verification"][0]
        self.assertEqual(row["request_id"], packet["request_id"])
        self.assertTrue(row["request_still_open_awaiting_late_terminal"])
        self.assertEqual(row["host_decision"]["action"], "verify_state_then_ask_human")
        self.assertFalse(row["auto_resend"])
        self.assertIsNotNone(self.ctl.trip)
        self.assertIsNone(self.ctl.last_terminal)
        self.assertTrue(self.pending.exists())
        self.assertIn("unknown_effect", self.ctl.holds)
        self.assertIn("待核查", self.panel.decision.get())
        # A late, correctly bound terminal is still accepted for the same request.
        self.result(packet, 4, True, "arrived")
        self.until(lambda: self.ctl.last_terminal is not None)
        self.assertEqual(self.ctl.last_terminal["outcome"]["code"], "arrived")
        self.assertIn("unknown_effect", self.ctl.holds)  # Still needs the human check.
        self.assertEqual(len(self.bridge.navigates()), 1)

    def test_contradictory_results_become_unknown_and_keep_lock(self):
        self.connect()
        for i, (status, success, reason) in enumerate(((5, True, "operator_cancel"),
                                                        (6, False, "arrived"))):
            if i:
                self.panel.hold_note.set("现场核查：机器人静止，服务端空闲")
                self.panel.resolve_button.invoke()
                self.assertEqual(self.ctl.holds, {})
            packet = self.send(x=f"-2.{6 - i}0", action=f"g2_c{i}")
            self.result(packet, status, success, reason)
            self.until(lambda: (self.ctl.last_terminal or {}).get("request_id") == packet["request_id"])
            outcome = self.ctl.last_terminal["outcome"]
            self.assertEqual(outcome["code"], "unknown", (status, success, reason))
            self.assertTrue(outcome["contradictory"])
            self.assertIn("unknown_effect", self.ctl.holds)
            self.assertTrue(self.pending.exists())
        self.assertEqual(len(self.bridge.navigates()), 2)

    def test_fine_lateral_needs_reset_then_one_reauthorised_resend(self):
        self.connect()
        packet = self.send()
        self.result(packet, 6, False, "fine_lateral_exceeded")
        self.until(lambda: self.ctl.last_terminal is not None)
        self.assertIn("manual_reset_required", self.ctl.holds)
        self.fill()
        self.assertTrue(self.panel.send_button.instate(["disabled"]))
        self.panel.hold_note.set("人工复位到桌前，已记录")
        self.panel.resolve_button.invoke()
        packet2 = self.send(action="g2_01_retry_after_reset")
        self.assertEqual(packet2["goal"], packet["goal"])
        self.assertNotEqual(packet2["request_id"], packet["request_id"])
        self.result(packet2, 6, False, "fine_lateral_exceeded")
        self.until(lambda: self.ctl.last_terminal["request_id"] == packet2["request_id"])
        self.assertIn("consecutive_failures", self.ctl.holds)
        self.ctl.resolve_holds("问人：换站位")
        with self.assertRaisesRegex(ValueError, "不重发同一目标"):
            self.fill(action="g2_01_third")
            self.panel.send()

    def test_disconnect_unknown_keeps_lock_blocks_legacy_and_survives_restart(self):
        self.connect()
        packet = self.send()
        self.answer(packet, "goal_accepted")
        self.bridge.drop()
        self.until(lambda: self.ctl.last_terminal is not None)
        self.assertEqual(self.ctl.last_terminal["outcome"]["code"], "unknown")
        self.assertIn("unknown_effect", self.ctl.holds)
        self.assertTrue(self.pending.exists())
        legacy = self.app.controls
        with self.assertRaisesRegex(ValueError, "尚未核对"):
            legacy.dispatch()
        legacy.clear_unknown()  # Another page cannot clear this page's action.
        self.showerror.assert_called()
        self.assertTrue(self.pending.exists())
        # Window restart: a fresh controller restores the hold from the shared file.
        fresh = g1.G1Controller(self.root / "runs", self.root / "ros2", pending_path=lambda: nav.PENDING)
        self.assertIn("unresolved_previous_send", fresh.holds)
        self.assertTrue(fresh.send_blockers(True, True))
        fresh.resolve_holds("现场确认机器人静止，导航侧日志无未结任务")
        self.assertFalse(self.pending.exists())

    def test_legacy_owned_lock_blocks_numeric_page_and_is_not_cleared_here(self):
        self.connect()
        field_pending.reserve_pending(self.pending, {"request_id": "legacy-1", "status": "x"})
        self.fill()
        self.assertTrue(self.panel.send_button.instate(["disabled"]))
        with self.assertRaisesRegex(ValueError, "共享在途锁"):
            self.ctl.send_once(self.ctl.prepare("-2.6", "0.2", "1.57", "a", "", "0.5", "人工"),
                               True, True, True)
        self.ctl.holds["ask_human"] = {"text": "x"}
        self.ctl.resolve_holds("问过人")
        self.assertEqual(field_pending.read_pending(self.pending)["request_id"], "legacy-1")
        self.assertEqual(self.bridge.navigates(), [])

    def test_mutual_exclusion_with_legacy_connection(self):
        self.app.controls.client = SimpleNamespace(closed=threading.Event())
        with self.assertRaisesRegex(ValueError, "导航点映射"):
            self.panel.connect()
        self.app.controls.client = None
        self.connect()
        with self.assertRaisesRegex(ValueError, "619 G1"):
            self.app.controls.connect()


class Ros2Tests(Base):
    def setUp(self):
        super().setUp()
        self.driver = Mock()
        self.driver.ready.return_value = True
        runtime = self.root / "ros2"
        self.ctl.ros2_factory = lambda cb: Ros2NavigationClient(cb, runtime, lambda: self.driver)
        self.panel.transport.set("ROS2 直连")
        self.panel.connect_button.invoke()
        self.until(lambda: (self.ctl.report or {}).get("send_ok"))
        self.driver.start.assert_not_called()

    def send(self):
        self.fill()
        self.until(lambda: self.panel.send_button.instate(["!disabled"]))
        self.panel.send_button.invoke()
        self.assertEqual(self.driver.start.call_count, 1, self.panel.outcome.get())
        return self.driver.start.call_args.args

    def test_ros2_records_native_action_uuid_and_arrival(self):
        self.assertEqual(self.ctl.report["frame_basis"],
                         "declared_by_this_client_ros2_cannot_verify_619_map_operator_required")
        goal, accepted, feedback, result, error = self.send()
        self.assertEqual(goal["g_x"], -2.6)
        self.assertEqual({k: goal[k] for k in FIELD_LIMITS}, FIELD_LIMITS)
        native = uuid.uuid4()
        accepted(SimpleNamespace(accepted=True, goal_id=SimpleNamespace(uuid=list(native.bytes))))
        feedback({"stage": "fine", "remaining_dist": .1, "remaining_yaw": .02, "current_pose": {}})
        result(4, {"success": True, "reason": "arrived"})
        self.until(lambda: self.ctl.last_terminal is not None)
        self.assertEqual(self.ctl.last_terminal["ros_action_goal_uuid"], str(native))
        self.assertEqual(self.ctl.last_terminal["outcome"]["code"], "arrived")
        accepted_row = next(r for r in self.log_rows() if r["type"] == "navigation_event"
                            and r["raw"]["type"] == "goal_accepted")
        self.assertEqual(accepted_row["raw"]["ros_action_goal_uuid"], str(native))
        self.assertFalse(self.pending.exists())
        self.assertFalse((self.root / "ros2/pending_goal.json").exists())

    def test_ros2_handle_not_accepted_is_rejection_without_waiting(self):
        goal, accepted, *_ = self.send()
        accepted(SimpleNamespace(accepted=False))
        self.until(lambda: self.ctl.last_terminal is not None)
        self.assertEqual(self.ctl.last_terminal["outcome"]["code"], "rejected_by_ros")
        self.assertIsNone(self.ctl.last_terminal["ros_action_goal_uuid"])
        self.assertIsNone(self.ctl.trip)
        self.assertFalse(self.pending.exists())


class PureContractTests(unittest.TestCase):
    def test_goal_inputs_are_required_finite_and_radian(self):
        for args in (("", "0", "0"), ("nan", "0", "0"), ("1", "inf", "0"), ("1", "0", "3.5"),
                     ("1", "0", "abc")):
            with self.assertRaises(ValueError):
                g1.build_goal(*args)
        goal = g1.build_goal("100", "-50", str(-math.pi))
        self.assertEqual(len(goal), 16)
        self.assertEqual((goal["g_x"], goal["s_x"], goal["g_z"]), (100.0, 0.0, 0.0))

    def test_map_extent_is_advisory_only(self):
        goal = g1.build_goal("100", "-50", "0")
        note = g1.extent_note(goal, {"x": (-12.9, 10.8), "y": (-12.6, 7.4)})
        self.assertIn("仅提示", note)
        self.assertIsNone(g1.extent_note(g1.build_goal("0", "0", "0"), {"x": (-1, 1), "y": (-1, 1)}))
        ctl = g1.G1Controller(tempfile.mkdtemp(), tempfile.mkdtemp(),
                              pending_path=lambda: Path(tempfile.mkdtemp()) / "p.json")
        candidate = ctl.prepare("100", "-50", "0", "a", "", "0.5", "人工",
                                {"x": (-1, 1), "y": (-1, 1)})
        self.assertIn("仅提示", candidate["extent_advisory"])

    def test_request_id_canonical_and_separate_from_source_action_id(self):
        rid = str(uuid.uuid4())
        self.assertEqual(g1.check_request_id(rid), rid)
        self.assertIsNone(g1.check_request_id(""))
        for bad in (rid.upper(), "g2_20261127_01", "123"):
            with self.assertRaises(ValueError):
                g1.check_request_id(bad)
        self.assertEqual(g1.check_source_action_id(" g2_20261127_01 "), "g2_20261127_01")
        with self.assertRaises(ValueError):
            g1.check_source_action_id("  ")

    def test_clearance_is_human_evidence_at_least_045(self):
        self.assertEqual(g1.check_clearance("0.45", "双方卷尺")["clearance_m"], .45)
        for value, source in (("", "双方"), ("0.25", "双方"), ("0.5", ""), ("nan", "双方")):
            with self.assertRaises(ValueError):
                g1.check_clearance(value, source)

    def test_result_classification_and_host_decisions(self):
        def verdict(status, success, reason):
            return g1.classify({"type": "result", "request_id": "r", "data": {
                "ros_goal_status": status, "result": {"success": success, "reason": reason}}})
        cases = {
            (4, True, "arrived"): ("arrived", "return_to_task_layer"),
            (4, False, "arrived"): ("unknown", "verify_state_then_ask_human"),
            (6, True, "x"): ("unknown", "verify_state_then_ask_human"),
            (6, False, "timeout"): ("timeout_effect_unknown", "verify_pose_then_ask_human"),
            (6, False, "start_in_obstacle"): ("failed", "stop_ask_human_no_retry"),
            (6, False, "coarse_turn_align_limit"): ("failed", "stop_ask_human_no_retry"),
            (6, False, "fine_passage_blocked"): ("failed", "stop_ask_human_no_retry"),
            (6, False, "fine_lateral_exceeded"): ("failed", "manual_reset_then_reauthorise_once"),
            (6, False, "start_failed"): ("failed", "check_logs_do_not_resend_same_goal"),
            (6, False, "brand_new_reason"): ("failed", "stop_ask_human_no_retry"),
            (5, False, "operator_cancel"): ("cancelled", "record_cancel_confirm_stop_on_site"),
            (5, True, "operator_cancel"): ("unknown", "verify_state_then_ask_human"),
            (5, False, "arrived"): ("unknown", "verify_state_then_ask_human"),
            (6, False, "arrived"): ("unknown", "verify_state_then_ask_human"),
            (6, "false", "timeout"): ("unknown", "verify_state_then_ask_human"),
            (4, "yes", "arrived"): ("unknown", "verify_state_then_ask_human"),
            (2, None, None): ("unknown", "verify_state_then_ask_human"),
        }
        for args, (code, action) in cases.items():
            v = verdict(*args)
            self.assertEqual((v["code"], g1.host_decision(v)["action"]), (code, action), args)
        for malformed in (None, "arrived", [True, "arrived"]):
            v = g1.classify({"type": "result", "request_id": "r",
                             "data": {"ros_goal_status": 4, "result": malformed}})
            self.assertEqual((v["code"], v.get("malformed")), ("unknown", True), malformed)
        self.assertEqual(verdict(6, False, "brand_new_reason")["reason"], "brand_new_reason")
        lost = g1.classify({"type": "connection_lost", "data": {"reason": "x"}})
        self.assertEqual((lost["code"], lost["terminal"]), ("unknown", True))
        self.assertFalse(g1.classify({"type": "execution_state_unknown"})["terminal"])
        self.assertFalse(g1.classify({"type": "goal_rejected"})["wait_for_result"])

    def test_log_refuses_token_and_is_exclusive(self):
        log = g1.CallLog(tempfile.mkdtemp(), secrets=(TOKEN,))
        log.write({"type": "x", "value": "ok"})
        with self.assertRaises(ValueError):
            log.write({"type": "x", "value": "prefix" + TOKEN})
        self.assertNotIn(TOKEN, log.path.read_text(encoding="utf-8"))

    def test_shared_lock_only_owner_releases_or_archives(self):
        path = Path(tempfile.mkdtemp()) / "pending_client.json"
        field_pending.reserve_pending(path, {"request_id": "a", "owner": field_pending.G1_NUMERIC_OWNER})
        with self.assertRaises(FileExistsError):
            field_pending.reserve_pending(path, {"request_id": "b"})
        self.assertFalse(field_pending.release_pending(path, "b"))
        self.assertFalse(field_pending.release_pending(path, "a", field_pending.LEGACY_OWNER))
        with self.assertRaises(PermissionError):
            field_pending.archive_pending(path, field_pending.LEGACY_OWNER)
        self.assertTrue(field_pending.release_pending(path, "a", field_pending.G1_NUMERIC_OWNER))
        path.write_text('{"request_id": "old"}', encoding="utf-8")  # Pre-owner legacy file.
        self.assertEqual(field_pending.read_pending(path)["owner"], field_pending.LEGACY_OWNER)


class EntryTests(unittest.TestCase):
    def test_launcher_and_flag_select_tab_without_connecting(self):
        launcher = Path(nav.ROOT) / "启动619G1联调客户端.cmd"
        text = launcher.read_text(encoding="ascii")
        self.assertIn("field-console --g1-619", text)
        for word in ("ssh", "scp", "start_619_linkup", "--send", "192.168."):
            self.assertNotIn(word, text)
        root = tk.Tk()
        root.withdraw()
        try:
            app = Console(root, field_backend.DEFAULT_SCENE, open_g1_619=True)
            root.update()
            self.assertEqual(root.nametowidget(app.tabs.select()), app.g1_panel)
            self.assertIsNone(app.g1_panel.ctl.client)
        finally:
            for handle in root.tk.call("after", "info"):
                root.tk.call("after", "cancel", handle)
            root.destroy()
        root = tk.Tk()
        root.withdraw()
        try:
            app = Console(root, field_backend.DEFAULT_SCENE)
            root.update()
            self.assertNotEqual(root.nametowidget(app.tabs.select()), app.g1_panel)
        finally:
            for handle in root.tk.call("after", "info"):
                root.tk.call("after", "cancel", handle)
            root.destroy()


if __name__ == "__main__":
    unittest.main()
