"""V4 node loop -> 619 G1 numeric page hand-off on the real D3619 scene.

Real Tk console, real V4 local backend, real NavigationClient / Ros2NavigationClient
with an in-memory bridge socket or a mock ROS driver. No network, WSL, robot or API.
The start pose used for map candidates is a declared test value, not a field pose.
"""
import copy
import json
import shutil
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import uuid

from embodied_pipeline.execution import g1_619_call as g1
from embodied_pipeline.execution import navigation_contract as contract
from embodied_pipeline.execution.ros2_client import Ros2NavigationClient
from embodied_pipeline.ui import api_planner, field_backend as files
from embodied_pipeline.ui import v4_field_bridge as bridge, v4_field_runner as runner
from embodied_pipeline.ui.field_console import Console
from embodied_pipeline.tests import test_g1_619_panel as base

INSTRUCTION = "Navigate to the massage chair, then navigate to the office chair."
TARGETS = (5, 98)


def setUpModule():
    base.setUpModule()


def tearDownModule():
    base.tearDownModule()


class Handoff(base.Base):
    scene_folder = files.DEFAULT_SCENE

    def setUp(self):
        super().setUp()
        self.stack.enter_context(patch.object(files, "ROOT", self.root))
        if self.scene_folder != files.DEFAULT_SCENE:
            self.app.load_scene(self.scene_folder)
        self.api = self.app.api
        self.addCleanup(self.stop_v4)

    def stop_v4(self):
        self.api.abandon_node()
        end = time.monotonic() + 4
        while self.api.busy and time.monotonic() < end:
            self.tk.update()
            time.sleep(.02)

    def run_v4(self):
        self.panel.v4_instruction.set(INSTRUCTION)
        self.api.single_scope.set(True)
        self.panel.run_v4()
        self.assertEqual(self.api.running_execution, "field_g1_619")

    def wait_node(self, number):
        name = "node_%03d" % number
        self.until(lambda: self.panel.v4 is not None
                   and self.panel.v4["command"]["node_id"] == name, timeout=20)
        return copy.deepcopy(self.panel.v4["command"])

    def approve(self, start=(0.0, 0.0, 0.0)):
        for key, value in zip(("x", "y", "yaw"), start):
            self.panel.v4_start[key].set(repr(value))
        self.panel.v4_map_candidate()
        self.panel.inputs["clearance_m"].set("0.45")
        self.panel.inputs["clearance_source"].set("组2 与导航侧现场卷尺确认")
        self.panel.operator_ok.set(True)
        self.panel.frame_ok.set(True)
        self.panel.send()

    def observe(self, oid):
        self.api.observed_region.set(runner.SINGLE_REGION)
        self.api.observed_ids.set(str(oid))
        self.api.record_observation()

    def summary(self):
        self.until(lambda: not self.api.busy, timeout=20)
        return files.read(self.app.session / "v4_summary.json")


class TcpHandoffTests(Handoff):
    def setUp(self):
        super().setUp()
        self.bridge = base.FakeBridgeSocket(base.HELLO)
        self.stack.enter_context(patch("socket.create_connection", return_value=self.bridge))
        self.panel.transport.set("TCP 网桥")
        self.panel.token.set(base.TOKEN)
        self.panel.connect_button.invoke()
        self.until(lambda: (self.ctl.report or {}).get("send_ok"))

    def sent(self, count):
        self.until(lambda: len(self.bridge.navigates()) == count)
        return self.bridge.navigates()[-1]

    def answer(self, packet, kind, data=None):
        self.bridge.feed({"type": kind, "request_id": packet["request_id"],
                          "coordinate_frame": g1.FRAME_619, "data": data or {}})

    def result(self, packet, status, success, reason):
        self.answer(packet, "result", {"ros_goal_status": status, "result": {
            "success": success, "reason": reason, "final_pose": {}, "internal_error": -1.0,
            "elapsed": 9.0, "uncertainty": -1.0, "blocked_distance": -1.0,
            "blocked_bearing": 0.0}})

    def test_floorboard_coordinates_prefilled_and_refreshed_without_sending(self):
        self.panel.v4_instruction.set("Navigate to the floorboard (ID 119).")
        self.api.single_scope.set(True)
        self.panel.run_v4()
        self.wait_node(1)
        panel = self.panel
        self.assertEqual(panel.v4["target"], 119)
        self.assertEqual(panel.v4["pose_source"]["kind"], "map_bbox_preview")
        self.assertTrue(all(panel.inputs[k].get() for k in ("gx", "gy", "gyaw")))
        panel.operator_ok.set(True)
        panel.v4_start["x"].set("0")
        self.assertFalse(panel.inputs["gx"].get())
        self.assertFalse(panel.operator_ok.get())
        panel.v4_start["y"].set("0")
        panel.v4_start["yaw"].set("0")
        self.assertEqual(panel.v4["pose_source"]["kind"], "map_bbox_candidate")
        self.assertTrue(all(panel.inputs[k].get() for k in ("gx", "gy", "gyaw")))
        panel.v4_start["yaw"].set("invalid")
        self.assertFalse(panel.inputs["gx"].get())
        self.assertIsNone(panel.v4["pose_source"])
        self.assertFalse(self.bridge.navigates())

    def test_two_nodes_each_approved_sent_once_and_observed(self):
        self.run_v4()
        for number, oid in enumerate(TARGETS, 1):
            command = self.wait_node(number)
            self.assertEqual(self.panel.inputs["source_action_id"].get(), command["command_id"])
            self.assertEqual(self.panel.v4["target"], oid)
            self.assertIsNone(self.app.loaded_plan_path)  # No legacy plan for G1 nodes.
            directory = bridge.channel(self.app.session, command)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                contract.dispatch_envelope(directory / "engineering_plan.json")
            self.tk.update()
            self.assertEqual(len(self.bridge.navigates()), number - 1)  # Not before approval.
            self.approve()
            source = self.panel.v4["config"]["pose_source"]
            self.assertEqual(source["bbox_standoff_m"], g1.MIN_CLEARANCE_M)
            self.assertTrue(source["bbox_standoff_is_not_site_clearance"])
            with self.assertRaisesRegex(ValueError, "已批准"):
                self.panel.send()  # A second approval is refused.
            packet = self.sent(number)
            self.assertEqual(packet["source_action_id"], command["command_id"])
            self.assertEqual(packet["request_id"], self.panel.v4["request_id"])
            self.answer(packet, "goal_accepted")
            self.result(packet, 4, True, "arrived")
            self.until(lambda: (directory / "awaiting_observation.json").exists())
            terminal = files.read(directory / "terminal.json")
            self.assertEqual(terminal["status"], "succeeded")
            self.assertFalse(terminal["physical_arrival_independently_verified"])
            # Nothing for the next node until the independent observation is in.
            self.assertFalse((directory.parent / ("node_%03d" % (number + 1))).exists())
            self.observe(oid)
        report = self.summary()
        self.assertEqual(report["task_status"], "completed", report.get("stop"))
        self.assertEqual(len(report["attempts"]), 2)
        self.assertEqual(len(self.bridge.navigates()), 2)
        self.assertTrue(self.app.send_button.instate(["disabled"]))
        self.assertIsNone(self.panel.v4)

    def test_failed_result_stops_and_records_one_attempt(self):
        self.run_v4()
        command = self.wait_node(1)
        self.approve()
        packet = self.sent(1)
        self.answer(packet, "goal_accepted")
        self.result(packet, 6, False, "planning_failed")
        report = self.summary()
        self.assertNotEqual(report["task_status"], "completed")
        self.assertEqual(len(report["attempts"]), 1)
        attempt = report["attempts"][0]
        self.assertEqual(attempt["result"]["conclusion"], "failure")
        self.assertFalse(attempt["confirmed_state_advanced"])
        self.assertFalse((bridge.channel(self.app.session, command).parent / "node_002").exists())
        self.assertEqual(len(self.bridge.navigates()), 1)

    def test_arrived_then_connection_lost_in_one_batch_uses_the_arrived_row(self):
        self.run_v4()
        command = self.wait_node(1)
        self.approve()
        packet = self.sent(1)
        self.answer(packet, "goal_accepted")
        self.until(lambda: self.ctl.trip is not None and self.ctl.trip["events"] >= 1)
        # Queue both rows without pumping, so they are applied in the same poll.
        self.result(packet, 4, True, "arrived")
        end = time.monotonic() + 3
        while self.ctl.events.qsize() < 1 and time.monotonic() < end:
            time.sleep(.01)
        self.bridge.drop()
        while self.ctl.events.qsize() < 2 and time.monotonic() < end:
            time.sleep(.01)
        self.assertGreaterEqual(self.ctl.events.qsize(), 2)
        directory = bridge.channel(self.app.session, command)
        self.until(lambda: (directory / "terminal.json").exists())
        terminal = files.read(directory / "terminal.json")
        self.assertEqual(terminal["status"], "succeeded")
        self.assertEqual(terminal["transport_feedback"]["type"], "result")
        self.assertEqual(terminal["g1_classification"]["code"], "arrived")

    def test_connection_lost_is_unknown_and_stops(self):
        self.run_v4()
        self.wait_node(1)
        self.approve()
        packet = self.sent(1)
        self.answer(packet, "goal_accepted")
        self.bridge.drop()
        report = self.summary()
        attempt = report["attempts"][0]
        self.assertEqual(attempt["result"]["conclusion"], "uncertain")
        self.assertFalse(attempt["confirmed_state_advanced"])
        self.assertTrue(base.nav.PENDING.exists())  # Unknown keeps the shared lock.

    def test_connection_switch_after_approval_voids_it(self):
        self.run_v4()
        command = self.wait_node(1)
        with patch.object(self.panel.console.api, "approve_node",
                          wraps=self.api.approve_node) as approve:
            self.approve()
            approve.assert_called_once()
        self.ctl.connection_id = "another-connection"  # As if reconnected before dispatch.
        report = self.summary()
        self.assertEqual(self.bridge.navigates(), [])
        terminal = files.read(bridge.channel(self.app.session, command) / "terminal.json")
        self.assertEqual(terminal["status"], "unknown")
        self.assertIs(terminal["dispatch_attempted"], False)
        self.assertEqual(terminal["error_function"], "dispatch_v4")
        self.assertIn("g1_619_panel.py:", terminal["error_at"])
        self.assertIn("批准后连接已切换", terminal["error_message"])
        self.assertNotEqual(report["task_status"], "completed")

    def test_unbound_page_cannot_send_while_v4_owns_it(self):
        self.run_v4()
        self.wait_node(1)
        self.panel.unbind_v4()
        base.TcpTests.fill(self, action="manual-bypass")
        with self.assertRaisesRegex(ValueError, "V4 现场任务"):
            self.panel.send()
        self.assertEqual(self.bridge.navigates(), [])

    def test_scene_file_change_after_binding_blocks_approval(self):
        self.run_v4()
        self.wait_node(1)
        meta = self.app.session / "scene/scene_metadata.json"
        meta.write_text(meta.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "不一致"):
            self.approve()
        self.assertEqual(self.bridge.navigates(), [])


class WrongFrameTests(Handoff):
    def setUp(self):
        self._scene_temp = __import__("tempfile").TemporaryDirectory()
        folder = Path(self._scene_temp.name) / "scene"
        shutil.copytree(files.DEFAULT_SCENE, folder)
        meta = json.loads((folder / "scene_metadata.json").read_text(encoding="utf-8"))
        meta["coordinate_frame"] = "scene"
        (folder / "scene_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        self.scene_folder = folder
        super().setUp()
        self.addCleanup(self._scene_temp.cleanup)

    def test_non_619_frame_scene_is_never_bound(self):
        self.run_v4()
        report = self.summary()
        self.assertIsNone(self.panel.v4)
        self.assertNotEqual(report["task_status"], "completed")
        self.assertEqual(report["attempts"], [])


class Ros2HandoffTests(Handoff):
    def setUp(self):
        super().setUp()
        self.driver = Mock()
        self.driver.ready.return_value = True
        runtime = self.root / "ros2"
        self.ctl.ros2_factory = lambda cb: Ros2NavigationClient(cb, runtime, lambda: self.driver)
        self.panel.transport.set("ROS2 直连")
        self.panel.connect_button.invoke()
        self.until(lambda: (self.ctl.report or {}).get("send_ok"))

    def test_two_nodes_over_ros2(self):
        self.run_v4()
        for number, oid in enumerate(TARGETS, 1):
            command = self.wait_node(number)
            self.approve()
            self.until(lambda: self.driver.start.call_count == number)
            goal, accepted, feedback, result, error = self.driver.start.call_args.args
            native = uuid.uuid4()
            accepted(SimpleNamespace(accepted=True,
                                     goal_id=SimpleNamespace(uuid=list(native.bytes))))
            result(4, {"success": True, "reason": "arrived"})
            directory = bridge.channel(self.app.session, command)
            self.until(lambda: (directory / "awaiting_observation.json").exists())
            self.assertEqual(files.read(directory / "terminal.json")["status"], "succeeded")
            self.observe(oid)
        report = self.summary()
        self.assertEqual(report["task_status"], "completed", report.get("stop"))
        self.assertEqual(self.driver.start.call_count, 2)


class NativeLauncherTests(unittest.TestCase):
    def test_linux_gui_uses_native_python_not_wsl(self):
        with patch.object(api_planner.sys, "executable", "/usr/bin/python3"):
            argv = api_planner.launch_command("", platform="linux")
        self.assertEqual(argv[:3], ["/usr/bin/python3", "-B", "-c"])
        self.assertNotIn("wsl.exe", argv)
        self.assertEqual(argv[-1], str(api_planner.ROOT))
        with self.assertRaisesRegex(ValueError, "Windows"):
            api_planner.launch_command("", "Ubuntu", platform="linux")

    def test_windows_launcher_unchanged(self):
        argv = api_planner.launch_command("/usr/bin/python3", platform="win32")
        self.assertEqual(argv[:3], ["wsl.exe", "--exec", "/usr/bin/python3"])


if __name__ == "__main__":
    unittest.main()
