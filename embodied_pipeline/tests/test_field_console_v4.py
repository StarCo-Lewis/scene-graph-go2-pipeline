"""Offline real Tk entry + fake original navigation transport. No WSL or hardware."""
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import patch, Mock
import urllib.request

from embodied_pipeline.ui import field_backend as files, v4_field_runner as runner
from embodied_pipeline.ui import v4_field_bridge as bridge, api_planner, field_worker
from embodied_pipeline.ui import navigation_controls as nav
from embodied_pipeline.ui.field_console import Console
from embodied_pipeline.execution import navigation_contract as contract
from embodied_pipeline.room_recursive import segment_planner_v3 as v3
from embodied_pipeline.room_recursive.segment_model_backend_v3 import ModelBackend

GUARDS = ExitStack()


def forbidden(*args, **kwargs):
    raise AssertionError("Offline tests prohibit network/process execution")


def setUpModule():
    for target in ("socket.create_connection", "socket.socket.connect",
                   "urllib.request.urlopen", "subprocess.Popen"):
        GUARDS.enter_context(patch(target, side_effect=forbidden))


def tearDownModule():
    GUARDS.close()


def local_completion(request, **kwargs):
    """Fake only the paid transport; run the four actual model-stage contracts."""
    value = json.loads(json.loads(request.data)["messages"][1]["content"])
    stage, data = value["stage"], value["input"]
    local = v3.LocalBackend()
    if stage == "bind_target":
        answer = local.bind_target(dict(data, object_index={"rows": data["object_index"]}))
    elif stage == "decompose":
        answer = local.decompose(data["segment"], data["room"])
    elif stage == "bind_local_roles":
        answer = local.bind_local_roles(data["segment"], data["decomposition"], data["room"])
    else:
        answer = local.match_skills(
            data["segment"], data["decomposition"], data["bound_roles"],
            {s["skill_id"]: s for s in data["catalogue_skills"]})
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(answer)}}]}


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(files, "ROOT", self.root))
        folder = self.root / "scene"
        folder.mkdir()
        files.write(folder / "scene_graph.json", [
            {"id": 5, "object_tag": "massage chair", "bbox_center": [2, 2, 0],
             "bbox_extent": [1, 1, 1]},
            {"id": 98, "object_tag": "office chair", "bbox_center": [4, 4, 0],
             "bbox_extent": [1, 1, 1]}])
        files.write(folder / "scene_graph_edges.json", [
            {"source": 5, "target": 98, "relation": "near", "verified": False}])
        files.write(folder / "scene_metadata.json", {
            "scene_id": "test", "unit": "metre", "up_axis": "z", "coordinate_frame": "scene"})
        self.scene = files.load_scene(folder)

    def prepare(self, text=None, **kw):
        return runner.prepare(self.scene, text or (
            "Navigate to the massage chair, then navigate to the office chair."),
            "ordered_goals", declared_single=True, **kw)


class RunnerTests(Fixture):
    def test_old_example_and_v4_template(self):
        self.assertEqual(runner.parse_instruction(
            "Navigate near the massage chair (ID 5) and stop. "
            "Do not pick up, lift, place, or move any object."), ["massage chair (ID 5)"])
        self.assertEqual(runner.parse_instruction(
            "First, go to the massage chair; then go to the office chair; "
            "finally, return to the massage chair."),
            ["massage chair", "office chair", "massage chair"])
        with self.assertRaises(ValueError):
            runner.parse_instruction("Navigate to the chair and pick up a cup.")

    def test_scope_requires_declaration_and_cross_room_start_refused(self):
        with self.assertRaises(ValueError):
            runner.prepare(self.scene, "Navigate to massage chair.")
        with self.assertRaises(ValueError):
            self.prepare(start_region="region_office")

    def test_success_attempts_and_root_never_dispatchable(self):
        folder = self.prepare()
        report = runner.run(folder)
        self.assertEqual(report["task_status"], "completed")
        self.assertEqual([a["target"]["locked_target_id"] for a in report["attempts"]], [5, 98])
        self.assertTrue(all(a["confirmed_state_advanced"] for a in report["attempts"]))
        self.assertFalse(report["physical_arrival_verified"])
        with self.assertRaises(ValueError):
            files.inspect_plan(folder / "v4/engineering_plan.json", self.scene)
        with self.assertRaises((ValueError, FileNotFoundError)):
            contract.dispatch_envelope(folder / "v4/nodes/node_001/engineering_plan.json")
        with self.assertRaises(FileExistsError):
            runner.run(folder)
        with self.assertRaises(ValueError):
            files.submit(folder)

    def test_failure_unknown_missing_observation_stop_and_record(self):
        for fault, expected in (("fail", "failure"), ("unknown", "uncertain"),
                                ("no_observation", "uncertain")):
            with self.subTest(fault=fault):
                folder = self.prepare()
                report = runner.run(folder, faults={"node_001": fault})
                self.assertEqual(report["task_status"], "stopped")
                self.assertEqual(len(report["attempts"]), 1)
                self.assertEqual(report["attempts"][0]["result"]["conclusion"], expected)
                memory = files.read(folder / "v4/task_memory.json")
                self.assertEqual(memory["completed_visits"], [])
                self.assertEqual(memory["referents"], {})
                self.assertFalse((folder / "v4/nodes/node_002").exists())

    def test_explicit_id_and_revisit(self):
        folder = self.prepare(
            "Navigate to massage chair (ID 5), then navigate to office chair (ID 98), "
            "then return to massage chair (ID 5).")
        report = runner.run(folder)
        self.assertEqual(report["task_status"], "completed", report["stop"])
        self.assertEqual([a["target"]["locked_target_id"] for a in report["attempts"]],
                         [5, 98, 5])

    def test_incorrect_explicit_id_is_not_silently_accepted(self):
        folder = self.prepare("Navigate to office chair (ID 5).")
        report = runner.run(folder)
        self.assertEqual(report["task_status"], "stopped")
        self.assertEqual(report["attempts"], [])

    def test_job_nodes_or_visits_tamper_stops_before_backend(self):
        for field in ("nodes", "visits"):
            folder = self.prepare()
            job = files.read(folder / "v4_job.json")
            if field == "nodes":
                job["scene"]["nodes"][0]["object_tag"] = "tampered"
            else:
                job["visits"].reverse()
            (folder / "v4_job.json").write_text(json.dumps(job), encoding="utf-8")
            report = runner.run(folder)
            self.assertEqual(report["task_status"], "stopped")
            self.assertEqual(report["attempts"], [])

    def test_stale_result_and_scene_revision(self):
        folder = self.prepare()
        report = runner.run(folder)
        self.assertTrue(runner.accepts_result(folder, self.scene, report))
        self.assertFalse(runner.accepts_result(folder.with_name("other"), self.scene, report))
        changed = dict(self.scene, graph_hash="other")
        self.assertFalse(runner.accepts_result(folder, changed, report))

    def test_model_path_actual_callbacks_with_fake_transport(self):
        folder = self.prepare()
        local = v3.LocalBackend()
        calls = []

        def sender(request, **kwargs):
            self.assertEqual(kwargs["attempts"], 1)
            payload = json.loads(request.data)
            data = json.loads(payload["messages"][1]["content"])
            stage, value = data["stage"], data["input"]
            self.assertEqual(value["field_scope_basis"], runner.SCOPE_NOTE)
            self.assertFalse(value["physical_room_or_clearance_verified"])
            calls.append(stage)
            if stage == "bind_target":
                value = dict(value, object_index={"rows": value["object_index"]})
                answer = local.bind_target(value)
            elif stage == "decompose":
                answer = local.decompose(value["segment"], value["room"])
            elif stage == "bind_local_roles":
                answer = local.bind_local_roles(value["segment"], value["decomposition"],
                                               value["room"])
            else:
                answer = local.match_skills(
                    value["segment"], value["decomposition"], value["bound_roles"],
                    {s["skill_id"]: s for s in value["catalogue_skills"]})
            return {"choices": [{"finish_reason": "stop",
                                 "message": {"content": json.dumps(answer)}}]}
        model = runner.FieldModelBackend(folder / "v4", sender=sender, scope_basis=runner.SCOPE_NOTE)
        self.stack.enter_context(patch.object(api_planner, "ROOT", self.root))
        self.stack.enter_context(patch.object(field_worker, "ROOT", self.root))
        config = api_planner.config_for(folder, "offline-model", "https://example.invalid/v1",
                                        "offline-secret", "/unused/python", "/unused/model")
        config.update(runner="field_v4", v4_job_sha256=files.sha(folder / "v4_job.json"))
        with patch.object(runner, "FieldModelBackend", return_value=model):
            self.assertEqual(api_planner.run_config(config), 0)
        self.assertEqual(calls, ["bind_target", "decompose", "bind_local_roles",
                                 "match_skills"] * 2)
        self.assertNotIn("offline-secret", json.dumps(api_planner.public_config(config)))
        for path in folder.rglob("*.json"):
            self.assertNotIn("offline-secret", path.read_text(encoding="utf-8"))


class FakeNavigationClient:
    transport = "nebula.navigation.tcp.v1"

    def __init__(self, panel, fail=False):
        self.panel, self.fail = panel, fail
        self.closed = threading.Event()
        self.status = {"coordinate_frame": "scene", "busy": False,
                       "motion_enabled": True, "action_available": True}
        self.calls = []
        self.active = False

    def navigate(self, request, request_id):
        self.calls.append(copy.deepcopy(request))
        row = {"type": "result", "request_id": request_id, "coordinate_frame": "scene",
               "client_connection_id": self.panel.connection_id,
               "data": {"ros_goal_status": 6 if self.fail else 4,
                        "result": {"success": not self.fail,
                                   "reason": "blocked" if self.fail else "arrived"}}}
        self.panel.events.put(row)
        return request_id

    def close(self):
        self.closed.set()


class RealUiTests(Fixture):
    def setUp(self):
        super().setUp()
        self.tk = tk.Tk()
        self.addCleanup(self.cleanup_tk)
        self.app = Console(self.tk, self.scene["folder"])
        self.tk.withdraw()
        self.stack.enter_context(patch.object(nav, "ROOT", self.root))
        self.stack.enter_context(patch.object(nav, "PENDING", self.root / "pending.json"))
        self.stack.enter_context(patch.object(nav, "scene_grid", return_value=None))
        self.stack.enter_context(patch.object(nav, "validate_endpoint",
                                             return_value={"free": True, "synthetic": True}))
        self.stack.enter_context(patch.object(self.app.navigation_view, "preview_goals"))
        self.stack.enter_context(patch.object(self.app.navigation_view, "observe"))
        self.stack.enter_context(patch.object(nav.messagebox, "askyesno", return_value=True))
        self.stack.enter_context(patch.object(nav.messagebox, "showerror"))

    def cleanup_tk(self):
        self.app.api.abandon_node()
        # Let the worker consume abandon before its temporary directory is removed.
        if self.app.api.busy:
            end = time.monotonic() + 3
            while self.app.api.busy and time.monotonic() < end:
                self.tk.update()
                time.sleep(.02)
        for handle in self.tk.tk.call("after", "info"):
            self.tk.tk.call("after", "cancel", handle)
        self.tk.destroy()

    def until(self, condition, timeout=8):
        end = time.monotonic() + timeout
        while not condition() and time.monotonic() < end:
            self.tk.update()
            time.sleep(.01)
        self.assertTrue(condition(), self.app.api.state.get())

    def start_ui(self, manual=False):
        api = self.app.api
        api.single_scope.set(True)
        api.v4_execution.set("field_manual" if manual else "simulated")
        self.app.multi_navigation.instruction.delete("1.0", "end")
        self.app.multi_navigation.instruction.insert(
            "1.0", "Navigate to massage chair, then navigate to office chair.")
        self.app.multi_navigation.plan()

    def approve_current(self):
        panel = self.app.controls
        panel.set_start({"x": 0, "y": 0, "yaw": 0})
        # Synthetic pose only; do not use it as an actual field measurement.
        panel.set_goal({"x": 0, "y": 0, "yaw": 0}, automatic=False)
        for v in panel.confirmations.values():
            v.set(True)
        panel.hardware.set(True)
        panel.dispatch()

    def test_normal_single_default_runs_without_key(self):
        self.app.api.single_scope.set(True)
        self.app.instruction.insert("1.0", "Navigate to massage chair.")
        self.app.submit_button.invoke()
        self.until(lambda: not self.app.api.busy)
        self.assertEqual(files.read(self.app.session / "v4_summary.json")["task_status"],
                         "completed")
        self.assertIsNone(self.app.loaded_plan_path)
        self.assertTrue(self.app.send_button.instate(["disabled"]))

    def test_ui_two_manual_nodes_no_preplanning_before_observation(self):
        self.start_ui(manual=True)
        self.until(lambda: self.app.api.manual_node is not None)
        panel = self.app.controls
        panel.connection_id = "fake-connection"
        client = panel.client = FakeNavigationClient(panel)
        self.assertEqual(client.calls, [])
        for number, oid in ((1, 5), (2, 98)):
            self.until(lambda: self.app.api.manual_node["node_id"] == "node_%03d" % number)
            current = copy.deepcopy(self.app.api.manual_node)
            self.approve_current()
            with self.assertRaises(FileExistsError):
                self.approve_current()
            directory = bridge.channel(self.app.session, current)
            self.until(lambda: (directory / "awaiting_observation.json").exists())
            self.assertEqual(len(client.calls), number)
            self.assertFalse((directory.parent / ("node_%03d" % (number + 1))).exists())
            self.app.api.observed_region.set(runner.SINGLE_REGION)
            self.app.api.observed_ids.set(str(oid))
            self.app.api.record_observation()
        self.until(lambda: not self.app.api.busy)
        report = files.read(self.app.session / "v4_summary.json")
        self.assertEqual(report["task_status"], "completed", report["stop"])
        self.assertEqual(len(report["attempts"]), 2)
        self.assertTrue(all(not a["observed_position"]["synthetic"] for a in report["attempts"]))
        self.assertIsNone(self.app.loaded_plan_path)

    def test_paid_ui_configuration_uses_same_disk_manual_rendezvous_with_fakes(self):
        self.app.api.v4_backend.set("WSL Qwen (paid)")
        self.app.api.key.set("offline-only-secret")
        original = runner.FieldModelBackend
        models = []

        def factory(*args, **kwargs):
            model = original(*args, **kwargs, sender=local_completion)
            models.append(model)
            return model

        def fake_wsl(command, config):
            self.assertNotIn("offline-only-secret", str(command))
            return {"exit_code": api_planner.run_config(config), "message": ""}

        with patch.object(api_planner, "ROOT", self.root), \
                patch.object(field_worker, "ROOT", self.root), \
                patch.object(api_planner, "launch_wsl", side_effect=fake_wsl) as launch, \
                patch.object(runner, "FieldModelBackend", side_effect=factory):
            self.test_ui_two_manual_nodes_no_preplanning_before_observation()
        launch.assert_called_once()
        self.assertEqual(len(models[0].requests), 8)
        for path in self.app.session.rglob("*.json"):
            self.assertNotIn("offline-only-secret", path.read_text(encoding="utf-8"))

    def test_manual_failure_or_uncertain_stops(self):
        for failure in (True, False):
            self.start_ui(manual=True)
            self.until(lambda: self.app.api.manual_node is not None)
            panel = self.app.controls
            panel.connection_id = "fake-connection"
            client = panel.client = FakeNavigationClient(panel, fail=failure)
            command = copy.deepcopy(self.app.api.manual_node)
            self.approve_current()
            directory = bridge.channel(self.app.session, command)
            if not failure:
                self.until(lambda: (directory / "awaiting_observation.json").exists())
                self.app.api.record_observation(uncertain=True)
            self.until(lambda: not self.app.api.busy)
            report = files.read(self.app.session / "v4_summary.json")
            self.assertEqual(len(client.calls), 1)
            self.assertEqual(len(report["attempts"]), 1)
            self.assertEqual(report["attempts"][0]["result"]["conclusion"],
                             "failure" if failure else "uncertain")
            self.assertFalse(report["attempts"][0]["confirmed_state_advanced"])
            self.assertFalse((self.app.session / "v4/nodes/node_002").exists())

    def test_old_event_and_scene_switch_cannot_load_old_result(self):
        self.start_ui()
        old = self.app.session
        self.app.load_scene(self.scene["folder"])
        self.until(lambda: not self.app.api.busy)
        self.assertIsNone(self.app.session)
        self.assertIsNone(self.app.loaded_plan_path)
        self.assertFalse(self.app.api.single_scope.get())
        self.assertNotIn(old.name, self.app.plan_box.get("1.0", "end"))

    def test_foreign_background_event_cannot_clear_current_busy_job(self):
        self.start_ui(manual=True)
        current = self.app.session
        self.app.api.events.put({"folder": current.with_name("old"), "v4": True,
                                 "exit_code": 0, "message": "old result"})
        self.app.api.poll()
        self.assertTrue(self.app.api.busy)
        self.assertEqual(self.app.api.active_job, current)
        self.until(lambda: self.app.api.manual_node is not None)
        self.app.api.abandon_node()
        self.until(lambda: not self.app.api.busy)

    def test_manual_decline_and_expired_ready_never_send(self):
        self.start_ui(manual=True)
        self.until(lambda: self.app.api.manual_node is not None)
        panel = self.app.controls
        panel.connection_id = "fake"
        client = panel.client = FakeNavigationClient(panel)
        with patch.object(nav.messagebox, "askyesno", return_value=False):
            self.approve_current()
        self.until(lambda: not self.app.api.busy)
        self.assertEqual(client.calls, [])
        self.assertEqual(files.read(self.app.session / "v4/task_memory.json")["attempts"], [])

    def test_expired_authorization_never_delays_a_send(self):
        original = bridge.FieldExecutor
        with patch.object(bridge, "FieldExecutor",
                          side_effect=lambda folder: original(folder, result_timeout=.1)):
            self.start_ui(manual=True)
            self.until(lambda: self.app.api.manual_node is not None)
        panel = self.app.controls
        panel.connection_id = "fake"
        client = panel.client = FakeNavigationClient(panel)
        self.approve_current()
        # Simulate a paused UI. Worker lease expires before it can send.
        time.sleep(.3)
        self.until(lambda: not self.app.api.busy)
        self.assertEqual(client.calls, [])
        self.assertEqual(files.read(self.app.session / "v4/task_memory.json")["attempts"], [])

    def test_changed_scene_bytes_after_approval_block_sender(self):
        self.start_ui(manual=True)
        self.until(lambda: self.app.api.manual_node is not None)
        panel = self.app.controls
        panel.connection_id = "fake"
        client = panel.client = FakeNavigationClient(panel)
        self.approve_current()
        (self.scene["folder"] / "scene_graph_edges.json").write_text("[]", encoding="utf-8")
        self.until(lambda: not self.app.api.busy)
        self.assertEqual(client.calls, [])
        self.assertEqual(files.read(self.app.session / "v4/task_memory.json")["attempts"], [])

    def test_send_exception_is_attempt_unknown_and_no_next_node(self):
        self.start_ui(manual=True)
        self.until(lambda: self.app.api.manual_node is not None)
        panel = self.app.controls
        panel.connection_id = "fake"
        client = panel.client = FakeNavigationClient(panel)
        with patch.object(client, "navigate", side_effect=OSError("lost acknowledgement")) as send:
            self.approve_current()
            self.until(lambda: not self.app.api.busy)
            self.assertEqual(send.call_count, 1)
        memory = files.read(self.app.session / "v4/task_memory.json")
        self.assertEqual(len(memory["attempts"]), 1)
        self.assertEqual(memory["attempts"][0]["result"]["conclusion"], "uncertain")
        self.assertEqual(memory["completed_nodes"], [])
        self.assertFalse((self.app.session / "v4/nodes/node_002").exists())

    def test_connection_changed_after_approval_requires_fresh_task(self):
        self.start_ui(manual=True)
        self.until(lambda: self.app.api.manual_node is not None)
        panel = self.app.controls
        panel.connection_id = "first-connection"
        client = panel.client = FakeNavigationClient(panel)
        self.approve_current()
        panel.connection_id = "different-connection"
        self.until(lambda: not self.app.api.busy)
        self.assertEqual(client.calls, [])
        self.assertEqual(files.read(self.app.session / "v4/task_memory.json")["attempts"], [])

    def test_stale_receipt_ignored_and_manual_wrong_observation_fails(self):
        self.start_ui(manual=True)
        self.until(lambda: self.app.api.manual_node is not None)
        panel = self.app.controls
        panel.connection_id = "fake"
        client = panel.client = FakeNavigationClient(panel)
        with patch.object(client, "navigate", return_value="fake"):
            self.approve_current()
            self.until(lambda: self.app.api.v4_transport_id is not None)
        command = copy.deepcopy(self.app.api.manual_node)
        directory = bridge.channel(self.app.session, command)
        row = {"type": "result", "request_id": "old", "coordinate_frame": "scene",
               "client_connection_id": "fake",
               "data": {"ros_goal_status": 4, "result": {"success": True, "reason": "arrived"}}}
        panel.events.put(row)
        self.tk.update()
        panel.poll()
        self.assertFalse((directory / "terminal.json").exists())
        row["request_id"] = self.app.api.v4_transport_id
        row["coordinate_frame"] = "wrong_frame"
        panel.events.put(copy.deepcopy(row))
        panel.poll()
        self.assertTrue(panel.active)
        self.assertTrue(nav.PENDING.exists())
        self.assertEqual(panel.current_request_id, self.app.api.v4_transport_id)
        self.assertFalse((directory / "terminal.json").exists())
        row["coordinate_frame"] = "scene"
        panel.events.put(row)
        self.until(lambda: (directory / "awaiting_observation.json").exists())
        self.app.api.observed_region.set(runner.SINGLE_REGION)
        self.app.api.observed_ids.set("98")  # Explicitly observed the wrong target.
        self.app.api.record_observation()
        self.until(lambda: not self.app.api.busy)
        memory = files.read(self.app.session / "v4/task_memory.json")
        self.assertEqual(memory["attempts"][0]["result"]["conclusion"], "failure")
        self.assertEqual(memory["completed_nodes"], [])


class BridgeTests(Fixture):
    def test_tcp_frame_is_checked_before_active_is_released(self):
        from embodied_pipeline.execution.tcp_client import NavigationClient
        from embodied_pipeline.execution.tcp_protocol import encode, PROTOCOL
        records = []
        client = NavigationClient(lambda row: records.append((row, client.active)))
        client.active = "current"
        client.active_frame = "scene"
        client.sock = Mock()
        body = {"protocol": PROTOCOL, "type": "result", "request_id": "current",
                "data": {"ros_goal_status": 4, "result": {"success": True}}}
        client.sock.recv.side_effect = [
            encode(body) + encode(dict(body, coordinate_frame="wrong_frame"))
            + encode(dict(body, coordinate_frame="scene")), b""]
        client.receive()
        self.assertEqual([row[0]["type"] for row in records],
                         ["ignored_terminal", "ignored_terminal", "result", "connection_lost"])
        self.assertEqual([row[1] for row in records[:3]], ["current", "current", None])

    def test_native_ros_callback_rejects_foreign_or_wrong_frame(self):
        from embodied_pipeline.execution.ros2_client import Ros2NavigationClient
        records = []
        client = Ros2NavigationClient(records.append, self.root / "ros")
        client.active, client.frame = "current", "scene"
        client.on_event({"type": "result", "request_id": "old", "coordinate_frame": "scene"})
        self.assertEqual(client.active, "current")
        client.on_event({"type": "result", "request_id": "current",
                         "coordinate_frame": "wrong"})
        self.assertEqual(client.active, "current")
        client.on_event({"type": "result", "request_id": "current",
                         "coordinate_frame": "scene"})
        self.assertIsNone(client.active)

    def test_nonspatial_rejection_can_omit_frame(self):
        from embodied_pipeline.execution.tcp_client import terminal_identity_problem
        self.assertIsNone(terminal_identity_problem(
            {"type": "dispatch_rejected", "request_id": "current"}, "current", "scene"))
        self.assertIsNotNone(terminal_identity_problem(
            {"type": "dispatch_rejected", "request_id": "current",
             "coordinate_frame": "wrong"}, "current", "scene"))

    def test_missing_portal_point_never_substitutes_a_scene_object(self):
        folder = self.prepare(execution="field_manual")
        executor = bridge.FieldExecutor(folder, approval_timeout=.01)
        with self.assertRaisesRegex(ValueError, "portal_point_adapter_missing"):
            executor.prepare({"node_id": "node_001", "segment": {"kind": "exit"}}, {})
        self.assertFalse((folder / "v4/nodes/node_001/field_binding.json").exists())

    def test_foreign_scene_overlay_is_rejected(self):
        path = self.root / "wrong_overlay.json"
        files.write(path, {"scene_id": "scene200", "regions": []})
        with self.assertRaises(ValueError):
            self.prepare(overlay_path=path, start_region="region_office")

    def test_missing_current_observation_cannot_be_filled_early(self):
        folder = self.prepare(execution="field_manual")
        command = {"command_id": folder.name + ":node_001", "task_id": folder.name,
                   "node_id": "node_001", "scene_sha256": "fake"}
        with self.assertRaises(ValueError):
            bridge.observe(folder, command, runner.SINGLE_REGION, [5])


if __name__ == "__main__":
    unittest.main()
