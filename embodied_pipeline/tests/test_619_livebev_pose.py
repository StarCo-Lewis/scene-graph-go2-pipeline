"""Offline tests of the deployed localization state machine and the Windows client."""
from concurrent.futures import Future
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, mock_open, patch

from embodied_pipeline.tests import test_g1_619_panel as base
from embodied_pipeline.tests.test_g1_v4_handoff import Handoff

spec = importlib.util.spec_from_file_location(
    "livebev_pose", Path(__file__).resolve().parents[2] / "tools/619_livebev/livebev_pose.py")
loc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loc)

setUpModule = base.setUpModule
tearDownModule = base.tearDownModule


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.now = 20.
        self.future = Future()
        self.start = Mock(return_value=self.future)
        self.publish = Mock(return_value=(20, 5))
        self.l = loc.Localization((10, 20, math.pi/2), self.publish, self.start, lambda: self.now)

    def test_only_correlated_arrow_starts_localization_and_only_live_pose_completes(self):
        seed = [1., 2., .3]
        self.l.on_status({"running": False})
        self.l.initialize(seed, loc.FRAME)
        arrow = self.publish.call_args.args[0]
        self.assertAlmostEqual(arrow[0], 8.)
        self.assertAlmostEqual(arrow[1], 21.)
        self.assertAlmostEqual(arrow[2], math.pi/2+.3)
        self.l.on_status({"running": False, "pose": dict(x=8, y=21, yaw_deg=107)})
        self.l.arrow_accepted((20, 4), "map", arrow)
        self.l.arrow_accepted((20, 5), "odom", arrow)
        self.l.arrow_accepted((20, 5), "map", (0, 0, 0))
        self.start.assert_not_called()
        with self.assertRaises(ValueError):
            self.l.initialize(seed, loc.FRAME)
        self.l.arrow_accepted((20, 5), "map", arrow)
        self.l.arrow_accepted((20, 5), "map", arrow)
        self.start.assert_called_once_with()
        self.future.set_result(Mock(success=True))
        self.l.on_status({"running": False})
        with self.assertRaises(ValueError):
            self.l.initialize(seed, loc.FRAME)
        self.l.on_status({"running": True, "fitness": .999, "pose": {"x": 123}})
        self.assertEqual(self.l.snapshot()["state"], "localizing")
        self.l.on_pose(arrow, "map", .2)
        self.assertEqual(self.l.snapshot()["state"], "ready")
        for value, expected in zip(self.l.snapshot()["pose"], seed):
            self.assertAlmostEqual(value, expected)
        self.now += 1.9
        self.assertIsNone(self.l.snapshot()["pose"])

    def test_expired_or_wrong_frame_arrow_never_calls_start(self):
        with self.assertRaises(ValueError):
            self.l.initialize([0, 0, 0], loc.FRAME)
        self.l.on_status({"running": False})
        with self.assertRaises(ValueError):
            self.l.initialize([0, 0, 0], "odom")
        self.l.initialize([0, 0, 0], loc.FRAME)
        self.now += 10
        self.l.arrow_accepted((20, 5), "map", self.publish.call_args.args[0])
        self.start.assert_not_called()
        self.assertIn("timed out", self.l.snapshot()["message"])

    def test_fitness_frame_age_and_running(self):
        for frame, age, fitness in [("map", -1, 1), ("odom", 0, 1), ("map", 3, 1), ("map", 0, .8)]:
            self.l.on_status({"running": True, "fitness": fitness})
            self.l.on_pose([1, 2, .3], frame, age)
            self.assertIsNone(self.l.snapshot()["pose"])
            with self.assertRaises(ValueError):
                self.l.initialize([1, 2, 0], loc.FRAME)

    def test_ros_topics_and_pose_echo(self):
        def initial_message():
            pose = SimpleNamespace(position=SimpleNamespace(x=0., y=0.),
                                   orientation=SimpleNamespace(x=0., y=0., z=0., w=0.))
            return SimpleNamespace(header=SimpleNamespace(), pose=SimpleNamespace(pose=pose))

        node = Mock()
        config = {"action": {"coordinate_frame": loc.FRAME, "map_from_scene_xy_yaw": [4, 5, 0]}}
        modules = {"yaml": SimpleNamespace(safe_load=lambda stream: config),
                   "geometry_msgs.msg": SimpleNamespace(PoseStamped=object, PoseWithCovarianceStamped=initial_message),
                   "std_msgs.msg": SimpleNamespace(String=str),
                   "std_srvs.srv": SimpleNamespace(Trigger=SimpleNamespace(Request=object))}
        now = node.get_clock.return_value.now.return_value
        now.to_msg.return_value = SimpleNamespace(sec=10, nanosec=0)
        now.nanoseconds = 10**10
        with patch.dict(sys.modules, modules), patch.dict(os.environ, G1_BRIDGE_CONFIG="offline.yml"), \
                patch("builtins.open", mock_open()):
            localization = loc.attach(node, loc.FRAME)
        callbacks = {args[1]: args[2] for args, _ in node.create_subscription.call_args_list}
        prefix = "/g1/live_bev/"
        status = callbacks[prefix+"status"]
        status(SimpleNamespace(data='{"running":false}'))
        localization.initialize([1, 2, .3], loc.FRAME)
        node.create_publisher.assert_called_once_with(initial_message, prefix+"initialpose_2d", 10)
        node.create_client.assert_called_once_with(modules["std_srvs.srv"].Trigger, prefix+"start")
        msg = node.create_publisher.return_value.publish.call_args.args[0]
        self.assertEqual(msg.header.frame_id, "map")
        self.assertEqual((msg.pose.pose.position.x, msg.pose.pose.position.y), (5, 7))
        measured = SimpleNamespace(header=msg.header, pose=msg.pose.pose)
        service = node.create_client.return_value.call_async
        service.return_value = Future()
        service.assert_not_called()
        callbacks[prefix+"initial_arrow"](measured)
        service.assert_called_once()
        service.return_value.set_result(SimpleNamespace(success=True))
        status(SimpleNamespace(data='{"running":true,"fitness":0.999}'))
        self.assertIsNone(localization.snapshot()["pose"])
        callbacks[prefix+"robot"](measured)
        for actual, expected in zip(localization.snapshot()["pose"], (1, 2, .3)):
            self.assertAlmostEqual(actual, expected)


class PanelTests(Handoff):
    def setUp(self):
        super().setUp()
        hello = {**base.HELLO, "motion_enabled": False, "action_available": False,
                 "livebev": {"frame": loc.FRAME, "state": "idle"}}
        self.sock = base.FakeBridgeSocket(hello)
        self.stack.enter_context(patch("socket.create_connection", return_value=self.sock))
        self.panel.token.set(base.TOKEN)
        self.panel.connect_button.invoke()
        self.until(lambda: self.panel.init_button.instate(["!disabled"]))

    def test_existing_pose_then_one_manually_approved_goal(self):
        self.sock.status.update(action_available=True, motion_enabled=True,
                                livebev={"state":"ready", "frame":loc.FRAME,
                                         "pose":[0, 0, .2], "valid_for_s":2})
        self.sock.feed(self.sock.status)
        self.until(lambda: self.panel.live_values is not None)
        self.run_v4()
        self.wait_node(1)
        self.assertEqual(float(self.panel.v4_start["yaw"].get()), .2)
        self.assertTrue(self.panel.inputs["gx"].get())
        self.panel.inputs["clearance_m"].set("0.50")
        self.panel.inputs["clearance_source"].set("offline fixture")
        self.panel.operator_ok.set(True)
        self.panel.frame_ok.set(True)
        self.until(lambda: self.panel.send_button.instate(["!disabled"]))
        self.assertEqual(self.sock.navigates(), [])
        self.panel.send_button.invoke()
        self.until(lambda: len(self.sock.navigates()) == 1)
        self.assertFalse(any(p["type"] == "livebev_initialize" for p in self.sock.sent))

    def test_one_click_then_live_autofill_review_and_loss(self):
        self.run_v4()
        self.wait_node(1)
        for key, value in zip(("x","y","yaw"), ["1","2","0.1"]):
            self.panel.v4_start[key].set(value)
        self.assertFalse(self.panel.localization_allows_goal())
        self.panel.init_button.invoke()
        self.panel.init_button.invoke()
        packets = [p for p in self.sock.sent if p["type"] == "livebev_initialize"]
        self.assertEqual(len(packets), 1)
        self.assertEqual(packets[0]["pose"], [1, 2, .1])
        self.assertEqual(packets[0]["coordinate_frame"], loc.FRAME)
        self.assertEqual(self.sock.navigates(), [])
        self.sock.status["livebev"] = {"state": "ready", "frame": loc.FRAME,
                                       "pose": [0,0,.2], "valid_for_s": 1.9}
        self.sock.feed(self.sock.status)
        self.until(lambda: self.panel.live_values is not None)
        self.assertEqual(float(self.panel.v4_start["yaw"].get()), .2)
        self.assertTrue(self.panel.inputs["gx"].get())
        self.assertEqual(self.panel.v4["pose_source"]["livebev_start_pose"]["yaw"], .2)
        self.assertIsNone(self.panel.v4["pose_source"]["operator_start_pose"])
        self.assertFalse(self.panel.operator_ok.get())
        self.assertFalse(self.panel.frame_ok.get())
        self.assertFalse(self.panel.send_button.instate(["!disabled"]))
        goal = [self.panel.inputs[k].get() for k in ("gx", "gy", "gyaw")]
        self.panel.inputs["clearance_m"].set(".45")
        self.panel.inputs["clearance_source"].set("offline measurement")
        self.panel.operator_ok.set(True)
        self.panel.frame_ok.set(True)
        self.sock.status["livebev"] = {"state":"localizing","frame":loc.FRAME}
        self.sock.feed(self.sock.status)
        self.until(lambda: self.panel.live_state == "localizing")
        self.assertIn("上次有效位姿", self.panel.live_label.get())
        self.assertEqual(float(self.panel.v4_start["x"].get()), 0.)
        self.assertFalse(self.panel.localization_allows_goal())
        self.assertTrue(self.panel.v4_map_button.instate(["disabled"]))
        for x in (.00009, .30):
            self.sock.status["livebev"] = {"state":"ready", "frame":loc.FRAME,
                                           "pose":[x,0,.2], "valid_for_s":2}
            self.sock.feed(self.sock.status)
            self.until(lambda: self.panel.live_state == "ready" and
                       abs(float(self.panel.v4_start["x"].get()) - x) <= .001)
            self.assertEqual([self.panel.inputs[k].get() for k in ("gx", "gy", "gyaw")], goal)
            self.assertEqual(self.panel.inputs["clearance_m"].get(), ".45")
            self.assertEqual(self.panel.inputs["clearance_source"].get(), "offline measurement")
            self.assertEqual(self.panel.operator_ok.get(), x < .05)
            self.assertEqual(self.panel.frame_ok.get(), x < .05)
        self.assertEqual(self.panel.v4["pose_source"]["livebev_start_pose"]["x"], 0.)
        self.panel.v4_map_button.invoke()
        self.assertEqual(self.panel.v4["pose_source"]["livebev_start_pose"]["x"], .30)
        self.assertFalse(self.panel.inputs["clearance_m"].get())
        self.assertEqual(self.sock.navigates(), [])
