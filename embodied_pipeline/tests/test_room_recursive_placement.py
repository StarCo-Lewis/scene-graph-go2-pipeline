"""Optional cross-repository rehearsal with the original 619 verifier and journal."""

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from embodied_pipeline.room_recursive import node_adapters_v4, node_loop_v4, segment_planner_v3
from embodied_pipeline.tests.test_room_recursive_segments_v3_offline import LIBRARY, scene


class VisitBoundaryTests(unittest.TestCase):
    def exercise(self, target=10, faults=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "v4"
        self.check = Mock(side_effect=ValueError("missing native observation"))
        executor = node_adapters_v4.SimulatedExecutor("region_a", faults)
        return node_loop_v4.run_task({"record_id": "local", "visits": ["red marker", "blue marker"]},
            scene(), segment_planner_v3.LocalBackend(), LIBRARY, "region_a", self.root, executor,
            node_adapters_v4.SimulatedObserver(executor),
            placement_bindings={"visit_001": {"target_object_id": target}}, verify_placement=self.check)

    def test_wrong_navigation_target_prevents_dispatch(self):
        result = self.exercise(target=12)
        self.assertEqual(result["stop"]["stop_reason"], "placement_visit_target_mismatch")
        self.check.assert_not_called()
        self.assertFalse((self.root / "nodes").exists())

    def test_failed_arrival_skips_placement(self):
        result = self.exercise(faults={"node_001": "wrong_object"})
        self.assertEqual(result["stop"]["stage"], "verification")
        self.check.assert_not_called()

    def test_missing_native_observation_retains_arrival(self):
        result = self.exercise()
        self.check.assert_called_once()
        self.assertEqual(result["stop"]["stop_reason"], "uncertain")
        self.assertEqual(result["execution_report"]["placement_checks"][0]["conclusion"], "uncertain")
        memory = json.loads((self.root / "task_memory.json").read_text(encoding="utf-8"))
        self.assertEqual(memory["completed_nodes"], ["node_001"])
        self.assertEqual(memory["completed_visits"], [])
        self.assertFalse((self.root / "visit_002_binding.json").exists())


@unittest.skipUnless(os.environ.get("HUMANOIDAGENT_619_ROOT"), "requires the 619 framework checkout")
class NativePlacementTests(unittest.TestCase):
    def run_case(self, outcome, expected):
        demo = Path(__file__).resolve().parents[2] / "examples/room_recursive/native_619_demo.py"
        spec = importlib.util.spec_from_file_location("native_619_demo", demo)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            doc = asyncio.run(module.rehearse(os.environ["HUMANOIDAGENT_619_ROOT"], out, outcome))
            state = json.loads((out / "v4/task_memory.json").read_text(encoding="utf-8"))
            check, = state["placement_checks"]
            result = check["result"]
            self.assertEqual(result["conclusion"], expected, result)
            receipt = result["native_receipt"]
            self.assertTrue(receipt["synthetic"])
            journal = out / "native_memory/journal"
            for key in ("execution_record_id", "original_observation_id", "verification_record_id"):
                self.assertTrue((journal / (receipt[key]+".json")).is_file(), key)
            self.assertNotEqual(result["placement_call_id"], check["arrival_command_id"])
            if expected == "success":
                self.assertIsNone(doc["stop"])
                self.assertEqual(len(state["completed_visits"]), 2)
                self.assertNotEqual(receipt["scene_before"], receipt["scene_after"])
            else:
                self.assertEqual(doc["stop"]["stage"], "placement_verification")
                self.assertEqual(state["current_room"], "lab")
                self.assertEqual(state["completed_visits"], [])
                self.assertEqual(receipt["scene_before"], receipt["scene_after"])
                self.assertFalse((out / "v4/visit_002_binding.json").exists())

    def test_native_success_continues(self):
        self.run_case("inside", "success")

    def test_native_failure_keeps_confirmed_arrival(self):
        self.run_case("outside", "failure")

    def test_missing_item_pose_stops(self):
        self.run_case("missing", "uncertain")
