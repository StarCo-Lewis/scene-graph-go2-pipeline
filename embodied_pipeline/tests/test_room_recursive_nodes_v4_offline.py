"""No-network regression tests for the node loop, using synthetic scene fixtures."""

import contextlib
import copy
import hashlib
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import tempfile
import unittest
import uuid
from unittest.mock import patch

from embodied_pipeline.room_recursive import node_loop_v4 as loop
from embodied_pipeline.room_recursive import node_adapters_v4 as adapters
from embodied_pipeline.room_recursive import segment_planner_v3 as v3
from embodied_pipeline.room_recursive import segment_model_backend_v3 as model
from embodied_pipeline.tests.test_room_recursive_segments_v3_offline import (
    scene, LIBRARY, via, FakeChat)
from tools import room_recursive_nodes_v4 as cli

_GUARDS = []


def forbidden(*args, **kwargs):
    raise AssertionError("network forbidden")


def setUpModule():
    for name in ("urllib.request.urlopen", "socket.socket.connect", "socket.create_connection"):
        guard = patch(name, forbidden)
        guard.start()
        _GUARDS.append(guard)


def tearDownModule():
    while _GUARDS:
        _GUARDS.pop().stop()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class NodeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "run"
        self.source = scene()

    def run_task(self, visits=None, faults=None, intents=None, backend=None,
                 executor=None, observer=None, verifier=None, root=None):
        executor = executor or adapters.SimulatedExecutor("region_a", faults)
        observer = observer or adapters.SimulatedObserver(executor)
        self.executor = executor
        return loop.run_task(
            {"record_id": "node_test", "visits": visits or ["blue marker"],
             "local_intents": intents}, self.source, backend or v3.LocalBackend(),
            LIBRARY, "region_a", root or self.root, executor, observer, verifier)

    def memory(self):
        return read(self.root / "task_memory.json")

    def test_cross_room_success_and_portal_destination(self):
        doc = self.run_task()
        self.assertIsNone(doc["stop"], doc["stop"])
        self.assertEqual(len(doc["execution_report"]["verified_nodes"]), 4)
        self.assertEqual(self.memory()["current_room"], "region_c")
        first = read(self.root / "nodes/node_001/engineering_plan.json")["command"]
        self.assertEqual(first["expected"]["robot_region_id"], "region_hall")
        self.assertEqual(first["steps"][0]["skill_id"], "navigate_to_location")
        self.assertFalse(doc["physical_arrival_verified"])
        self.assertIsNone(doc["plan"])
        self.assertFalse(doc["usable_as_plan"])
        self.assertFalse(doc["execution_report"]["dispatchable"])

    def test_same_room_has_one_action_not_combined(self):
        doc = self.run_task(["red marker"])
        self.assertIsNone(doc["stop"])
        self.assertEqual(len(self.executor.calls), 1)
        self.assertEqual(len(self.memory()["completed_visits"]), 1)

    def test_via_in_same_room_is_its_own_boundary(self):
        doc = self.run_task(["red marker"],
                            intents=[via("visit_001", "region_a", "lamp", 20)])
        self.assertIsNone(doc["stop"], doc["stop"])
        self.assertEqual(len(self.executor.calls), 2)
        first = read(self.root / "nodes/node_001/engineering_plan.json")["command"]
        second = read(self.root / "nodes/node_002/engineering_plan.json")["command"]
        self.assertEqual(first["segment"]["kind"], "local_stop")
        self.assertEqual(first["expected"]["near_object_ids"], [20])
        self.assertEqual(second["expected"]["near_object_ids"], [10])

    def test_transit_via_before_exit_not_preplanned_with_exit(self):
        doc = self.run_task(intents=[via("visit_001", "region_hall", "chair")])
        self.assertIsNone(doc["stop"], doc["stop"])
        commands = [read(p)["command"] for p in sorted(
            (self.root / "nodes").glob("*/engineering_plan.json"))]
        self.assertEqual([c["segment"]["kind"] for c in commands],
                         ["exit", "local_stop", "exit", "exit", "terminal"])

    def test_plan_before_dispatch_verdict_before_memory_before_next_plan(self):
        root, case = self.root, self
        class Backend(v3.LocalBackend):
            def decompose(self, segment, room):
                number = int(segment["segment_id"].split("_")[1])
                memory = read(root / "task_memory.json")
                case.assertEqual(len(memory["completed_nodes"]), number - 1)
                case.assertEqual(len(memory["attempts"]), number - 1)
                if number > 1:
                    prev = "node_%03d" % (number - 1)
                    case.assertEqual(read(root / "nodes" / prev / "verdict.json")[
                        "conclusion"], "success")
                return super().decompose(segment, room)
        class Executor(adapters.SimulatedExecutor):
            def submit(self, command, prepared):
                case.assertTrue((root / "nodes" / command["node_id"]
                                 / "engineering_plan.json").is_file())
                return super().submit(command, prepared)
        class Verifier(adapters.ArrivalVerifier):
            def verify(self, command, receipt, observation, evidence):
                number = int(command["node_id"].split("_")[1])
                case.assertFalse((root / "nodes" / ("node_%03d" % (number + 1))).exists())
                case.assertEqual(len(read(root / "task_memory.json")["completed_nodes"]),
                                 number - 1)
                return super().verify(command, receipt, observation, evidence)
        doc = self.run_task(backend=Backend(), executor=Executor("region_a"),
                            verifier=Verifier())
        self.assertIsNone(doc["stop"], doc["stop"])
        events = [json.loads(line)["event"] for line in
                  (root / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events, ["planning_node", "node_plan_written",
                                  "verdict_written", "memory_committed"] * 4)

    def test_failure_stops_and_does_not_commit_failed_node(self):
        doc = self.run_task(faults={"node_002": "fail"})
        self.assertIsNone(doc["plan"])
        self.assertEqual(doc["stop"]["stop_reason"], "failure")
        self.assertEqual(self.memory()["completed_nodes"], ["node_001"])
        self.assertEqual(self.memory()["current_room"], "region_hall")
        self.assertEqual(self.memory()["completed_visits"], [])
        self.assertFalse((self.root / "nodes/node_003").exists())
        self.assertEqual(len(self.executor.calls), 2)

    def test_unknown_records_attempt_without_advancing_or_retrying(self):
        doc = self.run_task(faults={"node_001": "unknown"})
        self.assertEqual(doc["stop"]["stop_reason"], "uncertain")
        self.assertEqual(self.memory()["completed_nodes"], [])
        journal = json.loads((self.root / "memory_log.jsonl").read_text())
        self.assertEqual(journal["commit_kind"], "attempt_only")
        self.assertEqual(len(self.memory()["attempts"]), 1)
        self.assertEqual(self.memory()["attempts"][0]["result"]["conclusion"], "uncertain")
        self.assertEqual(len(self.executor.calls), 1)

    def test_door_approach_is_not_passage(self):
        doc = self.run_task(faults={"node_001": "stall_at_door"})
        self.assertEqual(doc["stop"]["stop_reason"], "failure")
        self.assertEqual(self.memory()["current_room"], "region_a")

    def test_wrong_object_does_not_complete(self):
        doc = self.run_task(["red marker"], faults={"node_001": "wrong_object"})
        self.assertEqual(doc["stop"]["stop_reason"], "failure")
        self.assertEqual(self.memory()["completed_visits"], [])

    def test_missing_observation_is_uncertain(self):
        doc = self.run_task(faults={"node_001": "no_observation"})
        self.assertEqual(doc["stop"]["stop_reason"], "uncertain")
        self.assertEqual(self.memory()["current_room"], "region_a")

    def test_ambiguous_local_stop_has_failure_json_no_dispatch(self):
        doc = self.run_task(intents=[via("visit_001", "region_hall", "plant")])
        self.assertEqual(doc["stop"]["stop_reason"], "ambiguous")
        self.assertEqual(len(self.executor.calls), 1)
        partial = read(self.root / "nodes/node_002/engineering_plan.json")
        self.assertIsNone(partial["plan"])

    def test_ambiguous_global_target_stops_without_execution(self):
        doc = self.run_task(["lamp"])
        self.assertIsNone(doc["plan"])
        self.assertEqual(len(self.executor.calls), 0)
        self.assertEqual(self.memory()["attempts"], [])

    def test_revisit_identity_reused_but_nodes_run_again(self):
        seen = []
        class Backend(v3.LocalBackend):
            def bind_target(self, request):
                seen.append(copy.deepcopy(request))
                return super().bind_target(request)
        doc = self.run_task(["red marker", "blue marker", "red marker"], backend=Backend())
        self.assertIsNone(doc["stop"], doc["stop"])
        self.assertEqual(seen[2]["same_task_prior_binding"]["object_id"], 10)
        self.assertEqual([v["object_id"] for v in self.memory()["completed_visits"]],
                         [10, 11, 10])
        self.assertEqual(len(self.executor.calls), 9)
        attempts = self.memory()["attempts"]
        self.assertEqual(len(attempts), 9)
        terminals = [a for a in attempts if a["segment_kind"] == "terminal"]
        self.assertEqual([a["target"]["locked_target_id"] for a in terminals], [10, 11, 10])
        self.assertEqual(len({a["command_id"] for a in attempts}), 9)
        self.assertNotEqual(terminals[0]["visit_event_id"], terminals[2]["visit_event_id"])

    def test_injected_revisit_drift_is_rejected(self):
        class Backend(v3.LocalBackend):
            def bind_target(self, request):
                result = super().bind_target(request)
                if request["visit"]["is_revisit"]:
                    result.update(object_id=11, region_id="region_c")
                return result
        doc = self.run_task(["red marker", "red marker"], backend=Backend())
        self.assertEqual(doc["stop"]["stop_reason"], "revisit_referent_drift")
        self.assertEqual(len(self.executor.calls), 1)

    def test_new_directory_cannot_bypass_dispatch_identity_claim(self):
        self.run_task(["red marker"])
        doc = self.run_task(["red marker"], root=self.base / "run_again")
        self.assertEqual(doc["stop"]["stop_reason"], "duplicate_dispatch_claim")
        self.assertEqual(len(self.executor.calls), 0)
        self.assertIsNone(doc["plan"])
        self.assertEqual(read(self.base / "run_again/task_memory.json")["attempts"], [])

    def test_existing_run_directory_refused(self):
        self.run_task(["red marker"])
        original = (self.root / "engineering_plan.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_task(["red marker"])
        self.assertEqual((self.root / "engineering_plan.json").read_bytes(), original)

    def test_dispatch_exception_is_unknown_and_claim_not_released(self):
        class Executor(adapters.SimulatedExecutor):
            def submit(self, command, prepared):
                raise RuntimeError("lost acknowledgement")
        doc = self.run_task(executor=Executor("region_a"))
        self.assertEqual(doc["stop"]["stop_reason"], "uncertain")
        self.assertEqual(len(list((self.base / ".node_v4_dispatch_claims").glob("*.json"))), 1)
        attempt = self.memory()["attempts"][0]
        self.assertTrue(attempt["feedback"]["submit_invoked"])
        self.assertIn("lost acknowledgement", attempt["feedback"]["error"])
        self.assertFalse(attempt["confirmed_state_advanced"])

    def test_attempt_only_commit_when_verifier_returns_uncertain(self):
        class Verifier(adapters.ArrivalVerifier):
            def verify(self, *args):
                result = super().verify(*args)
                result["verification"]["conclusion"] = "uncertain"
                return result
        doc = self.run_task(verifier=Verifier())
        self.assertEqual(doc["stop"]["stop_reason"], "uncertain")
        self.assertEqual(self.memory()["completed_nodes"], [])
        self.assertEqual(len(self.memory()["attempts"]), 1)

    def test_every_failure_verdict_records_one_attempt_and_preserves_confirmed_state(self):
        for fault in ("fail", "unknown", "no_observation", "stall_at_door", "wrong_object"):
            with self.subTest(fault=fault):
                root = self.base / fault / "run"
                doc = self.run_task(["red marker"] if fault == "wrong_object" else None,
                                    faults={"node_001": fault}, root=root)
                state = read(root / "task_memory.json")
                self.assertEqual(state["current_room"], "region_a")
                for key in ("completed_nodes", "completed_visits", "completed_intents",
                            "verification_records"):
                    self.assertEqual(state[key], [])
                for key in ("referents", "local_memory"):
                    self.assertEqual(state[key], {})
                self.assertEqual(len(state["attempts"]), 1)
                attempt = state["attempts"][0]
                self.assertEqual(attempt["attempt_index"], 1)
                self.assertFalse(attempt["confirmed_state_advanced"])
                self.assertIsNone(attempt["held_object_ids"])
                self.assertEqual(attempt["result"]["conclusion"], doc["stop"]["stop_reason"])
                self.assertEqual(doc["partial_evidence"]["recorded_attempts"], 1)
                self.assertFalse((root / "nodes/node_002").exists())
                if fault == "no_observation":
                    self.assertIsNone(attempt["observed_position"]["robot_region_id"])
                    self.assertIsNone(attempt["observed_position"]["near_object_ids"])
                    self.assertEqual(attempt["observed_position"]["status"],
                                     "unknown_no_observation")

    def test_success_attempts_and_confirmed_state_share_commits_with_real_evidence_hashes(self):
        doc = self.run_task(intents=[via("visit_001", "region_hall", "chair")])
        self.assertIsNone(doc["stop"], doc["stop"])
        state = self.memory()
        attempts = state["attempts"]
        self.assertEqual([a["attempt_index"] for a in attempts], list(range(1, 6)))
        self.assertEqual([a["node_id"] for a in attempts], state["completed_nodes"])
        self.assertEqual(attempts[1]["segment_kind"], "local_stop")
        for attempt in attempts:
            self.assertTrue(attempt["confirmed_state_advanced"])
            self.assertEqual(len(attempt["skills"]), 1)
            self.assertEqual(attempt["feedback"]["status"], "succeeded")
            self.assertFalse(attempt["observed_position"]["independent_of_executor"])
            for ref in attempt["evidence_refs"]:
                self.assertIsNone(ref["read_error"])
                self.assertEqual(ref["sha256"], hashlib.sha256(
                    (self.root / ref["path"]).read_bytes()).hexdigest())
        journal = [json.loads(line) for line in
                   (self.root / "memory_log.jsonl").read_text().splitlines()]
        for i, row in enumerate(journal, 1):
            self.assertEqual(row["commit_kind"], "verified_success")
            self.assertEqual(len(row["state"]["attempts"]), i)
            self.assertEqual(len(row["state"]["completed_nodes"]), i)

    def test_preparation_failure_is_not_a_dispatched_attempt(self):
        class Executor(adapters.SimulatedExecutor):
            def prepare(self, command, binding):
                raise ValueError("preflight refused")
        doc = self.run_task(executor=Executor("region_a"))
        self.assertEqual(doc["stop"]["stop_reason"], "not_submitted")
        self.assertEqual(self.memory()["attempts"], [])
        self.assertFalse((self.root / "memory_log.jsonl").exists())
        self.assertFalse((self.root / "nodes/node_001/observation.json").exists())
        self.assertEqual(len(self.executor.calls), 0)
        self.assertEqual(len(list((self.base / ".node_v4_dispatch_claims").glob("*.json"))), 1)

    def test_observer_exception_is_recorded_before_stopping(self):
        class Observer:
            mode = "simulated"
            source = "broken_observer"
            def observe(self, command):
                raise RuntimeError("no sensor response")
        doc = self.run_task(observer=Observer())
        attempt = self.memory()["attempts"][0]
        self.assertEqual(doc["stop"]["stop_reason"], "uncertain")
        self.assertIn("no sensor response", attempt["result"]["reason"])
        self.assertIsNone(attempt["observed_position"]["robot_region_id"])
        missing = next(r for r in attempt["evidence_refs"]
                       if r["path"].endswith("observation.json"))
        self.assertIsNone(missing["sha256"])

    def test_post_submit_receipt_write_failure_still_records_uncertain_attempt(self):
        original = loop.write_new
        def write(path, value):
            if Path(path).name == "dispatch_record.json":
                raise OSError("receipt disk error")
            return original(path, value)
        with patch.object(loop, "write_new", side_effect=write):
            doc = self.run_task()
        self.assertEqual(doc["stop"]["stop_reason"], "uncertain")
        self.assertEqual(len(self.memory()["attempts"]), 1)
        self.assertIn("receipt disk error",
                      self.memory()["attempts"][0]["feedback"]["persistence_error"])
        self.assertEqual(self.memory()["completed_nodes"], [])
        self.assertEqual(len(self.executor.calls), 1)

    def test_verdict_write_failure_still_records_uncertain_attempt(self):
        original = loop.write_new
        def write(path, value):
            if Path(path).name == "verdict.json":
                raise OSError("verdict disk error")
            return original(path, value)
        with patch.object(loop, "write_new", side_effect=write):
            doc = self.run_task()
        self.assertEqual(doc["stop"]["stop_reason"], "uncertain")
        self.assertEqual(len(self.memory()["attempts"]), 1)
        self.assertEqual(self.memory()["completed_nodes"], [])
        self.assertIn("verdict_persistence_failed",
                      self.memory()["attempts"][0]["result"]["reason"])

    def test_failure_after_success_only_appends_attempt_to_confirmed_state(self):
        self.run_task(faults={"node_002": "fail"})
        rows = [json.loads(line) for line in
                (self.root / "memory_log.jsonl").read_text().splitlines()]
        self.assertEqual([r["commit_kind"] for r in rows],
                         ["verified_success", "attempt_only"])
        before, after = [copy.deepcopy(r["state"]) for r in rows]
        self.assertEqual(len(before.pop("attempts")), 1)
        self.assertEqual(len(after.pop("attempts")), 2)
        self.assertEqual(before, after)

    def test_verifier_call_binding_and_evidence_enforced(self):
        class Verifier(adapters.ArrivalVerifier):
            def verify(self, *args):
                result = super().verify(*args)
                result["verification"]["related_call_id"] = "old-call"
                return result
        doc = self.run_task(verifier=Verifier())
        self.assertEqual(doc["stop"]["detail"]["reason"],
                         "verification_identity_or_evidence_mismatch")

    def test_native_dataclass_result_boundary(self):
        @dataclass
        class NativeResourceRef:
            uri: str
            media_type: str
            description: str
            metadata: dict
            id: str = field(default_factory=lambda: str(uuid.uuid4()))
        @dataclass
        class NativeVerification:
            subject: str
            conclusion: str
            reason: str
            evidence: tuple
            related_call_id: str
            failure_type: str = None
        @dataclass
        class SerializedNativeResult:
            verification: NativeVerification
            payload: dict = field(default_factory=dict)
            resource_refs: tuple = ()
        class Verifier(adapters.ArrivalVerifier):
            def verify(self, *args):
                result = super().verify(*args)["verification"]
                result["evidence"] = tuple(NativeResourceRef(**ref)
                                           for ref in result["evidence"])
                return SerializedNativeResult(NativeVerification(**result))
        doc = self.run_task(["red marker"], verifier=Verifier())
        self.assertIsNone(doc["stop"], doc["stop"])

    def test_model_revisit_saves_global_request_but_runs_every_local_stage(self):
        chat = FakeChat()
        backend = model.ModelBackend(self.root, sender=chat)
        doc = self.run_task(["red marker", "red marker"], backend=backend)
        self.assertIsNone(doc["stop"], doc["stop"])
        self.assertEqual(chat.stages, ["bind_target"] + [
            "decompose", "bind_local_roles", "match_skills"] * 2)
        self.assertEqual(len(self.executor.calls), 2)
        self.assertEqual(doc["backend"]["transport"], "injected_test_sender")

    def test_nan_replay_time_stops_as_uncertain_not_json_write_failure(self):
        executor = adapters.ReplayExecutor({"node_001": {
            "command_id": "node_test:node_001", "status": "succeeded",
            "action_started_at": float("nan"), "action_finished_at": 20}})
        doc = self.run_task(["red marker"], executor=executor,
                            observer=adapters.ReplayObserver({}))
        self.assertEqual(doc["stop"]["stop_reason"], "uncertain")
        self.assertEqual(self.memory()["completed_nodes"], [])
        self.assertEqual(read(self.root / "nodes/node_001/dispatch_record.json")["status"],
                         "unknown")

    def test_tampered_observation_blob_cannot_commit_memory(self):
        root = self.root
        class Verifier(adapters.ArrivalVerifier):
            def verify(self, *args):
                result = super().verify(*args)
                (root / "nodes/node_001/observation.json").write_text("{}")
                return result
        doc = self.run_task(["red marker"], verifier=Verifier())
        self.assertEqual(doc["stop"]["stop_reason"], "uncertain")
        self.assertEqual(self.memory()["completed_nodes"], [])

    def test_memory_snapshot_failure_blocks_following_planning(self):
        with patch.object(loop.os, "replace", side_effect=OSError("disk unavailable")):
            doc = self.run_task()
        self.assertEqual(doc["stop"]["stop_reason"], "OSError")
        self.assertEqual(len(self.executor.calls), 1)
        self.assertFalse((self.root / "nodes/node_002").exists())
        self.assertEqual(self.memory()["completed_nodes"], [])
        # Journal is the durable commit authority, snapshot may lag on disk failure.
        committed = json.loads((self.root / "memory_log.jsonl").read_text())
        self.assertEqual(committed["state"]["completed_nodes"], ["node_001"])
        self.assertEqual(len(committed["state"]["attempts"]), 1)

    def test_attempt_only_snapshot_failure_preserves_journal_without_advancing(self):
        with patch.object(loop.os, "replace", side_effect=OSError("disk unavailable")):
            doc = self.run_task(faults={"node_001": "unknown"})
        self.assertEqual(doc["stop"]["stop_reason"], "OSError")
        self.assertEqual(self.memory()["attempts"], [])
        journal = json.loads((self.root / "memory_log.jsonl").read_text())
        self.assertEqual(journal["commit_kind"], "attempt_only")
        self.assertEqual(len(journal["state"]["attempts"]), 1)
        self.assertEqual(journal["state"]["completed_nodes"], [])
        self.assertEqual(journal["state"]["current_room"], "region_a")
        self.assertFalse((self.root / "nodes/node_002").exists())
        self.assertEqual(doc["partial_evidence"]["recorded_attempts"], 0)

    def test_non_json_observation_keeps_uncertain_attempt_with_diagnostic(self):
        class Observer(adapters.SimulatedObserver):
            def observe(self, command):
                result = super().observe(command)
                result["observed_at"] = float("nan")
                return result
        executor = adapters.SimulatedExecutor("region_a")
        doc = self.run_task(executor=executor, observer=Observer(executor))
        self.assertEqual(doc["stop"]["stop_reason"], "uncertain")
        attempt = self.memory()["attempts"][0]
        self.assertIsNone(attempt["observed_position"]["robot_region_id"])
        self.assertIsNotNone(attempt["observed_position"]["diagnostic_repr"])
        self.assertEqual(self.memory()["completed_nodes"], [])

    def test_replay_separate_observation_success(self):
        command_id = "node_test:node_001"
        executor = adapters.ReplayExecutor({"node_001": {
            "command_id": command_id, "status": "succeeded",
            "action_started_at": 10, "action_finished_at": 20}})
        observation = {"observation_id": "external-observation-1", "source": "separate_fixture",
                       "synthetic": True, "independent_of_executor": True,
                       "task_id": "node_test", "node_id": "node_001",
                       "command_id": command_id, "scene_sha256": v3.sha256_json(self.source),
                       "observed_at": 21, "robot_region_id": "region_a", "near_object_ids": [10]}
        doc = self.run_task(["red marker"], executor=executor,
                            observer=adapters.ReplayObserver({"node_001": observation}))
        self.assertIsNone(doc["stop"], doc["stop"])
        self.assertEqual(read(self.root / "nodes/node_001/observation.json"), observation)
        self.assertFalse(doc["physical_arrival_verified"])

    def test_stale_wrong_call_or_missing_independence_observation_is_uncertain(self):
        for key, value in [("command_id", "previous"), ("observed_at", 0),
                           ("independent_of_executor", False)]:
            with self.subTest(key=key):
                executor = adapters.ReplayExecutor({"node_001": {
                    "command_id": "node_test:node_001", "status": "succeeded",
                    "action_started_at": 10, "action_finished_at": 20}})
                obs = {"observation_id": "x", "source": "separate_fixture",
                       "independent_of_executor": True, "task_id": "node_test",
                       "node_id": "node_001", "command_id": "node_test:node_001",
                       "scene_sha256": v3.sha256_json(self.source),
                       "observed_at": 21, "robot_region_id": "region_a", "near_object_ids": [10]}
                obs[key] = value
                # Distinct claim store per subtest, without removing any prior claim.
                root = self.base / key / "run"
                doc = self.run_task(["red marker"], executor=executor, root=root,
                                    observer=adapters.ReplayObserver({"node_001": obs}))
                self.assertEqual(doc["stop"]["stop_reason"], "uncertain")

    def test_goal_mismatch_cannot_be_overridden_by_plugin_success(self):
        class Verifier(adapters.ArrivalVerifier):
            def verify(self, *args):
                result = super().verify(*args)
                result["verification"]["conclusion"] = "success"
                return result
        doc = self.run_task(faults={"node_001": "stall_at_door"}, verifier=Verifier())
        self.assertEqual(doc["stop"]["stop_reason"], "failure")

    def test_cli_success_stop_and_no_overwrite(self):
        source_dir = self.base / "scene"
        source_dir.mkdir()
        for name, value in [("scene_graph.json", self.source["nodes"]),
                            ("scene_graph_edges.json", self.source["edges"]),
                            ("overlay.json", self.source["overlay"]), ("skills.json", LIBRARY)]:
            loop.write_new(source_dir / name, value)
        args = ["--scene-dir", str(source_dir), "--overlay", str(source_dir / "overlay.json"),
                "--skill-library", str(source_dir / "skills.json"), "--visit", "red marker",
                "--start-region", "region_a", "--out-dir", str(self.root),
                "--via", "visit_001@region_a=lamp#20", "--record-id", "cli-test"]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(args), 0)
            self.assertEqual(cli.main(args), 2)
            args[args.index(str(self.root))] = str(self.base / "failure")
            args[args.index("cli-test")] = "cli-fault"
            self.assertEqual(cli.main(args + ["--sim-fault", "node_001=unknown"]), 3)
        self.assertIsNone(read(self.base / "failure/engineering_plan.json")["plan"])

    def test_cli_default_simulation_uses_distinct_session_ids(self):
        source_dir = self.base / "scene"
        source_dir.mkdir()
        for name, value in [("scene_graph.json", self.source["nodes"]),
                            ("scene_graph_edges.json", self.source["edges"]),
                            ("overlay.json", self.source["overlay"]), ("skills.json", LIBRARY)]:
            loop.write_new(source_dir / name, value)
        common = ["--scene-dir", str(source_dir), "--overlay", str(source_dir / "overlay.json"),
                  "--skill-library", str(source_dir / "skills.json"), "--visit", "red marker",
                  "--start-region", "region_a"]
        for name in ("first", "second"):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(common + ["--out-dir", str(self.base / name)]), 0)
        first = read(self.base / "first/engineering_plan.json")
        second = read(self.base / "second/engineering_plan.json")
        self.assertNotEqual(first["record_id"], second["record_id"])
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(common + ["--out-dir", str(self.base / "replay"),
                                                "--executor", "replay:missing.json"]), 2)
        self.assertFalse((self.base / "replay").exists())

    def test_network_guard(self):
        import urllib.request
        with self.assertRaisesRegex(AssertionError, "network forbidden"):
            urllib.request.urlopen("https://example.invalid")


if __name__ == "__main__":
    unittest.main()
