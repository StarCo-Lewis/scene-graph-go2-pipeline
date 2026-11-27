"""Offline adapters and serialized Verification boundary for the v4 node loop.

Controller methods follow execution.controller_dispatch.ControllerAdapter. There
is no TCP/ROS connection. Observation is a separate callback, never a controller
status promoted to an arrival measurement. The simulator shares a symbolic world;
its observer is explicitly NOT an independent physical sensor.
"""

import copy
from dataclasses import asdict, is_dataclass
import math
import time

from ..execution.controller_dispatch import TERMINAL
from ..execution.navigation_outcome import outcome


def feedback_status(row, command_id):
    """Reuse GO's reducer when an adapter supplies a correlated GO record."""
    if not isinstance(row, dict) or row.get("command_id") != command_id:
        return "unknown"
    if "go_feedback" in row:
        go = row["go_feedback"]
        if go.get("request_id") != command_id:
            return "unknown"
        return outcome(go)["code"]
    return row.get("status", "unknown")


class SimulatedExecutor:
    mode = "simulated"
    source = "symbolic_world_executor"

    def __init__(self, start_region, faults=None):
        self.region = start_region
        self.near = []
        self.faults = dict(faults or {})
        self.calls = {}

    def prepare(self, command, binding):
        return {"command_id": command["command_id"], "status": "prepared",
                "synthetic": True}

    def submit(self, command, prepared):
        cid = command["command_id"]
        if cid in self.calls:
            raise ValueError("duplicate simulated dispatch")
        fault = self.faults.get(command["node_id"])
        status = {"fail": "failed", "unknown": "unknown"}.get(fault, "succeeded")
        self.calls[cid] = {"command_id": cid, "status": status, "synthetic": True}
        if status == "succeeded":
            if fault != "stall_at_door":
                self.region = command["expected"]["robot_region_id"]
            self.near = [] if fault == "wrong_object" else list(
                command["expected"]["near_object_ids"])
        return copy.deepcopy(self.calls[cid])

    def poll(self, command_id):
        return copy.deepcopy(self.calls[command_id])

    def cancel(self, command_id):
        return {"command_id": command_id, "status": "unknown", "stop_confirmed": False}


class SimulatedObserver:
    mode = "simulated"
    source = "symbolic_world_observer"

    def __init__(self, executor):
        self.executor = executor

    def observe(self, command):
        if self.executor.faults.get(command["node_id"]) == "no_observation":
            return None
        return {
            "observation_id": "sim:" + command["command_id"],
            "source": self.source, "synthetic": True,
            "independent_of_executor": False,
            "command_id": command["command_id"], "node_id": command["node_id"],
            "task_id": command["task_id"], "scene_sha256": command["scene_sha256"],
            "observed_at": time.time(),
            "robot_region_id": self.executor.region,
            "near_object_ids": list(self.executor.near),
        }


class ReplayExecutor:
    """Replay recorded controller feedback; does not send a command anywhere."""
    mode = "replay"
    source = "replayed_controller"

    def __init__(self, records):
        self.records = copy.deepcopy(records)
        self.seen = set()

    def prepare(self, command, binding):
        return {"command_id": command["command_id"], "status": "prepared"}

    def submit(self, command, prepared):
        cid = command["command_id"]
        if cid in self.seen:
            raise ValueError("duplicate replay dispatch")
        self.seen.add(cid)
        return copy.deepcopy(self.records[command["node_id"]])

    def poll(self, command_id):
        return None

    def cancel(self, command_id):
        return {"command_id": command_id, "status": "unknown", "stop_confirmed": False}


class ReplayObserver:
    """Read separately supplied observation records without synthesizing results."""
    mode = "replay"
    source = "replay_observation_file"

    def __init__(self, records):
        self.records = copy.deepcopy(records)

    def observe(self, command):
        return copy.deepcopy(self.records.get(command["node_id"]))


def observation_problem(observation, command, receipt, executor_source, simulated=False):
    if not isinstance(observation, dict):
        return "post_action_observation_missing"
    for key in ("command_id", "node_id", "task_id", "scene_sha256"):
        if observation.get(key) != command[key]:
            return "observation_identity_mismatch:" + key
    if not observation.get("observation_id") or not observation.get("source"):
        return "observation_provenance_missing"
    if observation["source"] == executor_source:
        return "controller_feedback_is_not_independent_observation"
    if not simulated and observation.get("independent_of_executor") is not True:
        return "independent_observation_not_attested"
    observed = observation.get("observed_at")
    # Replay retains its original action times. It must not silently replace them
    # with replay wall time; the executor's correlated record supplies the bounds.
    start, end = receipt["action_started_at"], receipt["action_finished_at"]
    if (any(type(v) not in (int, float) or not math.isfinite(v)
            for v in (start, end, observed)) or not start <= end <= observed
            or not observed <= end + 300):
        return "observation_not_after_corresponding_action_or_too_old"
    if not isinstance(observation.get("robot_region_id"), str):
        return "observed_region_missing"
    near = observation.get("near_object_ids")
    if not isinstance(near, list) or any(type(i) is not int for i in near):
        return "observed_near_object_ids_missing"
    return None


class ArrivalVerifier:
    """Serialized primitive_vla Verification shape; not a Li containment judge."""
    source = "navigation_observation_verifier_v4"

    def verify(self, command, receipt, observation, evidence):
        expected = command["expected"]
        arrived = observation["robot_region_id"] == expected["robot_region_id"]
        arrived = arrived and set(expected["near_object_ids"]) <= set(
            observation["near_object_ids"])
        return {"payload": {"physical_arrival_independently_verified": False},
                "verification": {
                    "subject": command["node_id"],
                    "conclusion": "success" if arrived else "failure",
                    "reason": "post-action region/object observation "
                              + ("matches" if arrived else "does not match"),
                    "evidence": [copy.deepcopy(evidence)],
                    "related_call_id": command["command_id"],
                    "failure_type": None if arrived else "effect",
                }}


def verify_result(command, receipt, observation, evidence, executor, observer, verifier):
    """Fail closed on bad identity, missing evidence, or an uncorrelated verifier.

    Accepts a native dataclass ToolResult or its faithful dictionary serialization.
    Evidence must refer to the exact persisted observation blob (including SHA).
    This is a local boundary adapter, not a running common-framework Agent.
    """
    base = {"subject": command["node_id"], "related_call_id": command["command_id"],
            "conclusion": "uncertain", "evidence": [evidence],
            "reason": "", "failure_type": "uncertain"}
    status = receipt["status"]
    if status in TERMINAL - {"succeeded", "unknown"}:
        return {**base, "conclusion": "failure", "reason": "controller_" + status}
    if status != "succeeded":
        return {**base, "reason": "controller_terminal_success_not_observed"}
    synthetic = executor.mode == observer.mode == "simulated"
    problem = observation_problem(
        observation, command, receipt, executor.source, simulated=synthetic)
    if problem:
        return {**base, "reason": problem}
    raw = verifier.verify(copy.deepcopy(command), copy.deepcopy(receipt),
                          copy.deepcopy(observation), copy.deepcopy(evidence))
    if is_dataclass(raw):
        raw = asdict(raw)
    result = raw.get("verification") if isinstance(raw, dict) else None
    if not isinstance(result, dict):
        return {**base, "reason": "verification_contract_missing"}
    if (result.get("subject") != command["node_id"]
            or result.get("related_call_id") != command["command_id"]
            or result.get("conclusion") not in ("success", "failure", "uncertain")
            or not isinstance(result.get("reason"), str) or not result["reason"].strip()
            or not any(isinstance(ref, dict) and
                       all(ref.get(key) == evidence[key]
                           for key in ("uri", "media_type", "metadata"))
                       for ref in (result.get("evidence") or []))):
        return {**base, "reason": "verification_identity_or_evidence_mismatch"}
    # Even an injected verifier cannot call a door approach a passage. It can
    # weaken success to uncertain/failure, never override mismatching observations.
    minimum = ArrivalVerifier().verify(command, receipt, observation, evidence)["verification"]
    if result["conclusion"] == "success" and minimum["conclusion"] != "success":
        return {**base, "conclusion": "failure", "reason": "observed_goal_not_met"}
    return {**result, "synthetic": synthetic, "physical_verification_claimed": False}
