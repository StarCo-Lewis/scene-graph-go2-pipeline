"""Durable single-node UI rendezvous. No socket/ROS/model calls in this module.

prepare waits for the existing navigation panel's human approval; submit waits
for its correlated terminal event. Observation is a separate, unfilled form.
All messages bind the command and immutable node JSON; files are never reused.
"""
import copy
import os
from pathlib import Path
import time
import uuid

from . import field_backend as files
from ..room_recursive import segment_planner_v3 as planner


def publish(path, value):
    """Complete-file publication across native/WSL processes, exclusive destination."""
    path = Path(path)
    temporary = path.with_name(path.name + ".pending")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        import json
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    # Windows rename refuses overwrite, but POSIX rename does not.
    # Single writer per message; a durable exclusive claim also protects POSIX.
    with path.with_name(path.name + ".claim").open("x"):
        pass
    os.rename(temporary, path)


def channel(folder, command):
    return Path(folder) / "v4/nodes" / command["node_id"]


def bound(command, **fields):
    return {k: command[k] for k in ("command_id", "task_id", "node_id", "scene_sha256")} | fields


def dispatch_error(exc):
    """Identify the failing dispatch check without saving stack locals or packets."""
    trace = exc.__traceback__
    while trace.tb_next is not None:
        trace = trace.tb_next
    code = trace.tb_frame.f_code
    detail = {"error": type(exc).__name__, "error_at": f"{Path(code.co_filename).name}:{trace.tb_lineno}",
              "error_function": code.co_name}
    if isinstance(exc, ValueError) and trace.tb_frame.f_globals.get("__name__", "").startswith("embodied_pipeline."):
        detail["error_message"] = str(exc)
    return detail


def check(message, command):
    if any(message.get(k) != command[k]
           for k in ("command_id", "task_id", "node_id", "scene_sha256")):
        raise ValueError("Stale or foreign V4 message")
    return message


def wait(path, command, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if ((path.parent / "abandon.json").exists()
                or (path.parents[3] / "v4_stop.json").exists()):
            raise ValueError("Operator abandoned node; no retry")
        if path.exists():
            return check(files.read(path), command)
        time.sleep(.05)
    raise TimeoutError("V4 manual rendezvous timed out: " + path.name)


class FieldExecutor:
    mode = "field_manual"
    source = "existing_navigation_panel"

    def __init__(self, folder, approval_timeout=1800, result_timeout=180):
        self.folder = Path(folder)
        self.approval_timeout, self.result_timeout = approval_timeout, result_timeout

    def prepare(self, command, binding):
        directory = channel(self.folder, command)
        # Object mapping cannot represent a portal. Do not substitute a door object.
        if command["segment"]["kind"] == "exit":
            raise ValueError("portal_point_adapter_missing; no door approach substitution")
        job = files.read(self.folder / "v4_job.json")
        publish(directory / "field_binding.json", {
            **bound(command), "execution": self.mode,
            "node_plan_sha256": files.sha(directory / "engineering_plan.json"),
            "source_graph_sha256": job["scene_identity"]["graph_hash"],
            "source_edges_sha256": job["scene_identity"]["edges_hash"],
            "coordinate_frame": job["scene"]["overlay"]["coordinate_frame"],
            "unit": "metre", "instruction": job["original_instruction"]})
        publish(directory / "awaiting_approval.json", bound(command))
        approval = wait(directory / "approval.json", command, self.approval_timeout)
        return {**bound(command), "status": "prepared",
                "approved_config_sha256": approval["config_sha256"]}

    def submit(self, command, prepared):
        directory = channel(self.folder, command)
        publish(directory / "dispatch_ready.json", bound(
            command, config_sha256=prepared["approved_config_sha256"],
            expires_at=time.time() + self.result_timeout))
        try:
            return wait(directory / "terminal.json", command, self.result_timeout)
        except (TimeoutError, ValueError) as exc:
            publish(directory / "expired.json", bound(command, reason=str(exc)))
            return {**bound(command), "status": "unknown",
                    "dispatch_attempted": (directory / "sent.json").exists(),
                    "error": str(exc)}

    def poll(self, command_id):
        raise ValueError("No automatic resend or uncorrelated poll")

    def cancel(self, command_id):
        return {"command_id": command_id, "status": "unknown", "stop_confirmed": False}


class G1FieldExecutor(FieldExecutor):
    """Same single-node rendezvous, bound to the 619 G1 numeric page only.

    The binding's execution label differs from field_manual, so the legacy
    object-mapping page (navigation_contract.dispatch_envelope) refuses it.
    """
    mode = "field_g1_619"
    source = "g1_619_numeric_page"


EXECUTION_MODES = {FieldExecutor.mode: FieldExecutor, G1FieldExecutor.mode: G1FieldExecutor}

# G1 classification code -> controller_dispatch terminal status. Only arrived succeeds.
G1_STATUS = {"arrived": "succeeded", "rejected_by_ros": "rejected",
             "rejected_by_bridge": "rejected", "failed": "failed", "cancelled": "cancelled"}


def g1_terminal(folder, command, request_id, row, verdict):
    """Correlated 619 G1 receipt for the current node; anything unclassified is unknown."""
    directory = channel(folder, command)
    sent = check(files.read(directory / "sent.json"), command)
    if sent["request_id"] != request_id or verdict.get("request_id") not in (None, request_id):
        raise ValueError("Stale G1 receipt")
    status = G1_STATUS.get(verdict.get("code"), "unknown")
    publish(directory / "terminal.json",
            bound(command, status=status, request_id=request_id,
                  transport_feedback=copy.deepcopy(row), g1_classification=copy.deepcopy(verdict),
                  physical_arrival_independently_verified=False))
    return status


class FieldObserver:
    mode = "manual_observation"
    source = "operator_post_action_observation"

    def __init__(self, folder, timeout=240):
        self.folder, self.timeout = Path(folder), timeout

    def observe(self, command):
        directory = channel(self.folder, command)
        publish(directory / "awaiting_observation.json", bound(command))
        terminal = files.read(directory / "terminal.json") if (
            directory / "terminal.json").exists() else {}
        if terminal.get("status") != "succeeded":
            return None
        return wait(directory / "observation_input.json", command, self.timeout)


def observe(folder, command, region, near_ids, *, uncertain=False):
    directory = channel(folder, command)
    if not (directory / "awaiting_observation.json").exists():
        raise ValueError("No current post-action observation request")
    job = files.read(Path(folder) / "v4_job.json")
    if not uncertain:
        if region not in {r["region_id"] for r in job["scene"]["overlay"]["regions"]}:
            raise ValueError("Enter an actually observed region from this scene")
        by_id = {n["id"]: n for n in job["scene"]["nodes"]}
        if any(type(i) is not int or i not in by_id for i in near_ids):
            raise ValueError("Observation object ID is not in this scene")
    value = bound(command, observation_id=uuid.uuid4().hex, source=FieldObserver.source,
                  synthetic=False, independent_of_executor=True, observed_at=time.time(),
                  robot_region_id=None if uncertain else region,
                  near_object_ids=None if uncertain else list(near_ids),
                  operator_attestation="manually observed, not copied from controller success")
    publish(directory / "observation_input.json", value)
    return value


def approve(folder, command, config):
    directory = channel(folder, command)
    if not (directory / "awaiting_approval.json").exists():
        raise ValueError("No current node waiting for approval")
    publish(directory / "approval.json",
            bound(command, config_sha256=planner.sha256_json(config)))


def claim_send(folder, command, config):
    directory = channel(folder, command)
    ready = ensure_live(folder, command)
    if ready["config_sha256"] != planner.sha256_json(config):
        raise ValueError("Mapping or confirmations changed after human approval")
    publish(directory / "send_claim.json", bound(command))


def ensure_live(folder, command):
    directory = channel(folder, command)
    ready = check(files.read(directory / "dispatch_ready.json"), command)
    if (not isinstance(ready.get("expires_at"), (int, float))
            or not time.time() < ready["expires_at"]
            or any((directory / name).exists()
                   for name in ("expired.json", "abandon.json", "terminal.json", "verdict.json"))
            or (Path(folder) / "v4/engineering_plan.json").exists()
            or (Path(folder) / "v4_summary.json").exists()
            or (Path(folder) / "v4_stop.json").exists()):
        raise ValueError("V4 authorization is expired, abandoned or already completed")
    if files.sha(directory / "engineering_plan.json") != files.read(
            directory / "field_binding.json")["node_plan_sha256"]:
        raise ValueError("Current V4 node changed")
    return ready


def abandon(folder, command):
    path = channel(folder, command) / "abandon.json"
    if not path.exists():
        publish(path, bound(command, reason="operator_declined_or_window_closed"))


def terminal(folder, command, request_id, row):
    """Caller has already checked connection/frame. Retain original transport identity."""
    from ..execution.navigation_outcome import outcome
    directory = channel(folder, command)
    sent = check(files.read(directory / "sent.json"), command)
    if sent["request_id"] != request_id or row.get("request_id") != request_id:
        raise ValueError("Stale navigation receipt")
    publish(directory / "terminal.json",
            bound(command, status=outcome(row)["code"], request_id=request_id,
                  transport_feedback=copy.deepcopy(row)))
