"""One-node-at-a-time opt-in loop. Never plan across an unverified node.

Reuses v3 grounding/skill checks and room_plan BFS. Every dispatch is preceded by
an immutable node engineering JSON and durable at-most-once claim. There is no
automatic retry/resume: an unknown action needs operator reconciliation.
"""

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

from . import segment_planner_v3 as v3
from . import node_adapters_v4 as adapters

VERSION = "room_recursive_node_loop_v4"
MEMORY_SCHEMA = "node_loop_memory_v2_every_dispatched_attempt"


def task_skeleton(task, start_region):
    """Opt-in verbatim visit spans for the field UI; original V4 grammar is unchanged."""
    grammar = task.get("phrase_grammar")
    if grammar is None:
        return v3.skeleton_from(task.get("instruction"), task.get("visits"), start_region)
    rp = v3.room_plan
    if grammar != rp.PHRASE_GRAMMAR_VERBATIM_SPAN:
        raise ValueError("Unsupported field phrase grammar")
    phrases = task["visits"]
    if not phrases:
        raise ValueError("No visits")
    rp.assert_navigation_only(phrases, grammar=grammar)
    events, seen = [], {}
    for i, phrase in enumerate(phrases, 1):
        key = rp.normalize(phrase)
        event = {"visit_event_id": "visit_%03d" % i, "ordinal": i, "phrase": phrase,
                 "phrase_grammar": grammar, "is_revisit": key in seen,
                 "first_visit_event_id": seen.get(key), "is_final_visit": i == len(phrases),
                 "local_instruction": rp.render_local_instruction(phrase, grammar),
                 "role_text": rp.role_text_for(phrase, grammar)}
        events.append(event)
        seen.setdefault(key, event["visit_event_id"])
    return {"original_instruction": task["original_instruction"],
            "skeleton": {"visits": events}}


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def append_event(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def commit_memory(root, state, commit_kind="verified_success"):
    """Durable commit log first, then atomic snapshot, before the next planner call.

    If snapshot writing fails, stop; never dispatch the next node. The durable log
    remains the commit authority for operator reconciliation (no automatic resume).
    """
    pending = root / "task_memory.pending.json"
    write_new(pending, state)
    append_event(root / "memory_log.jsonl",
                 {"event": "memory_committed", "commit_kind": commit_kind, "state": state,
                  "state_sha256": v3.sha256_json(state)})
    os.replace(pending, root / "task_memory.json")


def reserve_dispatch(directory, command):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(command["command_id"].encode("utf-8")).hexdigest() + ".json"
    try:
        write_new(directory / name, {"command_id": command["command_id"],
                                    "command_sha256": v3.sha256_json(command),
                                    "state": "claimed_never_auto_released"})
    except FileExistsError:
        raise v3.SegmentStop("dispatch", "duplicate_dispatch_claim", command["command_id"])


def dispatch(executor, command, root, registry, max_polls):
    """ControllerAdapter protocol. No retry; exceptions/expired polling are unknown."""
    reserve_dispatch(registry, command)
    started = time.time()
    receipt = {"command_id": command["command_id"], "status": "unknown",
               "action_started_at": started, "action_finished_at": started,
               "source": executor.source, "mode": executor.mode, "feedback": [],
               "submit_invoked": False}
    try:
        write_new(root / "dispatch.lock", {"command_id": command["command_id"]})
        prepared = executor.prepare(copy.deepcopy(command), {})
        write_new(root / "prepared.json", prepared)
        if (prepared.get("command_id") != command["command_id"]
                or prepared.get("status") != "prepared"):
            raise ValueError("adapter did not prepare this command")
        submitted_command = copy.deepcopy(command)
        # Calling submit can dispatch even if acknowledgement is lost. A claim
        # or a failed preparation alone is not an executed/dispatch attempt.
        receipt["submit_invoked"] = True
        row = executor.submit(submitted_command, prepared)
        if isinstance(row, dict) and row.get("dispatch_attempted") is False:
            # A manual rendezvous can expire without invoking the physical sender.
            receipt["submit_invoked"] = False
        for poll in range(max_polls + 1):
            receipt["feedback"].append(copy.deepcopy(row))
            status = adapters.feedback_status(row, command["command_id"])
            receipt["status"] = status
            if status in adapters.TERMINAL or poll == max_polls:
                break
            row = executor.poll(command["command_id"])
        receipt["action_finished_at"] = time.time()
        if executor.mode == "replay" and isinstance(row, dict):
            # No fabricated timestamps for historic action evidence.
            receipt["action_started_at"] = row.get("action_started_at", float("inf"))
            receipt["action_finished_at"] = row.get("action_finished_at", float("inf"))
            if not all(type(receipt[k]) in (int, float) and math.isfinite(receipt[k])
                       for k in ("action_started_at", "action_finished_at")):
                receipt.update(status="unknown", action_started_at=started,
                               action_finished_at=time.time(),
                               error="replay_action_times_missing")
        if receipt["status"] not in adapters.TERMINAL:
            receipt.update(status="unknown", error="poll_limit_no_terminal_result")
    except Exception as exc:
        receipt.update(status="unknown", error=type(exc).__name__ + ": " + str(exc),
                       action_finished_at=time.time())
    receipt["physical_stop_confirmed"] = False
    receipt["no_automatic_cancel_or_retry"] = True
    try:
        json.dumps(receipt, allow_nan=False)
    except (ValueError, TypeError):
        # Preserve invalid feedback as diagnostic text, not repaired numeric facts.
        receipt["feedback_diagnostic_repr"] = repr(receipt.pop("feedback"))
        receipt.update(status="unknown", error="feedback_contains_non_json_values")
    try:
        write_new(root / "dispatch_record.json", receipt)
    except OSError as exc:
        receipt.update(status="unknown", persistence_error=type(exc).__name__ + ": " + str(exc))
    return receipt


def record_attempt(memory, task, command, receipt, observation, verdict, directory):
    """One audit entry, separate from confirmed task state; never invent sensor facts."""
    refs = []
    for name in ("engineering_plan.json", "dispatch_record.json",
                 "observation.json", "verdict.json"):
        path = directory / name
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            error = None
        except OSError as exc:
            digest, error = None, type(exc).__name__ + ": " + str(exc)
        refs.append({"path": "nodes/" + command["node_id"] + "/" + name,
                     "sha256": digest, "read_error": error})
    obs = observation if isinstance(observation, dict) else {}
    observation_diagnostic = None
    try:
        json.dumps(obs, allow_nan=False)
    except (TypeError, ValueError):
        observation_diagnostic, obs = repr(obs), {}
    segment = command["segment"]
    return {
        "attempt_index": len(memory["attempts"]) + 1,
        "node_id": command["node_id"], "command_id": command["command_id"],
        "visit_event_id": command["visit_event_id"], "attempt": command["attempt"],
        "scene_sha256": command["scene_sha256"], "segment_kind": segment["kind"],
        "region_id_at_planning": segment["region_id"],
        "target": {"locked_target_id": segment["locked_target_id"],
                   "exit_portal_id": segment["exit_portal_id"],
                   "destination_region_id": command["expected"]["robot_region_id"],
                   "local_intents": copy.deepcopy(segment["local_intents"])},
        "involved_object_ids": list(command["expected"]["near_object_ids"]),
        "held_object_ids": None, "held_objects_status": "unknown_not_observed",
        "skills": copy.deepcopy(command["steps"]),
        "constraints": copy.deepcopy(task.get("constraints")),
        "constraints_status": "supplied" if "constraints" in task else "not_supplied",
        "feedback": copy.deepcopy(receipt),
        "observed_position": {
            "robot_region_id": obs.get("robot_region_id"),
            "near_object_ids": copy.deepcopy(obs.get("near_object_ids")),
            "observation_id": obs.get("observation_id"), "source": obs.get("source"),
            "status": "reported_not_confirmed" if obs else "unknown_no_observation",
            "independent_of_executor": obs.get("independent_of_executor"),
            "synthetic": obs.get("synthetic"),
            "diagnostic_repr": observation_diagnostic,
        },
        "result": copy.deepcopy(verdict),
        "confirmed_state_advanced": verdict["conclusion"] == "success",
        "limits": {"physical_arrival_verified": False,
                   "navigation_only": True, "execution_mode": receipt["mode"],
                   "observation_values_are_reports_not_confirmed_state": True},
        "evidence_refs": refs,
    }


def plan_node(segment, scene, backend, catalogue, directory):
    room = v3.room_payload(v3.room_slice.slice_for_room(
        scene["nodes"], scene["edges"], scene["overlay"], segment["region_id"]),
        scene["overlay"])
    write_new(directory / "room_payload.json", room)
    dec = v3._call(backend.decompose, "decomposition",
                   copy.deepcopy(segment), copy.deepcopy(room))
    write_new(directory / "decomposition.json", dec)
    check = v3.check_decomposition(dec, segment)
    if len(dec["subtasks"]) != 1 or len(dec["roles"]) != 1:
        raise v3.SegmentStop("decomposition", "node_requires_exactly_one_action_and_role")
    raw = v3._call(backend.bind_local_roles, "local_binding",
                   copy.deepcopy(segment), copy.deepcopy(dec), copy.deepcopy(room))
    write_new(directory / "binding_proposal.json", raw)
    bindings = v3.check_local_bindings(raw, dec, segment, room)
    raw = v3._call(backend.match_skills, "skill_matching",
                   copy.deepcopy(segment), copy.deepcopy(dec), copy.deepcopy(bindings),
                   copy.deepcopy(catalogue))
    write_new(directory / "skill_proposal.json", raw)
    steps = v3.check_skills(raw, bindings, check, segment, catalogue)
    if len(steps) != 1:
        raise v3.SegmentStop("skill_matching", "node_requires_exactly_one_step")
    return steps, bindings, dec


def run_task(task, scene, backend, library, start_region, out_dir, executor, observer,
             verifier=None, dispatch_registry=None, max_polls=10, *,
             placement_bindings=None, verify_placement=None):
    """Fresh-run API. Adapters are synchronous and must enforce their own timeouts.

    Execution mode simulated/replay is offline. Injected adapters are trusted code;
    the caller must authorize them separately and provide a persistent claim store.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=False)
    verifier = verifier or adapters.ArrivalVerifier()
    registry = dispatch_registry or root.parent / ".node_v4_dispatch_claims"
    memory = {"version": VERSION, "memory_schema": MEMORY_SCHEMA,
              "record_id": task.get("record_id"), "attempts": [],
              "current_room": start_region, "completed_nodes": [], "completed_visits": [],
              "referents": {}, "local_memory": {}, "completed_intents": [],
              "verification_records": []}
    write_new(root / "task_memory.json", memory)
    audit, completed, stop = [], [], None
    directory = None
    scene_hash = v3.sha256_json(scene)
    try:
        if type(max_polls) is not int or max_polls < 0:
            raise ValueError("max_polls must be a nonnegative integer")
        if not isinstance(task.get("record_id"), str) or not task["record_id"].strip():
            raise ValueError("record_id is required for repeat-dispatch protection")
        if executor.mode not in ("simulated", "replay") and dispatch_registry is None:
            raise ValueError("injected executor requires a persistent dispatch registry")
        catalogue = v3.catalogue_skills(library)
        overlay = scene["overlay"]
        regions = {r["region_id"] for r in overlay["regions"]}
        if start_region not in regions:
            raise v3.SegmentStop("input", "start_region_not_in_overlay")
        skeleton = task_skeleton(task, start_region)
        visits = skeleton["skeleton"]["visits"]
        placements = placement_bindings or {}
        if placements and (not callable(verify_placement) or
                           placements.keys() - {v["visit_event_id"] for v in visits}):
            raise v3.SegmentStop("input", "invalid_placement_visit_or_verifier")
        intents = v3.normalise_intents(task.get("local_intents"), visits, regions)
        inputs = {"task": task, "scene_sha256": scene_hash,
                  "library_sha256": v3.sha256_json(library), "start_region": start_region}
        if placements:
            inputs["placement_bindings"] = placements
        write_new(root / "input.json", inputs)
        for visit in visits:
            directory = None
            prior = memory["referents"].get(visit["first_visit_event_id"])
            request = {"visit": visit, "original_instruction": skeleton["original_instruction"],
                       "object_index": v3.room_slice.global_light_index(scene["nodes"], overlay),
                       "current_symbolic_room": memory["current_room"],
                       "completed_symbolic_visits": copy.deepcopy(memory["completed_visits"]),
                       "same_task_prior_binding": copy.deepcopy(prior)}
            proposal = v3._call(backend.bind_target, "global_binding", request)
            visit_audit = {"visit": visit, "binding_proposal": proposal}
            audit.append(visit_audit)
            write_new(root / (visit["visit_event_id"] + "_binding.json"), visit_audit)
            resolution = v3.room_plan.validate_current_binding(
                proposal, visit, scene["nodes"], overlay)
            if resolution["stop"]:
                raise v3.SegmentStop("global_binding", resolution["stop_reason"],
                                     resolution.get("detail"), resolution.get("question"))
            target, target_room = resolution["object_id"], resolution["region_id"]
            placement = placements.get(visit["visit_event_id"])
            if placement is not None and placement["target_object_id"] != target:
                raise v3.SegmentStop("global_binding", "placement_visit_target_mismatch")
            if prior and (prior["object_id"], prior["region_id"]) != (target, target_room):
                raise v3.SegmentStop("global_binding", "revisit_referent_drift")
            seen_rooms = set()
            last_room = None
            while True:
                region = memory["current_room"]
                if region != last_room:
                    if region in seen_rooms:
                        raise v3.SegmentStop("route", "room_repeated_within_one_visit")
                    seen_rooms.add(region)
                    last_room = region
                leg = v3.room_plan.plan_leg(overlay, region, target_room)
                if leg["stop"]:
                    raise v3.SegmentStop("route", leg["stop_reason"], leg.get("detail"))
                off_route = [r for (vid, r), values in intents.items()
                             if vid == visit["visit_event_id"] and r not in leg["path_regions"]
                             and any(i["intent_id"] not in memory["completed_intents"]
                                     for i in values)]
                if off_route:
                    raise v3.SegmentStop("route", "local_intent_room_not_on_route", off_route)
                pending = [i for i in intents.get((visit["visit_event_id"], region), [])
                           if i["intent_id"] not in memory["completed_intents"]]
                segment = v3._segment(visit, 0, leg["path_regions"], leg, region, target,
                                      overlay, [], memory["local_memory"].get(region, {}))
                node_id = "node_%03d" % (len(completed) + 1)
                segment["segment_id"] = node_id
                if pending:
                    segment.update(kind="local_stop", local_intents=[pending[0]],
                                   locked_target_id=None, next_region_id=None,
                                   exit_portal=None, exit_portal_id=None,
                                   local_instruction="In %s, go by the %s."
                                   % (region, pending[0]["phrase"]))
                directory = root / "nodes" / node_id
                directory.mkdir(parents=True)
                append_event(root / "events.jsonl",
                             {"event": "planning_node", "node_id": node_id,
                              "committed_nodes": list(memory["completed_nodes"])})
                steps, bindings, decomposition = plan_node(
                    segment, scene, backend, catalogue, directory)
                object_ids = [b["object_id"] for b in bindings.values()
                              if b["kind"] == "scene_object"]
                command = {
                    "command_id": task["record_id"] + ":" + node_id,
                    "task_id": task["record_id"], "node_id": node_id,
                    "visit_event_id": visit["visit_event_id"], "attempt": 1,
                    "scene_sha256": scene_hash, "segment": segment, "steps": steps,
                    "expected": {"robot_region_id": segment["next_region_id"] or region,
                                 "near_object_ids": object_ids},
                    "real_dispatch_authorized": False,
                }
                node_document = {"version": VERSION, "artifact_completeness": "complete",
                                 "plan": {"ordered_steps": steps}, "command": command,
                                 "execution_status": "not_dispatched",
                                 "verification_status": "not_observed"}
                write_new(directory / "engineering_plan.json", node_document)
                plan_bytes = (directory / "engineering_plan.json").read_bytes()
                append_event(root / "events.jsonl", {"event": "node_plan_written",
                                                    "node_id": node_id})
                receipt = dispatch(executor, command, directory, registry, max_polls)
                if not receipt["submit_invoked"]:
                    raise v3.SegmentStop("dispatch", "not_submitted", receipt)
                observation = None
                try:
                    observation = observer.observe(copy.deepcopy(command))
                    write_new(directory / "observation.json", observation)
                    raw = (directory / "observation.json").read_bytes()
                    evidence = {"uri": "nodes/" + node_id + "/observation.json",
                                "media_type": "application/json",
                                "description": "separately acquired post-action observation",
                                "metadata": {"sha256": hashlib.sha256(raw).hexdigest(),
                                             "command_id": command["command_id"]}}
                    verdict = adapters.verify_result(command, receipt, observation, evidence,
                                                     executor, observer, verifier)
                    if (directory / "observation.json").read_bytes() != raw:
                        raise ValueError("observation evidence changed during verification")
                    if (directory / "engineering_plan.json").read_bytes() != plan_bytes:
                        raise ValueError("node plan changed after dispatch")
                    if isinstance(observation, dict) and any(
                            r["observation_id"] == observation.get("observation_id")
                            for r in memory["verification_records"]):
                        raise ValueError("observation identity already committed for another node")
                    json.dumps(verdict, allow_nan=False)
                except Exception as exc:
                    verdict = {"conclusion": "uncertain",
                               "reason": type(exc).__name__ + ": " + str(exc),
                               "related_call_id": command["command_id"]}
                try:
                    write_new(directory / "verdict.json", verdict)
                    append_event(root / "events.jsonl", {"event": "verdict_written",
                                                        "node_id": node_id, "verdict": verdict})
                except OSError as exc:
                    verdict = {"conclusion": "uncertain",
                               "reason": "verdict_persistence_failed: " + str(exc),
                               "related_call_id": command["command_id"]}
                updated = copy.deepcopy(memory)
                updated["attempts"].append(record_attempt(
                    memory, task, command, receipt, observation, verdict, directory))
                if verdict["conclusion"] != "success":
                    commit_memory(root, updated, commit_kind="attempt_only")
                    memory = updated
                    append_event(root / "events.jsonl", {"event": "memory_committed",
                                                        "commit_kind": "attempt_only",
                                                        "node_id": node_id})
                    raise v3.SegmentStop("verification", verdict["conclusion"], verdict)
                updated["current_room"] = command["expected"]["robot_region_id"]
                updated["completed_nodes"].append(node_id)
                updated["verification_records"].append({
                    "node_id": node_id, "command_id": command["command_id"],
                    "observation_id": observation["observation_id"],
                    "observation_sha256": evidence["metadata"]["sha256"],
                    "verdict_sha256": hashlib.sha256(
                        (directory / "verdict.json").read_bytes()).hexdigest(),
                    "node_plan_sha256": hashlib.sha256(plan_bytes).hexdigest()})
                if pending:
                    intent = pending[0]
                    updated["completed_intents"].append(intent["intent_id"])
                    updated["local_memory"].setdefault(region, {})[
                        v3.phrase_key(intent["phrase"])] = {
                            "phrase": intent["phrase"], "object_id": object_ids[0],
                            "segment_id": node_id}
                if segment["kind"] == "terminal":
                    binding = {"visit_event_id": visit["visit_event_id"],
                               "object_id": target, "region_id": target_room}
                    updated["referents"].setdefault(
                        visit["first_visit_event_id"] or visit["visit_event_id"], binding)
                    if placement is None:
                        updated["completed_visits"].append(binding)
                commit_memory(root, updated)
                memory = updated
                completed.append({"node_id": node_id, "command_id": command["command_id"],
                                  "visit_event_id": visit["visit_event_id"],
                                  "engineering_file": "nodes/" + node_id + "/engineering_plan.json",
                                  "verdict_file": "nodes/" + node_id + "/verdict.json"})
                append_event(root / "events.jsonl", {"event": "memory_committed",
                                                    "commit_kind": "verified_success",
                                                    "node_id": node_id})
                if segment["kind"] == "terminal":
                    if placement is not None:
                        # Arrival remains a verified node even if the separate place action failed.
                        try:
                            result = verify_placement(copy.deepcopy(command), copy.deepcopy(placement))
                            if result["conclusion"] not in ("success", "failure", "uncertain"):
                                raise ValueError("unsupported placement verdict")
                            json.dumps(result, allow_nan=False)
                        except Exception as exc:
                            result = {"conclusion": "uncertain", "reason": type(exc).__name__ + ": " + str(exc)}
                        entry = {"visit_event_id": visit["visit_event_id"], "arrival_node_id": node_id,
                                 "arrival_command_id": command["command_id"], "predicate": "inside",
                                 "binding": placement, "result": result}
                        write_new(directory / "placement_verdict.json", entry)
                        updated = copy.deepcopy(memory)
                        updated.setdefault("placement_checks", []).append(entry)
                        if result["conclusion"] == "success":
                            updated["completed_visits"].append(binding)
                        commit_memory(root, updated, commit_kind="placement_check")
                        memory = updated
                        if result["conclusion"] != "success":
                            raise v3.SegmentStop("placement_verification", result["conclusion"], entry)
                    break
    except v3.SegmentStop as exc:
        stop = exc.document()
    except Exception as exc:
        stop = {"stage": "runtime", "stop_reason": type(exc).__name__, "detail": str(exc)}
    if stop:
        if audit:
            stop["visit_event_id"] = audit[-1]["visit"]["visit_event_id"]
        stop["node_id"] = directory.name if directory else None
        write_new(root / "stop.json", stop)
        if directory and not (directory / "engineering_plan.json").exists():
            write_new(directory / "engineering_plan.json",
                      {"plan": None, "artifact_completeness": "incomplete", "stop": stop})
    complete = stop is None
    document = {
        "version": VERSION, "record_id": task.get("record_id"),
        "artifact_kind": "node_loop_execution_evidence_summary_not_a_batch_dispatch_plan",
        "artifact_completeness": "complete" if complete else "incomplete",
        "plan": None, "usable_as_plan": False,
        "task_status": "completed" if complete else "stopped",
        "execution_report": {"verified_nodes": completed, "dispatchable": False},
        "stop": stop,
        "partial_evidence": {"completed_nodes": completed, "binding_records": audit,
                             "recorded_attempts": len(memory["attempts"]),
                             "attempt_index": [
                                 {"attempt_index": a["attempt_index"], "node_id": a["node_id"],
                                  "command_id": a["command_id"],
                                  "conclusion": a["result"]["conclusion"]}
                                 for a in memory["attempts"]],
                             "attempt_count_basis": "last_successfully_replaced_memory_snapshot"},
        "memory_file": "task_memory.json", "backend": v3.backend_description(backend),
        "execution_mode": executor.mode, "observation_mode": observer.mode,
        "physical_arrival_verified": False,
        "scope": "symbolic/test evidence; no built-in real navigation dispatch",
        "no_resume_or_automatic_retry": True,
    }
    if placement_bindings:
        document["execution_report"]["placement_checks"] = [
            {"visit_event_id": check["visit_event_id"], "arrival_node_id": check["arrival_node_id"],
             "conclusion": check["result"]["conclusion"],
             "verdict_file": "nodes/" + check["arrival_node_id"] + "/placement_verdict.json"}
            for check in memory.get("placement_checks", ())]
    write_new(root / "engineering_plan.json", document)
    return document
