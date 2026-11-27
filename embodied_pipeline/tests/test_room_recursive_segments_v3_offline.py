"""Offline tests for room-recursive segment planning v3. No network, no paid model.

Run: python -m unittest embodied_pipeline.tests.test_room_recursive_segments_v3_offline -v
"""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from embodied_pipeline.room_recursive import segment_model_backend_v3 as model_backend
from embodied_pipeline.room_recursive import segment_planner_v3 as planner
from tools import room_recursive_segments_v3 as cli

_GUARDS = []


def _forbid(*args, **kwargs):
    raise AssertionError("network access in an offline test")


def setUpModule():
    for target in ("urllib.request.urlopen", "socket.socket.connect",
                   "socket.create_connection"):
        guard = patch(target, _forbid)
        guard.start()
        _GUARDS.append(guard)


def tearDownModule():
    while _GUARDS:
        _GUARDS.pop().stop()


LIBRARY = {"skills": [
    {"skill_id": "navigate_to_object",
     "parameters": [{"name": "target", "type": "scene_element", "required": True},
                    {"name": "standoff_m", "type": "number", "required": False}]},
    {"skill_id": "navigate_to_location",
     "parameters": [{"name": "destination", "type": "location", "required": True}]},
    {"skill_id": "inspect_object",
     "parameters": [{"name": "target", "type": "scene_element", "required": True},
                    {"name": "property", "type": "semantic_property", "required": False}]},
]}
# Chain a - hall - b - c, plus an isolated room d.
REGIONS = ["region_a", "region_hall", "region_b", "region_c", "region_d"]
PORTALS = [("portal_a_hall", "region_a", "region_hall"),
           ("portal_hall_b", "region_hall", "region_b"),
           ("portal_b_c", "region_b", "region_c")]
OBJECTS = [(10, "red marker", "region_a"), (11, "blue marker", "region_c"),
           (12, "green box", "region_b"), (13, "chair", "region_hall"),
           (20, "lamp", "region_a"), (21, "lamp", "region_c"),
           (30, "vase", None), (40, "stool", "region_d"), (41, "rug", "region_b"),
           (50, "plant", "region_hall"), (51, "plant", "region_hall"),
           (52, "bin", "region_b"), (14, "chair", "region_b")]
INACTIVE = {52}
PHANTOM = 99  # listed by the overlay in region_b, but no scene node exists


def scene(closed=()):
    nodes = [{"id": i, "object_tag": tag, "caption": tag + " caption",
              "active": i not in INACTIVE, "bbox_center": [i, 0, 0],
              "bbox_extent": [0.5, 0.5, 0.5]} for i, tag, _ in OBJECTS]
    index = [{"object_id": i, "status": "assigned" if r else "unknown", "region_id": r}
             for i, _, r in OBJECTS]
    index.append({"object_id": PHANTOM, "status": "assigned", "region_id": "region_b"})
    overlay = {
        "coordinate_frame": "synthetic_frame", "length_unit": "m",
        "regions": [{"region_id": r} for r in REGIONS],
        "connections": [{"portal_id": p, "regions": [a, b],
                         "door_state": "closed" if p in closed else "unknown"}
                        for p, a, b in PORTALS],
        "object_region_index": index}
    edges = [{"source": 41, "target": 12, "relation": "near"},
             {"source": 13, "target": 41, "relation": "near"}]
    return {"nodes": nodes, "edges": edges, "overlay": overlay, "hashes": {}}


def via(visit, region, phrase, object_id=None):
    item = {"visit_event_id": visit, "region_id": region, "phrase": phrase}
    if object_id is not None:
        item["object_id"] = object_id
    return item


def run(visits, backend=None, start="region_a", closed=(), intents=None):
    return planner.plan_task({"record_id": "t", "visits": visits, "local_intents": intents},
                             scene(closed), backend or planner.LocalBackend(), LIBRARY, start)


class Override(planner.LocalBackend):
    """Local backend with one stage replaced, to exercise the program checks."""

    def __init__(self, **stages):
        super().__init__()
        for name, function in stages.items():
            setattr(self, name, function.__get__(self))


class Checks(unittest.TestCase):
    def assert_complete(self, doc):
        self.assertIsNone(doc["stop"], doc["stop"])
        self.assertEqual(doc["artifact_completeness"], "complete")

    def assert_stopped(self, doc, stage, reason):
        self.assertIsNone(doc["plan"])
        self.assertFalse(doc["usable_as_plan"])
        self.assertEqual(doc["artifact_completeness"], "incomplete")
        self.assertEqual((doc["stop"]["stage"], doc["stop"]["stop_reason"]), (stage, reason))
        self.assertTrue(doc["partial_evidence"]["steps_are_not_a_plan"])


class CompletePlanTests(Checks):
    def test_every_room_on_the_route_is_planned_in_order(self):
        doc = run(["blue marker", "red marker", "blue marker"])
        self.assert_complete(doc)
        steps = doc["plan"]["ordered_steps"]
        first = [s for s in steps if s["visit_event_id"] == "visit_001"]
        self.assertEqual([s["region_id"] for s in first],
                         ["region_a", "region_hall", "region_b", "region_c"])
        self.assertEqual([s["skill_id"] for s in first], ["navigate_to_location"] * 3
                         + ["navigate_to_object"])
        self.assertEqual([s["arguments"]["destination"]["portal_id"] for s in first[:3]],
                         ["portal_a_hall", "portal_hall_b", "portal_b_c"])
        for s in first[:3]:
            self.assertEqual(s["arguments"]["destination"]["kind"], planner.PORTAL_REFERENCE)
            self.assertFalse(s["arguments"]["destination"]["is_scene_object"])
        self.assertEqual(first[-1]["arguments"]["target"]["object_id"], 11)
        for before, after in zip(steps, steps[1:]):
            self.assertEqual(after["depends_on"], [before["step_id"]])

    def test_handover_only_after_a_validated_segment_and_room_once_per_visit(self):
        doc = run(["blue marker", "red marker"])
        evidence = doc["evidence"]
        for visit in evidence["visits"]:
            regions = [s["region_id"] for s in visit["segments"]]
            self.assertEqual(len(regions), len(set(regions)))
            self.assertTrue(all(s["completed"] for s in visit["segments"]))
            self.assertEqual(visit["legacy_v2_comparison"]["decomposed_rooms"], regions[-1:])
        self.assertEqual(len(evidence["handovers"]), 6)
        self.assertTrue(all(h["allowed_because"] == "segment_validated"
                            and h["physical_crossing_verified"] is False
                            for h in evidence["handovers"]))

    def test_same_room_visit_has_one_terminal_segment(self):
        doc = run(["red marker"])
        self.assertEqual([(s["skill_id"], s["region_id"]) for s in doc["plan"]["ordered_steps"]],
                         [("navigate_to_object", "region_a")])
        self.assertEqual(doc["evidence"]["handovers"], [])

    def test_only_the_current_target_is_bound_globally(self):
        calls = []
        base = planner.LocalBackend()

        def bind(self, request):
            calls.append((request["visit"]["visit_event_id"],
                          len(request["completed_symbolic_visits"])))
            return base.bind_target(request)
        doc = run(["blue marker", "red marker"], Override(bind_target=bind))
        self.assertEqual(calls, [("visit_001", 0), ("visit_002", 1)])
        self.assert_complete(doc)


class RoomPayloadTests(Checks):
    def test_decompose_and_local_binding_receive_the_scoped_room(self):
        seen = []

        def decompose(self, segment, room):
            seen.append(("decompose", segment["region_id"], room))
            return planner.LocalBackend.decompose(self, segment, room)

        def bind(self, segment, decomposition, room):
            seen.append(("bind", segment["region_id"], room))
            return planner.LocalBackend.bind_local_roles(self, segment, decomposition, room)
        self.assert_complete(run(["blue marker"], Override(decompose=decompose,
                                                           bind_local_roles=bind)))
        rooms = [(stage, region) for stage, region, _ in seen]
        self.assertEqual(rooms, [(s, r) for r in ("region_a", "region_hall", "region_b",
                                                  "region_c") for s in ("decompose", "bind")])
        room_b = [room for stage, region, room in seen if region == "region_b"][0]
        self.assertEqual(sorted(n["id"] for n in room_b["nodes"]), [12, 14, 41, 52])
        self.assertEqual(room_b["nodes"][0]["bbox_center"][1:], [0, 0])  # geometry present
        self.assertEqual(room_b["edges"], [{"source": 41, "target": 12, "relation": "near"}])
        self.assertEqual(sorted(p["portal_id"] for p in room_b["portals"]),
                         ["portal_b_c", "portal_hall_b"])
        self.assertEqual(room_b["overlay_ids_without_scene_node"], [PHANTOM])
        self.assertNotIn(30, [n["id"] for n in room_b["nodes"]])  # unknown-room object

    def test_absent_active_defaults_true_and_source_flags_are_kept(self):
        data = scene()
        for node in data["nodes"]:
            if node["id"] == 41:
                del node["active"]
                node["uncertainty_reason"] = "partly occluded"
        data["edges"][0].update(evidence_source="vlm_pair_visual_hypothesis",
                                verified=False, physics_verified=False)
        room = planner.room_payload(planner.room_slice.slice_for_room(
            data["nodes"], data["edges"], data["overlay"], "region_b"), data["overlay"])
        nodes = {n["id"]: n for n in room["nodes"]}
        self.assertIs(nodes[41]["active"], True)
        self.assertEqual(nodes[41]["uncertainty_reason"], "partly occluded")
        self.assertIs(nodes[52]["active"], False)  # explicit false stays false
        self.assertNotIn("uncertainty_reason", nodes[12])
        edge = room["edges"][0]
        self.assertEqual((edge["verified"], edge["physics_verified"],
                          edge["evidence_source"]),
                         (False, False, "vlm_pair_visual_hypothesis"))


class LocalRoleTests(Checks):
    def test_requested_local_stop_is_decomposed_bound_and_used(self):
        doc = run(["blue marker"], intents=[via("visit_001", "region_b", "rug")])
        self.assert_complete(doc)
        b = [s for s in doc["plan"]["ordered_steps"] if s["region_id"] == "region_b"]
        self.assertEqual([s["skill_id"] for s in b],
                         ["navigate_to_object", "navigate_to_location"])
        self.assertEqual(b[0]["arguments"]["target"]["object_id"], 41)
        self.assertEqual(b[0]["arguments"]["target"]["role_kind"], planner.LOCAL_OBJECT)
        segment = doc["evidence"]["visits"][0]["segments"][2]
        self.assertEqual(segment["decomposition"]["roles"][0]["role_text"], "rug")
        self.assertIn("go by the rug", segment["decomposition"]["local_instruction"])
        self.assertEqual(segment["local_bindings"]["role_001"]["basis"],
                         "exact_label_in_current_room")
        # Rooms without a request get no invented stops.
        hall = [s for s in doc["plan"]["ordered_steps"] if s["region_id"] == "region_hall"]
        self.assertEqual(len(hall), 1)

    def test_local_stop_in_the_target_room_comes_before_the_target(self):
        doc = run(["blue marker"], start="region_b",
                  intents=[via("visit_001", "region_c", "lamp")])
        self.assert_complete(doc)
        last = doc["plan"]["ordered_steps"][-2:]
        self.assertEqual([s["arguments"]["target"]["object_id"] for s in last], [21, 11])

    def test_label_matching_is_scoped_to_the_current_room(self):
        # 'chair' exists in hall (13) and b (14): unique within each room.
        doc = run(["blue marker"], intents=[via("visit_001", "region_b", "chair")])
        b = [s for s in doc["plan"]["ordered_steps"] if s["region_id"] == "region_b"]
        self.assertEqual(b[0]["arguments"]["target"]["object_id"], 14)

    def test_ambiguous_or_missing_local_role_stops_with_a_question(self):
        doc = run(["blue marker"], intents=[via("visit_001", "region_hall", "plant")])
        self.assert_stopped(doc, "local_binding", "ambiguous")
        self.assertEqual(doc["stop"]["detail"]["candidate_object_ids"], [50, 51])
        self.assertIn("Which one", doc["stop"]["question"])
        self.assertEqual(doc["stop"]["segment_id"], "visit_001/seg_02")
        self.assertEqual(len(doc["evidence"]["handovers"]), 1)
        doc = run(["blue marker"], intents=[via("visit_001", "region_hall", "piano")])
        self.assert_stopped(doc, "local_binding", "needs_environment_context")
        doc = run(["blue marker"], intents=[via("visit_001", "region_b", "bin")])
        self.assert_stopped(doc, "local_binding", "needs_environment_context")  # inactive

    def test_explicit_selector_resolves_ambiguity_but_only_to_an_active_room_node(self):
        doc = run(["blue marker"], intents=[via("visit_001", "region_hall", "plant", 51)])
        self.assert_complete(doc)
        for bad in (PHANTOM, 52, 10):  # phantom overlay id, inactive node, other room
            doc = run(["blue marker"], intents=[via("visit_001", "region_b", "thing", bad)])
            self.assert_stopped(doc, "local_binding",
                                "local_role_must_bind_an_active_current_room_node")

    def test_proposal_ignoring_the_selector_is_rejected(self):
        def bind(self, segment, decomposition, room):
            out = planner.LocalBackend.bind_local_roles(self, segment, decomposition, room)
            if segment["local_intents"]:
                out["role_001"]["object_id"] = 50
            return out
        doc = run(["blue marker"], Override(bind_local_roles=bind),
                  intents=[via("visit_001", "region_hall", "plant", 51)])
        self.assert_stopped(doc, "local_binding", "local_role_ignores_explicit_selector")

    def test_intent_off_the_route_or_on_an_unknown_visit_stops(self):
        doc = run(["red marker"], intents=[via("visit_001", "region_b", "rug")])
        self.assert_stopped(doc, "route", "local_intent_room_not_on_route")
        doc = run(["red marker"], intents=[via("visit_009", "region_a", "lamp")])
        self.assert_stopped(doc, "input", "local_intent_names_an_unknown_visit")


class DecompositionContractTests(Checks):
    INTENT = [via("visit_001", "region_b", "rug")]

    def mutated(self, change):
        def decompose(self, segment, room):
            doc = planner.LocalBackend.decompose(self, segment, room)
            if segment["region_id"] == "region_b":
                change(doc)
            return doc
        return run(["blue marker"], Override(decompose=decompose), intents=self.INTENT)

    def test_lost_requested_role_or_subtask_is_rejected(self):
        def drop_role(doc):
            doc["roles"].pop(0)
            doc["subtasks"].pop(0)
        self.assert_stopped(self.mutated(drop_role), "decomposition",
                            "requested_local_role_lost")
        self.assert_stopped(self.mutated(lambda d: d["subtasks"].pop(0)), "decomposition",
                            "requested_subtask_lost")

    def test_empty_unrequested_or_out_of_scope_decompositions_are_rejected(self):
        self.assert_stopped(self.mutated(lambda d: d.update(roles=[], subtasks=[])),
                            "decomposition", "empty_decomposition")

        def extra_role(doc):
            doc["roles"].append({"role_id": "role_009", "role_kind": planner.LOCAL_OBJECT,
                                 "intent_id": None, "role_text": "green box"})
        self.assert_stopped(self.mutated(extra_role), "decomposition",
                            "unrequested_local_role")
        self.assert_stopped(self.mutated(lambda d: d["subtasks"][0].update(action="inspect")),
                            "decomposition", "action_outside_navigation_scope")
        self.assert_stopped(self.mutated(lambda d: d["subtasks"].append(dict(d["subtasks"][0]))),
                            "decomposition", "extraneous_repeated_subtask")
        self.assert_stopped(self.mutated(lambda d: d["subtasks"].reverse()),
                            "decomposition", "segment_must_end_with_its_exit_portal")

    def test_two_terminal_roles_are_rejected(self):
        def two_targets(self, segment, room):
            doc = planner.LocalBackend.decompose(self, segment, room)
            doc["roles"].append(dict(doc["roles"][0], role_id="role_002"))
            return doc
        self.assert_stopped(run(["red marker"], Override(decompose=two_targets)),
                            "decomposition", "segment_needs_exactly_one_visit_target_role")


class SkillContractTests(Checks):
    def test_extraneous_or_out_of_scope_skill_steps_are_rejected(self):
        def inspect(self, segment, decomposition, bindings, catalogue):
            out = planner.LocalBackend.match_skills(self, segment, decomposition, bindings,
                                                    catalogue)
            out["steps"].insert(0, {"skill_id": "inspect_object",
                                    "arguments": {"target": "role_001"}})
            return out
        self.assert_stopped(run(["red marker"], Override(match_skills=inspect)),
                            "skill_matching", "skill_outside_navigation_scope")

        def repeat(self, segment, decomposition, bindings, catalogue):
            out = planner.LocalBackend.match_skills(self, segment, decomposition, bindings,
                                                    catalogue)
            out["steps"] = out["steps"] * 2
            return out
        self.assert_stopped(run(["red marker"], Override(match_skills=repeat)),
                            "skill_matching", "steps_must_follow_subtasks_one_to_one")

    def test_unknown_skill_and_portal_as_object_are_rejected(self):
        def bad_skill(self, segment, decomposition, bindings, catalogue):
            return {"steps": [{"skill_id": "teleport", "arguments": {}}]}
        self.assert_stopped(run(["blue marker"], Override(match_skills=bad_skill)),
                            "skill_matching", "skill_not_in_catalogue")

        def portal_as_object(self, segment, decomposition, bindings, catalogue):
            return {"steps": [{"skill_id": "navigate_to_object",
                               "arguments": {"target": "role_001"}}]}
        self.assert_stopped(run(["blue marker"], Override(match_skills=portal_as_object)),
                            "skill_matching", "portal_used_as_scene_object")


class BindingContractTests(Checks):
    def test_exit_must_be_the_routed_portal_never_an_object(self):
        def bind(self, segment, decomposition, room):
            out = planner.LocalBackend.bind_local_roles(self, segment, decomposition, room)
            if segment["kind"] == "exit":
                out["role_001"] = {"status": "bound", "kind": "scene_object", "object_id": 10}
            return out
        doc = run(["blue marker"], Override(bind_local_roles=bind))
        self.assert_stopped(doc, "local_binding", "exit_must_be_the_routed_portal_reference")
        self.assertEqual(doc["evidence"]["handovers"], [])

    def test_terminal_role_is_locked_to_the_global_target(self):
        def bind(self, segment, decomposition, room):
            out = planner.LocalBackend.bind_local_roles(self, segment, decomposition, room)
            if segment["kind"] == "terminal":
                out["role_001"] = {"status": "bound", "kind": "scene_object", "object_id": 21}
            return out
        doc = run(["blue marker"], Override(bind_local_roles=bind))
        self.assert_stopped(doc, "local_binding", "terminal_role_must_be_the_locked_target")
        self.assertEqual(len(doc["evidence"]["handovers"]), 3)


class RevisitTests(Checks):
    def test_revisit_reuses_identity_and_keeps_per_room_stages(self):
        doc = run(["blue marker", "red marker", "blue marker"])
        self.assert_complete(doc)
        visits = doc["plan"]["ordered_planned_visits"]
        self.assertEqual([v["instance_key"] for v in visits],
                         ["object:11", "object:10", "object:11"])
        self.assertTrue(visits[2]["is_revisit"])
        third = doc["evidence"]["visits"][2]
        self.assertEqual(third["binding_identity"], {"reused_from_visit_event_id": "visit_001"})
        self.assertEqual([s["region_id"] for s in third["segments"]],
                         ["region_a", "region_hall", "region_b", "region_c"])
        self.assertTrue(all("decomposition" in s and "local_bindings" in s
                            for s in third["segments"]))

    def test_revisit_drift_stops(self):
        drifted = {"visit_003": {
            "visit_event_id": "visit_003", "status": "bound", "object_id": 21,
            "region_id": "region_c", "candidate_object_ids": [], "candidate_evidence": [],
            "clarification_question": None}}
        doc = run(["blue marker", "red marker", "blue marker"], planner.LocalBackend(drifted))
        self.assert_stopped(doc, "global_binding", "revisit_referent_drift")
        self.assertEqual(len(doc["partial_evidence"]["completed_visits"]), 2)

    def test_local_role_reuse_and_drift_across_visits(self):
        # Same phrase in the same room on a later visit reuses the earlier object.
        intents = [via("visit_001", "region_hall", "plant", 51),
                   via("visit_002", "region_hall", "plant")]
        doc = run(["blue marker", "red marker"], intents=intents)
        self.assert_complete(doc)
        hall2 = [s for s in doc["evidence"]["visits"][1]["segments"]
                 if s["region_id"] == "region_hall"][0]
        self.assertEqual(hall2["local_bindings"]["role_001"]["object_id"], 51)
        self.assertEqual(hall2["local_bindings"]["role_001"]["reused_from_segment_id"],
                         "visit_001/seg_02")
        intents[1]["object_id"] = 50
        self.assert_stopped(run(["blue marker", "red marker"], intents=intents),
                            "local_binding", "local_binding_drift_within_task")


class StopTests(Checks):
    def test_ambiguous_target_stops_with_a_question_and_keeps_earlier_visits(self):
        doc = run(["blue marker", "lamp"])
        self.assert_stopped(doc, "global_binding", "clarification_required")
        self.assertIn("Which one", doc["stop"]["question"])
        self.assertEqual(doc["stop"]["visit_event_id"], "visit_002")
        self.assertEqual([v["object_id"] for v in doc["partial_evidence"]["completed_visits"]],
                         [11])
        self.assertEqual(len(doc["partial_evidence"]["steps_validated_before_stop"]), 4)

    def test_unknown_object_unrecorded_room_and_closed_route(self):
        self.assert_stopped(run(["piano"]), "global_binding", "needs_environment_context")
        self.assert_stopped(run(["vase"]), "global_binding", "needs_environment_context")
        self.assert_stopped(run(["blue marker"], closed=("portal_b_c",)), "route",
                            "needs_environment_context")
        self.assert_stopped(run(["stool"]), "route", "needs_environment_context")

    def test_unsupported_instruction_is_a_parse_stop(self):
        doc = planner.plan_task({"instruction": "Pick up the cup."}, scene(),
                                planner.LocalBackend(), LIBRARY, "region_a")
        self.assert_stopped(doc, "parse", "instruction_outside_supported_grammar")

    def test_backend_exception_is_a_recorded_stop(self):
        def boom(self, segment, room):
            raise RuntimeError("backend down")
        doc = run(["red marker"], Override(decompose=boom))
        self.assert_stopped(doc, "decomposition", "backend_error")
        self.assertIn("RuntimeError", doc["stop"]["detail"])

    def test_external_binding_proposal_is_validated_not_trusted(self):
        wrong_room = {"visit_001": {
            "visit_event_id": "visit_001", "status": "bound", "object_id": 11,
            "region_id": "region_a", "candidate_object_ids": [], "candidate_evidence": [],
            "clarification_question": None}}
        doc = run(["blue marker"], planner.LocalBackend(wrong_room))
        self.assert_stopped(doc, "global_binding", "binding_contract_refused")

    def test_catalogue_without_the_navigation_contract_is_refused(self):
        with self.assertRaises(ValueError):
            planner.catalogue_skills({"skills": LIBRARY["skills"][2:]})


class FakeChat:
    """Injected transport: answers each stage with the local backend's logic."""

    def __init__(self, override=None):
        self.local, self.override = planner.LocalBackend(), override or {}
        self.stages, self.payloads = [], []

    def __call__(self, request, timeout=None, attempts=1, audit=None):
        payload = json.loads(request.data)
        self.payloads.append(payload)
        data = json.loads(payload["messages"][1]["content"])
        stage, given = data["stage"], data["input"]
        self.stages.append(stage)
        if stage in self.override:
            answer = self.override[stage](given)
        elif stage == "bind_target":
            answer = self.local.bind_target(dict(given, object_index={
                "rows": given["object_index"]}))
        elif stage == "decompose":
            answer = self.local.decompose(given["segment"], given["room"])
        elif stage == "bind_local_roles":
            answer = self.local.bind_local_roles(given["segment"], given["decomposition"],
                                                 given["room"])
        else:
            answer = self.local.match_skills(given["segment"], given["decomposition"],
                                             given["bound_roles"], None)
        return {"choices": [{"finish_reason": "stop",
                             "message": {"content": json.dumps(answer)}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


class ModelBackendTests(Checks):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def backend(self, chat, **kw):
        return model_backend.ModelBackend(self.tmp / "run", sender=chat, **kw)

    def test_four_stages_go_through_the_injected_transport_and_are_saved(self):
        chat = FakeChat()
        doc = run(["blue marker"], self.backend(chat),
                  intents=[via("visit_001", "region_b", "rug")])
        self.assert_complete(doc)
        self.assertEqual(chat.stages, ["bind_target"] + ["decompose", "bind_local_roles",
                                                         "match_skills"] * 4)
        self.assertEqual(doc["backend"]["model_requests_made"], 13)
        self.assertEqual(doc["backend"]["transport"], "injected_test_sender")
        saved = sorted(p.name for p in (self.tmp / "run" / "model_requests").iterdir())
        self.assertEqual(saved[0], "001_bind_target")
        request = json.loads((self.tmp / "run" / "model_requests" / "003_bind_local_roles"
                              / "request_payload.json").read_text(encoding="utf-8"))
        self.assertIn(model_backend.INSTRUCTIONS["bind_local_roles"],
                      request["messages"][0]["content"])
        user = json.loads(request["messages"][1]["content"])
        self.assertEqual(user["input"]["room"]["region_id"], "region_a")
        self.assertNotIn("Authorization", json.dumps(request))
        audit = list((self.tmp / "run" / "model_requests" / "001_bind_target"
                      / "llm_response_audit").glob("*_request.json"))
        self.assertEqual(len(audit), 1)

    def test_same_referent_revisit_reuses_the_binding_without_a_model_request(self):
        chat = FakeChat()
        doc = run(["blue marker", "red marker", "blue marker"], self.backend(chat))
        self.assert_complete(doc)
        self.assertEqual(chat.stages.count("bind_target"), 2)
        third = doc["evidence"]["visits"][2]
        self.assertEqual(third["binding_identity"], {"reused_from_visit_event_id": "visit_001"})
        self.assertIn("without a model request", third["global_binding_proposal"]["evidence"])
        self.assertEqual(len(third["segments"]), 4)  # local stages still run per room
        stages = [json.loads(p["messages"][1]["content"])["stage"] for p in chat.payloads]
        self.assertEqual(len(stages), doc["backend"]["model_requests_made"])

    def test_injected_different_revisit_proposal_is_rejected_as_drift(self):
        drifted = {"visit_003": {
            "visit_event_id": "visit_003", "status": "bound", "object_id": 21,
            "region_id": "region_c", "candidate_object_ids": [], "candidate_evidence": [],
            "clarification_question": None}}
        doc = run(["blue marker", "red marker", "blue marker"],
                  self.backend(FakeChat(), recorded_bindings=drifted))
        self.assert_stopped(doc, "global_binding", "revisit_referent_drift")

    def test_model_answers_pass_the_same_checks(self):
        chat = FakeChat({"decompose": lambda given: {
            "local_instruction": given["segment"]["local_instruction"], "roles": [],
            "subtasks": []}})
        self.assert_stopped(run(["red marker"], self.backend(chat)), "decomposition",
                            "empty_decomposition")

    def test_request_cap_and_missing_key_stop_without_network(self):
        doc = run(["blue marker"], self.backend(FakeChat(), max_requests=3))
        self.assert_stopped(doc, "model", "model_request_cap_reached")
        with patch.dict(os.environ, {"NO_SUCH_KEY_ENV": ""}):
            backend = model_backend.ModelBackend(self.tmp / "nokey", api_key_env="NO_SUCH_KEY_ENV")
            doc = run(["red marker"], backend)
        self.assert_stopped(doc, "global_binding", "backend_error")
        self.assertEqual(doc["backend"]["model_requests_made"], 0)


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        data = scene()
        (self.tmp / "scene").mkdir()
        (self.tmp / "scene" / "scene_graph.json").write_text(json.dumps(data["nodes"]))
        (self.tmp / "scene" / "scene_graph_edges.json").write_text(json.dumps(data["edges"]))
        (self.tmp / "overlay.json").write_text(json.dumps(data["overlay"]))
        (self.tmp / "library.json").write_text(json.dumps(LIBRARY))

    def tearDown(self):
        self._tmp.cleanup()

    def cli(self, out, *extra):
        argv = ["--scene-dir", self.tmp / "scene", "--overlay", self.tmp / "overlay.json",
                "--skill-library", self.tmp / "library.json", "--start-region", "region_a",
                "--out-dir", out] + list(extra)
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            return cli.main([str(a) for a in argv])

    def test_instruction_with_a_local_stop_runs_end_to_end(self):
        out = self.tmp / "run"
        instruction = ("First, go to the red marker; then go to the blue marker; "
                       "finally, return to the red marker.")
        self.assertEqual(self.cli(out, "--instruction", instruction,
                                  "--via", "visit_002@region_b=rug"), 0)
        doc = json.loads((out / "engineering_plan.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["artifact_completeness"], "complete")
        # visit_001: 1 step; visit_002: 4 rooms + the rug; visit_003: 4 rooms.
        self.assertEqual(doc["plan"]["step_count"], 10)
        self.assertIn("skill_library", doc["input_sha256"])
        self.assertTrue((out / "segment_evidence.json").is_file())
        self.assertEqual(self.cli(out, "--visit", "red marker"), 2)  # out-dir exists

    def test_stop_writes_a_null_plan(self):
        out = self.tmp / "stop"
        self.assertEqual(self.cli(out, "--visit", "lamp"), 3)
        doc = json.loads((out / "engineering_plan.json").read_text(encoding="utf-8"))
        self.assertIsNone(doc["plan"])
        self.assertEqual(doc["stop"]["stop_reason"], "clarification_required")

    def test_model_backend_needs_explicit_paid_opt_in_and_writes_nothing(self):
        out = self.tmp / "paid"
        self.assertEqual(self.cli(out, "--visit", "red marker", "--backend", "model"), 2)
        self.assertFalse(out.exists())
        with patch.dict(os.environ, {"NO_SUCH_KEY_ENV": ""}):
            self.assertEqual(self.cli(out, "--visit", "red marker", "--backend", "model",
                                      "--acknowledge-paid-api",
                                      "--api-key-env", "NO_SUCH_KEY_ENV"), 2)
        self.assertFalse(out.exists())
        self.assertEqual(self.cli(out, "--visit", "red marker", "--via", "bad"), 2)


class Scene200Tests(Checks):
    def test_scene200_visits_are_planned_room_by_room(self):
        if not (cli.DEFAULT_OVERLAY.is_file() and cli.DEFAULT_LIBRARY.is_file()):
            self.skipTest("scene200 evidence or v0.3.2 catalogue not present (not observed)")
        data = cli.load_scene(cli.DEFAULT_SCENE, cli.DEFAULT_OVERLAY)
        library = cli.read_json(cli.DEFAULT_LIBRARY)
        doc = planner.plan_task(
            {"visits": ["rectangular table", "workbench", "rectangular table"],
             "local_intents": [via("visit_001", "region_hallway", "bench")]}, data,
            planner.LocalBackend(), library, "region_exhibition_room_3")
        self.assert_complete(doc)
        steps = doc["plan"]["ordered_steps"]
        self.assertEqual([s["region_id"] for s in steps],
                         ["region_exhibition_room_3", "region_hallway", "region_hallway",
                          "region_office", "region_office", "region_storage",
                          "region_storage", "region_office"])
        targets = [s["arguments"]["target"]["object_id"] for s in steps
                   if s["skill_id"] == "navigate_to_object"]
        self.assertEqual(targets, [18, 133, 165, 133])


if __name__ == "__main__":
    unittest.main()
