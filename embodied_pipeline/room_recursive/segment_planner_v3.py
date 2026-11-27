"""Opt-in room-recursive planning v3: per-room segments for every visit.

What changes against v1/v2. The older runners bind a visit's target and then
decompose and skill-match once, in the target room only; the rooms crossed on the
way are loaded but never planned in. Here every visit is planned room by room:

1. global bind: only the current target's identity and its recorded room
   (``room_plan.validate_current_binding``). No background or later role is bound.
   A revisit of the same referent must keep the same-task identity, else it stops.
2. route: ``room_plan.plan_leg`` (BFS over recorded overlay connections).
3. for the start room, each transit room and the target room, in order:
   load that room's slice (``room_slice.slice_for_room``) -> build a scoped room
   payload (current-room nodes with geometry, induced edges, the room's portals) ->
   decompose the local segment -> bind the local roles -> match catalogue skills.
   The exit role of a non-final room binds to a topology portal reference (never an
   invented object), the terminal role is locked to the globally bound target, and
   a user-requested local role (``local_intents``, e.g. "go by the bench in the
   hallway on the way") may only bind an active node of that same room.
4. only after a segment validates is a symbolic handover to the next room recorded.

Any ambiguity, missing information or failed check stops the whole task: the root
engineering JSON has ``plan: null`` and keeps the partial evidence. Nothing here
executes, measures or verifies robot motion; portals keep unknown traversability.

The stages run behind a small duck-typed backend (``bind_target(request)``,
``decompose(segment, room)``, ``bind_local_roles(segment, decomposition, room)``,
``match_skills(segment, decomposition, bindings, catalogue)``). ``LocalBackend`` is a
deterministic local implementation (exact normalized label matching or an explicit
object selector, structural decomposition); it is not a model and not semantic
understanding. ``segment_model_backend_v3.ModelBackend`` is the optional model-backed
implementation. Every backend answer passes the same program checks and is never
repaired.
"""

import copy
import hashlib
import json

from . import room_plan, room_slice

VERSION = "room_recursive_segment_planner_v3"
PLAN_VERSION = "room_recursive_segment_plan_v3"
EXIT, TERMINAL, LOCAL_OBJECT = "exit_portal", "visit_target", "local_object"
ROLE_KINDS = (EXIT, TERMINAL, LOCAL_OBJECT)
PORTAL_REFERENCE = "topology_portal_reference"
EXIT_SKILL, TARGET_SKILL = "navigate_to_location", "navigate_to_object"
#: Segment kinds. ``local_stop`` (a --via stop planned as its own node) is used only by
#: the node-by-node runner v4; the v3 aggregate planner never produces it.
SEGMENT_KINDS = ("exit", "terminal", "local_stop")
#: Navigation-only scope: the only subtask action and the only skills a plan may use.
NAVIGATION_ACTION = "navigate"
NAVIGATION_SKILLS = (EXIT_SKILL, TARGET_SKILL)
REQUIRED_SKILL_PARAMETERS = {EXIT_SKILL: ("destination", "location"),
                             TARGET_SKILL: ("target", "scene_element")}
UNRESOLVED = ("ambiguous", "needs_environment_context")
NODE_FIELDS = ("id", "object_tag", "caption", "bbox_center", "bbox_extent")
#: Kept only when the source supplies them, so unverified annotations stay visible.
OPTIONAL_NODE_FIELDS = ("semantic_status", "uncertainty_reason", "instance_identity_verified")
OPTIONAL_EDGE_FIELDS = ("evidence_source", "evidence", "verified", "physics_verified",
                        "uncertainty_reason")


class SegmentStop(Exception):
    """Controlled stop: the whole task stops; the stage and reason are recorded."""

    def __init__(self, stage, reason, detail=None, question=None):
        super().__init__(reason)
        self.stage, self.reason, self.detail, self.question = stage, reason, detail, question

    def document(self):
        return {"stage": self.stage, "stop_reason": self.reason, "detail": self.detail,
                "question": self.question}


def sha256_json(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def catalogue_skills(library):
    """Index the catalogue and check the two navigation skills keep their contract."""
    catalogue = {skill["skill_id"]: skill for skill in library["skills"]}
    for skill_id, (name, kind) in REQUIRED_SKILL_PARAMETERS.items():
        params = {p["name"]: p for p in (catalogue.get(skill_id) or {}).get("parameters", [])}
        if params.get(name, {}).get("type") != kind:
            raise ValueError("Skill catalogue lacks %s(%s: %s)" % (skill_id, name, kind))
    return catalogue


def portal_reference(overlay, portal_id):
    for connection in overlay["connections"]:
        if connection["portal_id"] == portal_id:
            return {"kind": PORTAL_REFERENCE, "portal_id": portal_id,
                    "regions": list(connection["regions"]),
                    "door_state": connection.get("door_state", "unknown"),
                    "traversability": "unknown", "is_scene_object": False,
                    "pose_available": False}
    raise SegmentStop("route", "unknown_portal", portal_id)


def phrase_key(text):
    key = room_plan.normalize(text)
    return key[4:] if key.startswith("the ") else key


def room_payload(room, overlay):
    """Scoped payload for one room: its nodes with geometry, induced edges and portals.

    A node without an ``active`` field is active (existing absent-active policy); an
    explicit false stays false. Source verification/uncertainty flags are kept when
    supplied. Overlay ids with no scene node are excluded and listed.
    """
    region_id = room["region_id"]
    wanted = set(room["current_room_node_ids"])
    nodes = []
    for node in room["nodes"]:
        if node.get("id") not in wanted:
            continue
        row = {key: node.get(key) for key in NODE_FIELDS}
        row["active"] = node.get("active", True)
        row.update({key: node[key] for key in OPTIONAL_NODE_FIELDS if key in node})
        nodes.append(row)
    present = {node["id"] for node in nodes}
    edges = []
    for e in room["edges"]:
        if e.get("source") in present and e.get("target") in present:
            row = {"source": e.get("source"), "target": e.get("target"),
                   "relation": e.get("relation")}
            row.update({key: e[key] for key in OPTIONAL_EDGE_FIELDS if key in e})
            edges.append(row)
    portals = [{"portal_id": c["portal_id"], "regions": list(c["regions"]),
                "door_state": c.get("door_state", "unknown"), "traversability": "unknown"}
               for c in overlay["connections"] if region_id in c["regions"]]
    return {"region_id": region_id, "nodes": nodes, "edges": edges, "portals": portals,
            "coordinate_frame": overlay.get("coordinate_frame"),
            "length_unit": overlay.get("length_unit"),
            "overlay_ids_without_scene_node": sorted(wanted - present),
            "unknown_region_nodes_excluded": len(room["unknown_region_node_ids_retained"]),
            "scope": "current room only; geometry and relations are source annotations"}


# --------------------------------------------------------------------------- local backend

class LocalBackend:
    """Deterministic local stand-in for the four stages. Not a model.

    bind_target binds only an exact (case/punctuation-insensitive) label match among
    active objects; several matches are ambiguity and none is missing environment
    information. A revisit reuses the same-task binding. Local roles bind the
    intent's explicit object selector, else an earlier same-task binding of the same
    phrase in this room, else an exact label match among active current-room nodes.
    ``recorded_bindings`` optionally supplies external global binding proposals per
    visit_event_id; they are validated exactly like local ones.
    """

    name = "local_deterministic_v3"
    is_model = False

    def __init__(self, recorded_bindings=None):
        self.recorded_bindings = dict(recorded_bindings or {})

    def bind_target(self, request):
        visit = request["visit"]
        if visit["visit_event_id"] in self.recorded_bindings:
            return copy.deepcopy(self.recorded_bindings[visit["visit_event_id"]])
        base = {"visit_event_id": visit["visit_event_id"], "candidate_object_ids": [],
                "candidate_evidence": [], "evidence": "exact object_tag match only"}
        prior = request.get("same_task_prior_binding")
        if prior:
            return {**base, "status": "bound", "object_id": prior["object_id"],
                    "region_id": prior["region_id"], "clarification_question": None,
                    "evidence": "same referent as " + prior["visit_event_id"]}
        key = phrase_key(visit["phrase"])
        rows = [row for row in request["object_index"]["rows"]
                if row.get("active", True) is True and phrase_key(row["object_tag"]) == key]
        if len(rows) == 1:
            row = rows[0]
            region = row["region_id"] if row["region_status"] == "assigned" else None
            question = None if region else (
                "Which room is the %s in? Its room is not recorded." % visit["phrase"])
            return {**base, "status": "bound", "object_id": row["object_id"],
                    "region_id": region, "clarification_question": question}
        if len(rows) > 1:
            rooms = sorted({str(row["region_id"]) for row in rows})
            return {**base, "status": "ambiguous", "object_id": None, "region_id": None,
                    "candidate_object_ids": [row["object_id"] for row in rows],
                    "candidate_evidence": [{"object_id": row["object_id"]} for row in rows],
                    "clarification_question": (
                        "%d objects are labelled '%s' (rooms: %s). Which one do you mean?"
                        % (len(rows), visit["phrase"], ", ".join(rooms)))}
        return {**base, "status": "needs_environment_context", "object_id": None,
                "region_id": None,
                "clarification_question": ("I found no object labelled '%s' in the supplied "
                                           "scene. Which object do you mean?" % visit["phrase"])}

    def decompose(self, segment, room):
        roles, subtasks = [], []
        for intent in segment["local_intents"]:
            roles.append({"role_id": "role_%03d" % (len(roles) + 1),
                          "role_kind": LOCAL_OBJECT, "intent_id": intent["intent_id"],
                          "role_text": intent["phrase"]})
        if segment["kind"] == "exit":
            roles.append({"role_id": "role_%03d" % (len(roles) + 1), "role_kind": EXIT,
                          "role_text": "the exit from %s toward %s"
                                       % (segment["region_id"], segment["next_region_id"])})
        elif segment["kind"] == "terminal":
            roles.append({"role_id": "role_%03d" % (len(roles) + 1), "role_kind": TERMINAL,
                          "role_text": room_plan.role_text_for(
                              segment["phrase"], segment["phrase_grammar"])})
        for role in roles:
            subtasks.append({"subtask_id": "st_%03d" % (len(subtasks) + 1),
                             "action": NAVIGATION_ACTION, "role_ids": [role["role_id"]]})
        return {"local_instruction": segment["local_instruction"], "roles": roles,
                "subtasks": subtasks}

    def bind_local_roles(self, segment, decomposition, room):
        intents = {i["intent_id"]: i for i in segment["local_intents"]}
        prior = {phrase_key(p["phrase"]): p for p in segment["prior_local_bindings"]}
        bindings = {}
        for role in decomposition["roles"]:
            if role["role_kind"] == EXIT:
                bindings[role["role_id"]] = {"status": "bound", "kind": PORTAL_REFERENCE,
                                             "portal_id": segment["exit_portal_id"]}
            elif role["role_kind"] == TERMINAL:
                bindings[role["role_id"]] = {"status": "bound", "kind": "scene_object",
                                             "object_id": segment["locked_target_id"]}
            else:
                bindings[role["role_id"]] = self._ground(
                    role, intents.get(role.get("intent_id")), prior, room)
        return bindings

    @staticmethod
    def _ground(role, intent, prior, room):
        key = phrase_key(role["role_text"])
        if intent and intent.get("object_id") is not None:
            return {"status": "bound", "kind": "scene_object", "object_id": intent["object_id"],
                    "candidate_object_ids": [], "basis": "explicit_object_selector"}
        if key in prior:
            return {"status": "bound", "kind": "scene_object",
                    "object_id": prior[key]["object_id"], "candidate_object_ids": [],
                    "basis": "same_task_binding_reused"}
        ids = [n["id"] for n in room["nodes"]
               if n.get("active") is True and phrase_key(n.get("object_tag") or "") == key]
        if len(ids) == 1:
            return {"status": "bound", "kind": "scene_object", "object_id": ids[0],
                    "candidate_object_ids": ids, "basis": "exact_label_in_current_room"}
        if ids:
            return {"status": "ambiguous", "object_id": None, "candidate_object_ids": ids,
                    "clarification_question": (
                        "%d objects in %s are labelled '%s'. Which one should I go by?"
                        % (len(ids), room["region_id"], role["role_text"]))}
        return {"status": "needs_environment_context", "object_id": None,
                "candidate_object_ids": [],
                "clarification_question": ("I found no active object labelled '%s' in %s. "
                                           "Which object do you mean?"
                                           % (role["role_text"], room["region_id"]))}

    def match_skills(self, segment, decomposition, bindings, catalogue):
        kinds = {role["role_id"]: role["role_kind"] for role in decomposition["roles"]}
        steps = []
        for subtask in decomposition["subtasks"]:
            for role_id in subtask["role_ids"]:
                if kinds[role_id] == EXIT:
                    steps.append({"skill_id": EXIT_SKILL,
                                  "arguments": {"destination": role_id}})
                else:
                    steps.append({"skill_id": TARGET_SKILL, "arguments": {"target": role_id}})
        return {"steps": steps}


# --------------------------------------------------------------------------- checks

def check_decomposition(document, segment):
    if not isinstance(document, dict) or not isinstance(document.get("roles"), list) \
            or not isinstance(document.get("subtasks"), list):
        raise SegmentStop("decomposition", "malformed_decomposition")
    if not document["roles"] or not document["subtasks"]:
        raise SegmentStop("decomposition", "empty_decomposition")
    if document.get("local_instruction") != segment["local_instruction"]:
        raise SegmentStop("decomposition", "local_instruction_changed")
    roles = document["roles"]
    if not all(isinstance(role, dict) for role in roles):
        raise SegmentStop("decomposition", "malformed_decomposition")
    ids = [role.get("role_id") for role in roles]
    if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        raise SegmentStop("decomposition", "role_ids_missing_or_duplicated")
    kinds = [role.get("role_kind") for role in roles]
    if any(kind not in ROLE_KINDS for kind in kinds):
        raise SegmentStop("decomposition", "unknown_role_kind")
    if segment["kind"] == "local_stop":
        wanted = LOCAL_OBJECT
        if EXIT in kinds or TERMINAL in kinds:
            raise SegmentStop("decomposition", "local_stop_node_has_no_exit_or_target_role")
    else:
        wanted = EXIT if segment["kind"] == "exit" else TERMINAL
        other = TERMINAL if wanted == EXIT else EXIT
        if kinds.count(wanted) != 1 or other in kinds:
            raise SegmentStop("decomposition", "segment_needs_exactly_one_%s_role" % wanted)
    # Every requested local role must survive, and no unrequested one may appear.
    local = [role for role in roles if role["role_kind"] == LOCAL_OBJECT]
    requested = {i["intent_id"]: phrase_key(i["phrase"]) for i in segment["local_intents"]}
    seen = {}
    for role in local:
        intent_id = role.get("intent_id")
        if intent_id not in requested:
            raise SegmentStop("decomposition", "unrequested_local_role", role["role_id"])
        if phrase_key(str(role.get("role_text") or "")) != requested[intent_id]:
            raise SegmentStop("decomposition", "local_role_text_changed", role["role_id"])
        if intent_id in seen:
            raise SegmentStop("decomposition", "local_role_duplicated", intent_id)
        seen[intent_id] = role["role_id"]
    lost = sorted(set(requested) - set(seen))
    if lost:
        raise SegmentStop("decomposition", "requested_local_role_lost", lost)
    covered = []
    for subtask in document["subtasks"]:
        if not isinstance(subtask, dict):
            raise SegmentStop("decomposition", "malformed_decomposition")
        if subtask.get("action") != NAVIGATION_ACTION:
            raise SegmentStop("decomposition", "action_outside_navigation_scope",
                              subtask.get("action"))
        role_ids = subtask.get("role_ids")
        if not isinstance(role_ids, list) or len(role_ids) != 1:
            raise SegmentStop("decomposition", "subtask_needs_exactly_one_role",
                              subtask.get("subtask_id"))
        if role_ids[0] not in ids:
            raise SegmentStop("decomposition", "subtask_refers_to_unknown_role", role_ids[0])
        covered.append(role_ids[0])
    if len(set(covered)) != len(covered):
        raise SegmentStop("decomposition", "extraneous_repeated_subtask")
    if set(covered) != set(ids):
        raise SegmentStop("decomposition", "requested_subtask_lost",
                          sorted(set(ids) - set(covered)))
    final_role = covered[-1]
    if kinds[ids.index(final_role)] != wanted:
        raise SegmentStop("decomposition", "segment_must_end_with_its_%s" % wanted)
    return {"passed": True, "role_ids": ids, "role_kinds": kinds, "subtask_role_order": covered}


def check_local_bindings(bindings, decomposition, segment, room):
    roles = {role["role_id"]: role for role in decomposition["roles"]}
    if not isinstance(bindings, dict) or set(bindings) != set(roles):
        raise SegmentStop("local_binding", "every_local_role_needs_exactly_one_binding")
    active = {node["id"]: node for node in room["nodes"] if node.get("active") is True}
    intents = {i["intent_id"]: i for i in segment["local_intents"]}
    prior = {phrase_key(p["phrase"]): p for p in segment["prior_local_bindings"]}
    resolved = {}
    for role_id in roles:  # decomposition order
        binding, role = bindings[role_id], roles[role_id]
        kind = role["role_kind"]
        if not isinstance(binding, dict):
            raise SegmentStop("local_binding", "malformed_local_binding", role_id)
        if binding.get("status") in UNRESOLVED:
            raise SegmentStop("local_binding", binding["status"],
                              {"role_id": role_id, "role_text": role.get("role_text"),
                               "candidate_object_ids": binding.get("candidate_object_ids")},
                              binding.get("clarification_question"))
        if binding.get("status") != "bound":
            raise SegmentStop("local_binding", "local_binding_status_not_bound", role_id)
        if kind == EXIT:
            if (binding.get("kind") != PORTAL_REFERENCE
                    or binding.get("portal_id") != segment["exit_portal_id"]):
                raise SegmentStop("local_binding", "exit_must_be_the_routed_portal_reference",
                                  role_id)
            resolved[role_id] = {**segment["exit_portal"], "role_kind": kind}
            continue
        value = binding.get("object_id")
        if kind == TERMINAL:
            if value != segment["locked_target_id"]:
                raise SegmentStop("local_binding", "terminal_role_must_be_the_locked_target",
                                  role_id)
            if value not in active:
                raise SegmentStop("local_binding", "locked_target_not_in_loaded_room", role_id)
            resolved[role_id] = {"kind": "scene_object", "object_id": value,
                                 "role_kind": kind, "basis": "locked_global_binding"}
            continue
        if type(value) is not int or value not in active:
            raise SegmentStop("local_binding",
                              "local_role_must_bind_an_active_current_room_node", role_id)
        if value == segment["locked_target_id"]:
            raise SegmentStop("local_binding", "local_role_must_not_be_the_visit_target",
                              role_id)
        intent = intents[role["intent_id"]]
        if intent.get("object_id") is not None and value != intent["object_id"]:
            raise SegmentStop("local_binding", "local_role_ignores_explicit_selector", role_id)
        earlier = prior.get(phrase_key(role["role_text"]))
        if earlier and earlier["object_id"] != value:
            raise SegmentStop("local_binding", "local_binding_drift_within_task",
                              {"role_id": role_id, "earlier": earlier, "now": value})
        node = active[value]
        resolved[role_id] = {
            "kind": "scene_object", "object_id": value, "role_kind": kind,
            "intent_id": role["intent_id"], "object_tag": node.get("object_tag"),
            "basis": binding.get("basis") or "backend_proposal_current_room_node",
            "label_equals_phrase": phrase_key(node.get("object_tag") or "")
            == phrase_key(role["role_text"]),
            "reused_from_segment_id": earlier["segment_id"] if earlier else None}
    return resolved


def check_skills(proposal, resolved, decomposition_check, segment, catalogue):
    steps = proposal.get("steps") if isinstance(proposal, dict) else None
    if not isinstance(steps, list) or not steps:
        raise SegmentStop("skill_matching", "no_steps")
    out, used = [], []
    for step in steps:
        skill = catalogue.get(step.get("skill_id")) if isinstance(step, dict) else None
        if skill is None:
            raise SegmentStop("skill_matching", "skill_not_in_catalogue",
                              step.get("skill_id") if isinstance(step, dict) else None)
        if skill["skill_id"] not in NAVIGATION_SKILLS:
            raise SegmentStop("skill_matching", "skill_outside_navigation_scope",
                              skill["skill_id"])
        params = {param["name"]: param for param in skill["parameters"]}
        arguments = step.get("arguments")
        if not isinstance(arguments, dict) or not set(arguments) <= set(params):
            raise SegmentStop("skill_matching", "unknown_skill_parameter", skill["skill_id"])
        missing = [n for n, p in params.items() if p.get("required") and n not in arguments]
        if missing:
            raise SegmentStop("skill_matching", "required_parameter_missing", missing)
        bound = {}
        for name, value in arguments.items():
            kind = params[name]["type"]
            if kind in ("scene_element", "location"):
                if value not in resolved:
                    raise SegmentStop("skill_matching", "argument_is_not_a_bound_local_role",
                                      [skill["skill_id"], name])
                target = resolved[value]
                if kind == "scene_element" and target["kind"] != "scene_object":
                    raise SegmentStop("skill_matching", "portal_used_as_scene_object", name)
                if kind == "location" and target["kind"] != PORTAL_REFERENCE:
                    raise SegmentStop("skill_matching", "object_used_as_exit_location", name)
                bound[name] = {"role_id": value, **target}
                used.append(value)
            else:
                raise SegmentStop("skill_matching", "unrequested_parameter_value",
                                  [skill["skill_id"], name])
        out.append({"skill_id": skill["skill_id"], "arguments": bound})
    if used != decomposition_check["subtask_role_order"]:
        raise SegmentStop("skill_matching", "steps_must_follow_subtasks_one_to_one",
                          {"steps": used, "subtasks": decomposition_check["subtask_role_order"]})
    last = out[-1]
    if segment["kind"] == "exit":
        ok = (last["skill_id"] == EXIT_SKILL
              and last["arguments"]["destination"].get("portal_id") == segment["exit_portal_id"])
    elif segment["kind"] == "local_stop":
        ok = (last["skill_id"] == TARGET_SKILL
              and last["arguments"]["target"].get("role_kind") == LOCAL_OBJECT)
    else:
        ok = (last["skill_id"] == TARGET_SKILL
              and last["arguments"]["target"].get("object_id") == segment["locked_target_id"])
    if not ok:
        raise SegmentStop("skill_matching", "segment_must_end_at_its_exit_or_locked_target")
    return out


# --------------------------------------------------------------------------- planner

def skeleton_from(instruction=None, phrases=None, start_region=None):
    """Controlled global template, or an explicit ordered phrase list."""
    if instruction is not None:
        return room_plan.task_skeleton(instruction, start_region)
    phrases = list(phrases or [])
    if not phrases:
        raise room_plan.PlanRefused("No visits supplied")
    return {"plan_version": room_plan.PLAN_VERSION, "task_class": room_plan.TASK_CLASS,
            "capability": room_plan.assert_navigation_only(phrases),
            "original_instruction": "; ".join("go to the " + p for p in phrases) + ".",
            "instruction_source": "explicit_ordered_visit_list",
            "parsed_phrases": phrases, "start_region": start_region,
            "start_region_basis": "scenario_assumption_not_observation",
            "skeleton": room_plan.visit_skeleton(phrases), "reference_files_consulted": False,
            "target_bindings_precomputed": False}


def normalise_intents(raw, visits, regions):
    """User-requested local navigation intents: {visit_event_id, region_id, phrase,
    object_id?}. Returned per (visit_event_id, region_id), in input order."""
    visit_ids = {visit["visit_event_id"] for visit in visits}
    grouped = {}
    for number, item in enumerate(raw or [], 1):
        if not isinstance(item, dict) or not set(item) <= {
                "visit_event_id", "region_id", "phrase", "object_id"}:
            raise SegmentStop("input", "malformed_local_intent", number)
        phrase = item.get("phrase")
        selector = item.get("object_id")
        if item.get("visit_event_id") not in visit_ids:
            raise SegmentStop("input", "local_intent_names_an_unknown_visit", item)
        if item.get("region_id") not in regions:
            raise SegmentStop("input", "local_intent_names_an_unknown_region", item)
        if not isinstance(phrase, str) or not phrase_key(phrase):
            raise SegmentStop("input", "local_intent_needs_a_phrase", item)
        if selector is not None and type(selector) is not int:
            raise SegmentStop("input", "local_intent_selector_must_be_an_integer", item)
        intent = {"intent_id": "intent_%03d" % number, "phrase": phrase.strip(),
                  "object_id": selector}
        grouped.setdefault((item["visit_event_id"], item["region_id"]), []).append(intent)
    return grouped


def plan_task(task, scene, backend, library, start_region):
    """Plan one task. Returns the engineering document plus per-stage evidence.

    ``scene`` = {"nodes", "edges", "overlay", "hashes"}. Never raises for a controlled
    stop; unexpected backend exceptions are recorded as a stop with their type.
    """
    nodes, edges, overlay = scene["nodes"], scene["edges"], scene["overlay"]
    catalogue = catalogue_skills(library)
    regions = {row["region_id"] for row in overlay["regions"]}
    index = room_slice.global_light_index(nodes, overlay)
    evidence = {"visits": [], "handovers": []}
    steps, planned_visits, stop = [], [], None
    referents, local_memory = {}, {}
    current_room = start_region
    try:
        if start_region not in regions:
            raise SegmentStop("input", "start_region_not_in_overlay", start_region)
        try:
            skeleton = skeleton_from(task.get("instruction"), task.get("visits"), start_region)
        except room_plan.PlanRefused as exc:
            raise SegmentStop("parse", "instruction_outside_supported_grammar", str(exc))
        visits = skeleton["skeleton"]["visits"]
        intents = normalise_intents(task.get("local_intents"), visits, regions)
        for visit in visits:
            record = {"visit_event_id": visit["visit_event_id"], "ordinal": visit["ordinal"],
                      "phrase": visit["phrase"], "is_revisit": visit["is_revisit"],
                      "first_visit_event_id": visit["first_visit_event_id"], "segments": []}
            evidence["visits"].append(record)
            prior = referents.get(visit["first_visit_event_id"]) if visit["is_revisit"] else None
            request = {"visit": visit, "original_instruction": skeleton["original_instruction"],
                       "object_index": index, "current_symbolic_room": current_room,
                       "completed_symbolic_visits": copy.deepcopy(planned_visits),
                       "same_task_prior_binding": copy.deepcopy(prior),
                       "binds_only": "current target identity and its room"}
            proposal = _call(backend.bind_target, "global_binding", request)
            record["global_binding_proposal"] = proposal
            try:
                resolution = room_plan.validate_current_binding(proposal, visit, nodes, overlay)
            except room_plan.PlanRefused as exc:
                raise SegmentStop("global_binding", "binding_contract_refused", str(exc))
            record["global_binding"] = {k: v for k, v in resolution.items()
                                        if k != "model_proposal"}
            if resolution["stop"]:
                raise SegmentStop("global_binding", resolution["stop_reason"],
                                  resolution.get("detail"), resolution.get("question"))
            target, target_room = resolution["object_id"], resolution["region_id"]
            if prior is not None and (prior["object_id"], prior["region_id"]) != (
                    target, target_room):
                raise SegmentStop("global_binding", "revisit_referent_drift",
                                  {"first": prior, "now": {"object_id": target,
                                                           "region_id": target_room}})
            record["binding_identity"] = (
                {"reused_from_visit_event_id": prior["visit_event_id"]} if prior
                else {"first_binding_of_referent": True})
            leg = room_plan.plan_leg(overlay, current_room, target_room)
            record["leg"] = leg
            if leg["stop"]:
                raise SegmentStop("route", leg["stop_reason"], leg.get("detail"))
            path = leg["path_regions"]
            if len(set(path)) != len(path):
                raise SegmentStop("route", "room_repeated_within_one_visit")
            off_route = sorted(region for (visit_id, region) in intents
                               if visit_id == visit["visit_event_id"] and region not in path)
            if off_route:
                raise SegmentStop("route", "local_intent_room_not_on_route", off_route,
                                  "The requested stop in %s is not on the recorded route for "
                                  "this visit. Should the route go through it?" % off_route[0])
            record["legacy_v2_comparison"] = {
                "decomposed_rooms": [path[-1]],
                "rooms_crossed_without_local_planning": path[:-1],
                "note": "v1/v2 decompose only in the target room; kept as separate runners."}
            for position, region_id in enumerate(path):
                final = position == len(path) - 1
                segment = _segment(visit, position, path, leg, region_id, target, overlay,
                                   intents.get((visit["visit_event_id"], region_id), []),
                                   local_memory.get(region_id, {}))
                seg_record = {"segment_id": segment["segment_id"], "region_id": region_id,
                              "kind": segment["kind"], "room_position": segment["room_position"],
                              "local_intents": segment["local_intents"], "completed": False}
                record["segments"].append(seg_record)
                room = room_payload(room_slice.slice_for_room(nodes, edges, overlay, region_id),
                                    overlay)
                seg_record["room_payload"] = {
                    "sha256": sha256_json(room), "node_count": len(room["nodes"]),
                    "edge_count": len(room["edges"]),
                    "portal_ids": [p["portal_id"] for p in room["portals"]],
                    "overlay_ids_without_scene_node": room["overlay_ids_without_scene_node"]}
                decomposition = _call(backend.decompose, "decomposition",
                                      copy.deepcopy(segment), copy.deepcopy(room))
                seg_record["decomposition"] = decomposition
                check = check_decomposition(decomposition, segment)
                seg_record["decomposition_check"] = check
                bindings = _call(backend.bind_local_roles, "local_binding",
                                 copy.deepcopy(segment), copy.deepcopy(decomposition),
                                 copy.deepcopy(room))
                seg_record["local_binding_proposal"] = bindings
                resolved = check_local_bindings(bindings, decomposition, segment, room)
                seg_record["local_bindings"] = resolved
                proposal = _call(backend.match_skills, "skill_matching", copy.deepcopy(segment),
                                 copy.deepcopy(decomposition), copy.deepcopy(resolved),
                                 copy.deepcopy(catalogue))
                seg_record["skill_proposal"] = proposal
                matched = check_skills(proposal, resolved, check, segment, catalogue)
                for step in matched:
                    step_id = "step_%03d" % (len(steps) + 1)
                    steps.append({"step_id": step_id,
                                  "depends_on": [steps[-1]["step_id"]] if steps else [],
                                  "visit_event_id": visit["visit_event_id"],
                                  "visit_ordinal": visit["ordinal"],
                                  "segment_id": segment["segment_id"],
                                  "region_id": region_id, **step})
                seg_record.update(completed=True,
                                  step_ids=[s["step_id"] for s in steps[-len(matched):]])
                for binding in resolved.values():
                    if binding["role_kind"] == LOCAL_OBJECT:
                        local_memory.setdefault(region_id, {}).setdefault(
                            phrase_key(binding_phrase(decomposition, binding)),
                            {"phrase": binding_phrase(decomposition, binding),
                             "object_id": binding["object_id"],
                             "segment_id": segment["segment_id"]})
                if not final:
                    evidence["handovers"].append({
                        "event": "symbolic_room_handover", "visit_event_id":
                        visit["visit_event_id"], "after_segment_id": segment["segment_id"],
                        "after_step_id": steps[-1]["step_id"], "from_region": region_id,
                        "to_region": path[position + 1],
                        "portal_id": segment["exit_portal_id"],
                        "allowed_because": "segment_validated",
                        "physical_crossing_verified": False})
                    current_room = path[position + 1]
            current_room = target_room
            referents.setdefault(visit["first_visit_event_id"] or visit["visit_event_id"], {
                "visit_event_id": visit["visit_event_id"], "object_id": target,
                "region_id": target_room})
            planned_visits.append({
                "visit_event_id": visit["visit_event_id"], "ordinal": visit["ordinal"],
                "object_id": target, "object_tag": resolution.get("object_tag"),
                "region_id": target_room, "instance_key": "object:%d" % target,
                "is_revisit": visit["is_revisit"],
                "first_visit_event_id": visit["first_visit_event_id"],
                "rooms_planned": path})
    except SegmentStop as exc:
        stop = exc.document()
    except Exception as exc:  # pragma: no cover - recorded, never swallowed silently
        stop = {"stage": "internal", "stop_reason": "unexpected_error",
                "detail": type(exc).__name__ + ": " + str(exc)[:300], "question": None}
    if stop is not None and evidence["visits"]:
        stop["visit_event_id"] = evidence["visits"][-1]["visit_event_id"]
        segments = evidence["visits"][-1]["segments"]
        stop["segment_id"] = segments[-1]["segment_id"] if segments else None
    complete = stop is None
    plan = None
    if complete:
        plan = {"plan_version": PLAN_VERSION, "ordered_planned_visits": planned_visits,
                "ordered_steps": steps, "step_count": len(steps),
                "symbolic_only": True, "execution_permission": False}
    return {
        "planner_version": VERSION, "record_id": task.get("record_id"),
        "scene_id": task.get("scene_id"), "instruction": task.get("instruction"),
        "visits_requested": task.get("visits"), "local_intents": task.get("local_intents"),
        "start_region": start_region,
        "start_region_basis": "scenario_assumption_not_observation",
        "backend": backend_description(backend),
        "plan": plan, "usable_as_plan": complete,
        "artifact_completeness": "complete" if complete else "incomplete",
        "stop": stop,
        "partial_evidence": None if complete else {
            "completed_visits": planned_visits, "steps_validated_before_stop": steps,
            "steps_are_not_a_plan": True},
        "evidence": evidence, "input_sha256": scene.get("hashes"),
        "statement": "Symbolic plan only. Rooms, portals and handovers are structural "
                     "overlay records; no motion, arrival or traversability is verified.",
    }


def binding_phrase(decomposition, binding):
    for role in decomposition["roles"]:
        if role.get("intent_id") == binding.get("intent_id"):
            return role["role_text"]
    raise SegmentStop("local_binding", "local_binding_without_role")


def backend_description(backend):
    describe = getattr(backend, "describe", None)
    if callable(describe):
        return describe()
    return {"name": getattr(backend, "name", type(backend).__name__),
            "is_model": getattr(backend, "is_model", None), "model_requests_made": 0}


def _call(function, stage, *args):
    try:
        return function(*args)
    except SegmentStop:
        raise
    except Exception as exc:
        raise SegmentStop(stage, "backend_error", type(exc).__name__ + ": " + str(exc)[:300])


def _segment(visit, position, path, leg, region_id, target, overlay, intents, memory):
    final = position == len(path) - 1
    grammar = room_plan.visit_phrase_grammar(visit)
    base = {"segment_id": "%s/seg_%02d" % (visit["visit_event_id"], position + 1),
            "visit_event_id": visit["visit_event_id"], "region_id": region_id,
            "room_position": "target" if final else ("start" if position == 0 else "transit"),
            "phrase": visit["phrase"], "phrase_grammar": grammar,
            "locked_target_id": target if final else None,
            "local_intents": copy.deepcopy(intents),
            "prior_local_bindings": sorted(memory.values(), key=lambda m: m["segment_id"])}
    lead = "".join("go by the %s, then " % phrase_key(i["phrase"]) for i in intents)
    if final:
        main = room_plan.render_local_instruction(visit["phrase"], grammar)
        text = ("In %s, %s%s" % (region_id, lead, main[0].lower() + main[1:])) if lead else main
        return {**base, "kind": "terminal", "exit_portal_id": None, "exit_portal": None,
                "next_region_id": None, "local_instruction": text}
    portal_id = leg["portal_ids"][position]
    return {**base, "kind": "exit", "exit_portal_id": portal_id,
            "exit_portal": portal_reference(overlay, portal_id),
            "next_region_id": path[position + 1],
            "local_instruction": "In %s, %sleave through %s toward %s."
                                 % (region_id, lead, portal_id, path[position + 1])}
