"""Pure builders: light global index, per-visit room slice, provenance, local task.

No file IO, no network. The caller writes what these functions return.

Two rules shape everything here. A room slice is built only after the current visit
has actually been bound and its checkpoint recorded, never ahead of time for the
whole route. And the light global index keeps the source object ids, because the
model must answer with the scene's own identifiers rather than invented ones.
"""

from . import SLICE_VERSION
from ..topology_filter.binding import SUPPORTED_TASK_CLASS, prebinding_contract_text
from ..topology_filter.handoff import build_task
from ..topology_filter.index import OPTIONAL_NODE_FIELDS
from .room_plan import (BIND_NEXT_SCHEMA, EVIDENCE_POLICY, LOCAL_ROLE_ID,
                        OPTIONAL_BINDING_FIELDS, REQUIRED_BINDING_FIELDS,
                        render_local_instruction, PHRASE_GRAMMAR_DEFAULT, role_text_for,
                        visit_phrase_grammar)

CONTEXT_VERSION = "topology_task_context_v1"
FILTER_TOOL = "room_recursive_symbolic_v1"
#: Appended to the existing role contract text. It reaches all three worker requests
#: because the worker appends ``topology_task_context['role_contract']`` to
#: ``factual_boundary``, which is the one key the object-binding stage also receives.
LOCAL_SCOPE_CONTRACT = (
    "This request covers exactly one visit of a longer ordered sequence that is tracked "
    "outside this request. Plan only this single visit to this single target. Do not "
    "invent, assume or plan any earlier or later visit, and do not treat this visit as "
    "the end of the user's whole task. The supplied subgraph is the current room plus "
    "objects whose room is unrecorded; an object missing from it is outside the retained "
    "scope, which is not evidence that it is absent from the environment.")
#: Fields carried per index row. Labels, captions and the recorded room are
#: descriptive; the object id is what the model must answer with. No bounding boxes
#: and no edges travel in the index.
INDEX_FIELDS = ("object_id", "object_tag", "caption", "region_id", "region_status",
                "semantic_status", "active")
#: Opt-in relation evidence for the one request that resolves a target. Off by
#: default, so every existing caller produces the same prompt as before.
RELATION_HYPOTHESIS_VERSION = "source_relation_hypotheses_v1_20261106"
#: Per-edge fields carried verbatim from the source edge file. Any other key the
#: source edge happens to have is named in ``omitted_source_fields`` rather than
#: being dropped silently.
RELATION_FIELDS = ("source", "target", "relation", "evidence_source", "evidence",
                   "verified", "physics_verified")


def source_relation_hypotheses(edges, edges_sha256=None):
    """Every supplied source edge, unselected, as unverified relation hypotheses.

    Why this exists. The light index carries no relations, and several of the
    original instructions identify a target through one: "the pedestal with the
    white ornament", "the rack where the tub is at the start of this request". With
    no relational facts at all, a request either reports information it was never
    given or guesses. The control arm's prebinding index does carry the supplied
    edges, so withholding them here would compare two different sets of facts
    instead of two ways of organising the same facts.

    What it is. The complete supplied edge array, in source file order, with each
    edge's own recorded evidence flags. Nothing is selected: no edge is chosen by
    word match against a phrase, by any expected answer, by any earlier result or by
    any reference file, and no relation is added. The node index is unchanged and
    still carries every node.

    What it is not. Not ground truth and not perception: these are source-asset
    annotations whose own ``verified`` and ``physics_verified`` flags are carried as
    recorded, usually false. A relation that is not in this block is unknown, not
    false. The block holds no object binding, no candidate list, no route and no
    reference answer, and a target id must still come from the object index.
    """
    rows, omitted = [], set()
    for edge in edges:
        rows.append({key: edge[key] for key in RELATION_FIELDS if key in edge})
        omitted.update(set(edge) - set(RELATION_FIELDS))
    verified = sum(1 for edge in edges if edge.get("verified") is True)
    physics = sum(1 for edge in edges if edge.get("physics_verified") is True)
    return {
        "relation_hypotheses_version": RELATION_HYPOTHESIS_VERSION,
        "source_file": "scene_graph_edges.json",
        "source_edges_sha256": edges_sha256,
        "edge_count": len(rows),
        "source_edge_count": len(edges),
        "edge_fields": list(RELATION_FIELDS),
        "omitted_source_fields": sorted(omitted),
        "edges": rows,
        "order": "source_file_order_unchanged",
        "selection": "none; every supplied edge is carried",
        "selected_by_word_match_against_the_target_phrase": False,
        "selected_by_expected_answer_or_reference": False,
        "relations_added_by_this_pipeline": 0,
        "relations_are_unverified_source_annotations": True,
        "is_ground_truth": False,
        "is_perception_output": False,
        "recorded_verified_true_count": verified,
        "recorded_physics_verified_true_count": physics,
        "absent_relation_semantics": "A relation that is not listed here is unknown, not "
                                     "false. Absence is never evidence against a relation.",
        "node_index_unchanged": True,
        "answer_ids_must_still_come_from_the_object_index": True,
        "contains_object_binding": False,
        "contains_candidate_lists": False,
        "contains_route": False,
        "contains_reference_answer": False,
        "usage_rule": "Use these stated relations as source facts when a phrase identifies a "
                      "target through another object. Do not promote one to a certainty, do "
                      "not invent a missing relation, and do not treat an unlisted relation "
                      "as denied.",
    }


def global_light_index(nodes, overlay):
    """One compact row per node: source id, label, caption, recorded room, status.

    Global on purpose, so a competing same-label object in another room stays visible
    and the crop cannot hide a real ambiguity. It carries no bounding box, no edge and
    no reference answer, and it states that it carries no relations at all.
    """
    assignments = {entry["object_id"]: entry for entry in overlay["object_region_index"]}
    rows = []
    for node in nodes:
        entry = assignments.get(node.get("id")) or {}
        rows.append({
            "object_id": node.get("id"),
            "object_tag": node.get("object_tag"),
            "caption": node.get("caption"),
            "region_id": entry.get("region_id"),
            "region_status": entry.get("status") or "not_in_overlay_index",
            "semantic_status": node.get("semantic_status"),
            "active": node.get("active", True),
            "active_assumed_when_unspecified": "active" not in node,
            **{key: node[key] for key in OPTIONAL_NODE_FIELDS if key in node},
        })
    return {
        "slice_version": SLICE_VERSION,
        "index_fields": list(INDEX_FIELDS),
        "row_count": len(rows),
        "rows": rows,
        "object_id_is_the_scene_source_identifier": True,
        "answer_with_these_object_ids": True,
        "labels_and_captions_are_descriptive_only": True,
        "contains_bounding_boxes": False,
        "contains_edges": False,
        "contains_relation_edge_table": False,
        "source_attributes_may_describe_relations": True,
        "contains_route": False,
        "contains_reference_answer": False,
        "optional_source_fields_preserved": list(OPTIONAL_NODE_FIELDS),
        "active_policy": "Absent active defaults to true; an explicit false is never eligible.",
        "relation_policy": "No edge relations are supplied. Labels/captions may themselves "
                           "describe a relation, such as a sculpture on a pedestal. Use "
                           "that stated text, but never invent missing relational facts.",
        "room_assignment_basis": "overlay source-frame geometry record, not perception "
                                 "truth and not verified robot traversability",
    }


def room_node_ids(overlay, region_id):
    return sorted(entry["object_id"] for entry in overlay["object_region_index"]
                  if entry.get("status") == "assigned"
                  and entry.get("region_id") == region_id)


def unknown_region_node_ids(overlay):
    """Objects with no recorded room are retained globally, never dropped silently."""
    return sorted(entry["object_id"] for entry in overlay["object_region_index"]
                  if entry.get("status") != "assigned" or not entry.get("region_id"))


def slice_for_room(nodes, edges, overlay, region_id, extra_keep=()):
    """Current room plus unrecorded-room objects plus explicitly accounted extras.

    Route rooms are never unioned in: only the room the symbolic checkpoint has
    actually been recorded for is loaded. Every extra id is listed with its reason, so
    nothing enters the crop unaccounted.
    """
    room_ids = set(room_node_ids(overlay, region_id))
    unknown_ids = set(unknown_region_node_ids(overlay))
    extra_ids = {int(value) for value in extra_keep}
    keep = room_ids | unknown_ids | extra_ids
    kept_nodes = [node for node in nodes if node.get("id") in keep]
    kept_ids = {node.get("id") for node in kept_nodes}
    kept_edges = [edge for edge in edges
                  if edge.get("source") in kept_ids and edge.get("target") in kept_ids]
    return {
        "slice_version": SLICE_VERSION,
        "region_id": region_id,
        "nodes": kept_nodes,
        "edges": kept_edges,
        "retained_node_ids": sorted(kept_ids),
        "retained_node_count": len(kept_nodes),
        "dropped_node_count": len(nodes) - len(kept_nodes),
        "current_room_node_ids": sorted(room_ids),
        "unknown_region_node_ids_retained": sorted(unknown_ids),
        "extra_retained_node_ids": sorted(extra_ids),
        "selection_basis": "current room only, plus objects whose room is unrecorded, "
                           "plus explicitly listed extras",
        "route_rooms_unioned": False,
        "whole_graph_preloaded_by_room": False,
        "edges_are_induced_on_the_retained_nodes": True,
    }


def provenance(graph_hashes, overlay_sha256, full_counts, room_slice, filter_run_id):
    """The cropped-scope provenance the unchanged worker validates.

    The worker requires the five named fields, three non-negative integers, and
    ``retained + dropped == full_graph_node_count`` with ``retained`` equal to the
    number of nodes actually supplied.
    """
    return {
        "input_graph_filtered": True,
        "graph_retrieval_or_cropping": True,
        "filter_tool": FILTER_TOOL,
        "filter_run_id": filter_run_id,
        "overlay_sha256": overlay_sha256,
        "full_graph_sha256": graph_hashes["scene_graph.json"],
        "full_graph_edges_sha256": graph_hashes["scene_graph_edges.json"],
        "full_graph_node_count": int(full_counts["nodes"]),
        "full_graph_edge_count": int(full_counts["edges"]),
        "retained_node_count": room_slice["retained_node_count"],
        "dropped_node_count": room_slice["dropped_node_count"],
        "retained_node_ids": room_slice["retained_node_ids"],
        "selection_basis": room_slice["selection_basis"],
        "cropped_per_visit_not_per_route": True,
    }


def local_context(visit, resolution, leg, start, provenance_block, overlay_sha256,
                  global_state):
    """``topology_task_context_v1`` for one visit, accepted by the unchanged worker.

    Exactly one entity role per pass, so the local role numbering restarts and can
    never collide with an alias from another segment. Cross-segment identity is the
    canonical object id plus the visit_event_id, held by the aggregator, never a role
    ordinal. The remaining plan and the final goal are deliberately absent: they stay
    with the orchestrator, so this request cannot look ahead.
    """
    role = {
        "role_id": LOCAL_ROLE_ID,
        "role_kind": "visit_target",
        "role_text": role_text_for(visit["phrase"], visit_phrase_grammar(visit)),
        "expected_labels": [resolution.get("object_tag")],
        "object_id": resolution.get("object_id"),
        "region_id": resolution.get("region_id"),
        "status": "bound",
        "binding_basis": "bound_for_this_visit_only_on_the_global_light_index",
    }
    return {
        "context_version": CONTEXT_VERSION,
        "scope": "cropped_subgraph",
        "task_class": SUPPORTED_TASK_CLASS,
        "role_contract": prebinding_contract_text() + " " + LOCAL_SCOPE_CONTRACT,
        "role_order_is_not_action_order": True,
        "prebound_roles": [role],
        "ordered_visit_role_ids": [LOCAL_ROLE_ID],
        "ordered_visit_object_ids": [resolution.get("object_id")],
        "terminal_role_id": LOCAL_ROLE_ID,
        "terminal_robot_location_required": True,
        "terminal_semantics": "The terminal location applies to this single visit only. "
                              "It is not the end of the user's whole task; the remaining "
                              "visits are tracked outside this request.",
        "start": start,
        "initial_state": {
            "robot_pose_measured": False,
            "current_room_basis": "assumed_symbolic_checkpoint_event_recorded_offline",
            "physical_portal_crossing_verified": False,
        },
        "route": {
            "scope": "this_visit_only",
            "from_region": leg.get("from_region"),
            "to_region": leg.get("to_region"),
            "same_room": leg.get("same_room"),
            "portal_ids": leg.get("portal_ids"),
            "hop_count": leg.get("hop_count"),
            "room_transition_hops": leg.get("room_transition_hops"),
            "bipartite_edge_count": leg.get("bipartite_edge_count"),
            "path_regions": leg.get("path_regions"),
            "search": leg.get("search"),
            "traversability": "unknown",
            "length_m": None,
            "metric_distance_computed": False,
            "portals_are_structural_candidates_only": True,
            "portal_is_not_a_scene_object_and_is_never_a_target": True,
            "statement": leg.get("statement"),
        },
        "visit_event_id": visit["visit_event_id"],
        "visit_ordinal": visit["ordinal"],
        "visit_is_a_fragment_of_a_longer_sequence": True,
        "global_state_withheld_from_this_request": sorted(global_state),
        "global_state_disclosure": "The remaining visits, the completed visits and the "
                                   "user's final goal are held by the orchestrator and "
                                   "are deliberately not supplied here, so this request "
                                   "cannot prebind a future target.",
        "overlay_sha256": overlay_sha256,
        "full_graph_sha256": provenance_block["full_graph_sha256"],
        "full_graph_edges_sha256": provenance_block["full_graph_edges_sha256"],
        "full_graph_node_count": provenance_block["full_graph_node_count"],
        "full_graph_edge_count": provenance_block["full_graph_edge_count"],
        "retained_node_count": provenance_block["retained_node_count"],
        "dropped_node_count": provenance_block["dropped_node_count"],
        "retention_notice": "Objects whose room is unrecorded were retained globally. An "
                            "object absent from this subgraph is outside the retained "
                            "scope; report missing environment information instead of "
                            "asserting absence.",
        "evidence_status": "structural_source_geometry_only_not_physically_verified",
        "prebinding_consistency_gate": "enforced_before_any_skill_binding_request",
    }


def local_task(record_id, scene_id, visit, scene_hashes, context):
    """The per-visit task, built with the existing unchanged helper.

    A visit may declare an opt-in phrase grammar. When it does, the widened
    character class is disclosed inside the task context rather than left implicit,
    together with the reason: the author's own noun phrase is carried through byte
    for byte instead of having identifiers or attributes stripped out of it.
    """
    grammar = visit_phrase_grammar(visit)
    instruction = render_local_instruction(visit["phrase"], grammar)
    if grammar != PHRASE_GRAMMAR_DEFAULT:
        context = dict(context)
        context["phrase_grammar"] = {
            "grammar_id": grammar,
            "phrase_source": "verbatim_span_of_the_original_user_instruction",
            "phrase_rewritten": False,
            "author_supplied_identifiers_or_attributes_removed": False,
            "reason": "The original instruction predates the controlled template. The "
                      "target noun phrase is copied from it unchanged, so capitals, "
                      "digits and brackets the author wrote are preserved instead of "
                      "being deleted to fit a narrower grammar.",
            "clause_grammar_widened": False,
        }
    task = build_task(record_id, scene_id, instruction, scene_hashes, context)
    if context["prebound_roles"][0]["role_text"] not in task["instruction"]:
        raise ValueError("role_text must be an exact substring of the local instruction")
    return task


def bind_next_prompt(plan, index, visit, completed, remaining, public_context=None,
                     relation_hypotheses=None):
    """The bind-next request: global state visible, one target to resolve.

    This is the only place the full recursive state is shown to a model, and it asks
    for one source object id. It carries no route, no reference answer and no crop.

    ``public_context`` is an opt-in block of already-public task input: the original
    user sentence and the authored dialogue that came with it. It is supplied only
    where a target actually has to be resolved, which is this request. It is input,
    not an answer: it carries no precomputed binding, no candidate list, no route and
    no reviewer answer. It is not claimed to be free of digits. Where the author's
    own sentence quotes a scene element id, that id is part of the public input the
    user wrote and is forwarded unchanged rather than deleted, because deleting it
    would change which object the sentence can refer to.

    ``relation_hypotheses`` is the opt-in block from
    :func:`source_relation_hypotheses`: the same source edge file both arms were
    built from, carried unselected and marked unverified. It is off by default, so
    an existing caller gets the same prompt as before. It is relation *evidence*,
    not an answer: the target id must still come from ``object_index``, and an
    unlisted relation stays unknown rather than denied.
    """
    prompt = {
        "task": "bind_the_next_visit_only",
        "original_instruction": plan["original_instruction"],
        "visit_event_id": visit["visit_event_id"],
        "visit_ordinal": visit["ordinal"],
        "visit_count": plan["skeleton"]["visit_count"],
        "target_phrase": visit["phrase"],
        "completed_symbolic_visits": completed,
        "remaining_visits": remaining,
        "global_final_goal": {
            "phrase": plan["parsed_phrases"][-1],
            "statement": "The user's task ends with this visit; earlier visits are not "
                         "terminal robot locations.",
        },
        "object_index": index,
        "answer_contract": {
            "response_json_schema": BIND_NEXT_SCHEMA,
            "response_rule": "Return one JSON object satisfying the schema, not the schema "
                             "or the enum arrays. Do not repair missing facts. Bound with "
                             "region_id null requires a specific environment question and "
                             "causes an environment-context stop.",
            "required_fields": sorted(REQUIRED_BINDING_FIELDS),
            "optional_fields": sorted(OPTIONAL_BINDING_FIELDS),
            "no_other_fields": True,
            "status": ["bound", "ambiguous", "needs_environment_context"],
            "bound_shape": {"object_id": "integer source id", "region_id": "known source room",
                            "candidate_object_ids": [], "candidate_evidence": [],
                            "clarification_question": None},
            "bound_unknown_room_shape": {
                "object_id": "integer source id", "region_id": None,
                "candidate_object_ids": [], "candidate_evidence": [],
                "clarification_question": "specific question about the object's missing room"},
            "unresolved_shape": {"object_id": None, "region_id": None,
                                 "clarification_question": "specific natural-language question"},
            "candidate_evidence_item": {"object_id": "integer candidate id",
                                        "why_still_fits": "optional; omit it, or one short "
                                                          "sentence"},
            "missing_context_candidates": [],
            "missing_context_candidate_evidence": [],
            "evidence_policy": EVIDENCE_POLICY,
            "evidence_rule": "evidence and why_still_fits are optional. Omit them, or give "
                             "one short sentence naming the index fields you used. Their "
                             "length is not limited and never decides acceptance; do not "
                             "write a long justification.",
            "evidence_is_not_a_place_for_the_decision": "status, object_id, region_id and "
                                                         "candidate_object_ids carry the "
                                                         "decision. Evidence that argues to a "
                                                         "different answer than those fields "
                                                         "record is a contract violation.",
            "question_max_chars": 700,
            "semantic_policy": "Consider labels, captions and room facts together. Multiple "
                               "word matches do not by themselves prove ambiguity. Explain "
                               "whether visible attributes actually distinguish candidates. "
                               "Never request an object ID from the user. Missing room for a "
                               "unique object is bound with region_id null, not ambiguity. "
                               "Explicitly inactive objects may not be bound. Absent active "
                               "defaults to true as disclosed in the index.",
            "object_id": "one integer object_id taken from object_index; never a new or "
                         "invented identifier",
            "if_more_than_one_object_fits": "answer status 'ambiguous' with at least two "
                                            "candidate object_ids and one specific "
                                            "question; the whole task then stops",
            "if_nothing_fits": "answer status 'needs_environment_context' with a specific "
                               "question; never assert the object is absent",
            "if_the_room_is_unrecorded": "keep the object bound and report the room as "
                                         "null, with a specific environment question; "
                                         "never guess a room or clear the bound object id",
            "do_not": ["bind any other visit", "output a route", "output a portal or door "
                       "as a target", "output coordinates"],
        },
        "portal_policy": "Doors are structural overlay candidates with unknown "
                         "traversability. They are not scene objects, never targets, and "
                         "no door pose exists.",
    }
    if public_context is not None:
        prompt["original_public_task_input"] = public_context
    if relation_hypotheses is not None:
        prompt["source_relation_hypotheses"] = relation_hypotheses
    return prompt
