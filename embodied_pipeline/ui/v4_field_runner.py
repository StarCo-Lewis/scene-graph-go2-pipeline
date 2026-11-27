"""Field-console V4 runner. No hardware imports; local by default."""
import copy
import json
from pathlib import Path
import re

from . import field_backend as files
from ..room_recursive import node_loop_v4 as loop, node_adapters_v4 as adapters
from ..room_recursive import segment_planner_v3 as planner
from ..room_recursive.segment_model_backend_v3 import ModelBackend
from ..topology_filter import overlay as overlays
from tools.room_recursive_segments_v3 import DEFAULT_LIBRARY

VERSION = "field_room_recursive_v4_20261127"
SINGLE_REGION = "region_declared_scope"
SCOPE_NOTE = ("Operator-declared single navigation scope, not a measured physical room. "
              "No clearance, traversability or localization claim.")
FILES = ("scene_graph.json", "scene_graph_edges.json", "scene_metadata.json")
ID_RE = re.compile(r"(?:\(\s*id\s*(\d+)\s*\)|\bid\s*(\d+))$", re.I)


class FieldModelBackend(ModelBackend):
    """Carry the field declaration through all model stages; no secret in failures."""
    def __init__(self, *args, scope_basis, **kwargs):
        super().__init__(*args, **kwargs)
        self.scope_basis = scope_basis

    def _ask(self, stage, data):
        data = dict(data, field_scope_basis=self.scope_basis,
                    physical_room_or_clearance_verified=False)
        try:
            return super()._ask(stage, data)
        except Exception as exc:
            raise planner.SegmentStop("model", "model_stage_failed",
                                     {"stage": stage, "error_type": type(exc).__name__}) from None


def parse_instruction(text):
    """Bounded original UI navigation clauses; never discard unrecognized actions."""
    text = text.strip()
    suffix = "Do not pick up, lift, place, or move any object."
    if text.endswith(suffix):
        text = text[:-len(suffix)].strip()
    text = re.sub(r"\s+and stop\.?$", "", text, flags=re.I).rstrip(".")
    text = re.sub(r"^First,\s*", "", text, flags=re.I)
    text = re.sub(r";\s*finally,\s*", "; ", text, flags=re.I)
    clauses = re.split(r"\s*[,;]\s*(?:then\s+|finally,?\s*)?|\s+then\s+", text)
    visits = []
    for clause in clauses:
        clause = re.sub(r"^First,\s*", "", clause, flags=re.I)
        match = re.fullmatch(
            r"(?:navigate\s+(?:to|near)|go\s+to|return\s+to|visit)\s+(?:the\s+)?(.+)",
            clause.strip(), re.I)
        if not match:
            raise ValueError("Use Navigate to A, then navigate to B; unsupported clause: "
                             + clause)
        phrase = match[1].strip()
        planner.room_plan._check_phrase(
            phrase, planner.room_plan.PHRASE_GRAMMAR_VERBATIM_SPAN)
        visits.append(phrase)
    if not visits:
        raise ValueError("No navigation visits")
    return visits


def scene_identity(scene):
    return {k: scene[k] for k in ("graph_hash", "edges_hash", "metadata_hash")}


def scene_for_run(scene, declared_single=False, overlay_path=None, start_region=""):
    if overlay_path:
        overlay, _ = overlays.load_overlay(
            overlay_path, nodes=scene["nodes"], scene_id=scene["metadata"]["scene_id"])
        overlays.verify_source_hashes(overlay, scene["folder"] / FILES[0],
                                     scene["folder"] / FILES[1])
        if overlay.get("coordinate_frame") != scene["metadata"]["coordinate_frame"]:
            raise ValueError("Overlay coordinate frame mismatch")
        if start_region not in {r["region_id"] for r in overlay["regions"]}:
            raise ValueError("Declare a start region in the same-scene overlay")
        basis = "supplied_source_overlay_not_physical_traversability"
    else:
        if not declared_single:
            raise ValueError("No room overlay: explicitly declare the current single scope")
        if start_region not in ("", SINGLE_REGION):
            raise ValueError("Cross-room start requires a same-scene overlay")
        start_region, basis = SINGLE_REGION, SCOPE_NOTE
        overlay = {"scene_id": scene["metadata"]["scene_id"],
                   "coordinate_frame": scene["metadata"]["coordinate_frame"],
                   "length_unit": "metre", "scope_basis": basis,
                   "regions": [{"region_id": SINGLE_REGION, "region_type": "declared_scope"}],
                   "connections": [], "object_region_index": [
                       {"object_id": n["id"], "status": "assigned",
                        "region_id": SINGLE_REGION, "assignment_basis": "operator_declaration"}
                       for n in scene["nodes"]]}
    return {"nodes": scene["nodes"], "edges": files.read(scene["folder"] / FILES[1]),
            "overlay": overlay, "hashes": scene_identity(scene)}, start_region, basis


class FieldBackend:
    """Resolve only the current explicit ID; retain all other V3/V4 callbacks."""
    def __init__(self, inner, basis):
        self.inner, self.basis = inner, basis
        self.name, self.is_model = inner.name, inner.is_model

    def describe(self):
        return {**planner.backend_description(self.inner), "field_scope_basis": self.basis,
                "explicit_id_policy": "current visit only; source label must agree"}

    def bind_target(self, request):
        request = copy.deepcopy(request)
        request["object_index"]["room_assignment_basis"] = self.basis
        phrase = request["visit"]["phrase"]
        match = ID_RE.search(phrase)
        if match:
            oid = int(match[1] or match[2])
            label = planner.phrase_key(phrase[:match.start()].strip())
            row = next((r for r in request["object_index"]["rows"]
                        if r["object_id"] == oid and r.get("active", True) is True), None)
            if row is None or (label and label != planner.phrase_key(row["object_tag"])):
                raise planner.SegmentStop("global_binding", "explicit_id_label_mismatch")
            prior = request.get("same_task_prior_binding")
            if prior and prior["object_id"] != oid:
                raise planner.SegmentStop("global_binding", "revisit_referent_drift")
            region = row["region_id"] if row["region_status"] == "assigned" else None
            return {"visit_event_id": request["visit"]["visit_event_id"], "status": "bound",
                    "object_id": oid, "region_id": region, "candidate_object_ids": [],
                    "candidate_evidence": [], "evidence": "explicit user ID and source label",
                    "clarification_question": None if region else "Which room is it in?"}
        return self.inner.bind_target(request)

    def decompose(self, segment, room):
        room["scope"] = self.basis
        return self.inner.decompose(segment, room)

    def bind_local_roles(self, segment, decomposition, room):
        room["scope"] = self.basis
        return self.inner.bind_local_roles(segment, decomposition, room)

    def match_skills(self, *args):
        return self.inner.match_skills(*args)


def prepare(scene, instruction, navigation_mode="single_goal", *, declared_single=False,
            overlay_path=None, start_region="", execution="simulated"):
    visits = parse_instruction(instruction)
    if navigation_mode == "single_goal" and len(visits) != 1:
        raise ValueError("Use the ordered-goals tab for multiple visits")
    if execution not in ("simulated", "field_manual", "field_g1_619"):
        raise ValueError("Unsupported execution mode")
    data, start, basis = scene_for_run(scene, declared_single, overlay_path, start_region)
    folder = files.create_task(scene, instruction, navigation_mode)
    snapshot = folder / "scene"
    snapshot.mkdir()
    for name in FILES:
        (snapshot / name).write_bytes((scene["folder"] / name).read_bytes())
    files.write(snapshot / "overlay.json", data["overlay"])
    if scene_identity(files.load_scene(snapshot)) != scene_identity(scene):
        raise ValueError("Scene changed during snapshot; reload before a fresh task")
    files.write(folder / "v4_job.json",
                {"version": VERSION, "session_id": folder.name,
                 "scene_identity": scene_identity(scene), "scene": data,
                 "visits": visits, "original_instruction": instruction,
                 "start_region": start, "scope_basis": basis, "execution": execution,
                 "task_sha256": files.sha(folder / "task.json"),
                 "library_sha256": files.sha(DEFAULT_LIBRARY)})
    files.write(folder / "v4_inputs.json", {
        "v4_job_sha256": files.sha(folder / "v4_job.json"),
        "overlay_sha256": files.sha(snapshot / "overlay.json")})
    return folder


def run(folder, *, model_backend=None, faults=None, claim=True):
    folder = Path(folder)
    if claim:
        from .api_planner import claim_folder
        claim_folder(folder)
    job = files.read(folder / "v4_job.json")
    try:
        anchor = files.read(folder / "v4_inputs.json")
        original = files.read(folder / "task.json")
        if (anchor["v4_job_sha256"] != files.sha(folder / "v4_job.json")
                or anchor["overlay_sha256"] != files.sha(folder / "scene/overlay.json")
                or job["original_instruction"] != original["instruction"]
                or job["visits"] != parse_instruction(original["instruction"])
                or job["scene"]["nodes"] != files.read(folder / "scene/scene_graph.json")
                or job["scene"]["edges"] != files.read(folder / "scene/scene_graph_edges.json")
                or job["scene"]["overlay"] != files.read(folder / "scene/overlay.json")):
            raise ValueError("V4 job does not match its bound source snapshot")
        if (job["session_id"] != folder.name or
                job["task_sha256"] != files.sha(folder / "task.json") or
                job["scene_identity"] != scene_identity(files.load_scene(folder / "scene")) or
                job["library_sha256"] != files.sha(DEFAULT_LIBRARY)):
            raise ValueError("V4 input snapshot changed")
        task = {"record_id": folder.name, "scene_id": job["scene"]["overlay"]["scene_id"],
                "visits": job["visits"], "original_instruction": job["original_instruction"],
                "phrase_grammar": planner.room_plan.PHRASE_GRAMMAR_VERBATIM_SPAN}
        if job["execution"] in ("field_manual", "field_g1_619"):
            from . import v4_field_bridge as bridge
            name = {"field_manual": "FieldExecutor", "field_g1_619": "G1FieldExecutor"}
            executor = getattr(bridge, name[job["execution"]])(folder)
            observer = bridge.FieldObserver(folder)
        elif job["execution"] == "simulated":
            executor = adapters.SimulatedExecutor(job["start_region"], faults)
            observer = adapters.SimulatedObserver(executor)
        else:
            raise ValueError("Unsupported execution mode")
        result = loop.run_task(
            task, job["scene"], FieldBackend(model_backend or planner.LocalBackend(),
                                            job["scope_basis"]),
            files.read(DEFAULT_LIBRARY), job["start_region"], folder / "v4",
            executor, observer, dispatch_registry=folder / "dispatch_claims")
        report = {"version": VERSION, "session_id": folder.name,
                  "scene_identity": job["scene_identity"], "execution": job["execution"],
                  "task_status": result["task_status"], "stop": result["stop"],
                  "attempts": files.read(folder / "v4/task_memory.json")["attempts"],
                  "scope_basis": job["scope_basis"], "physical_arrival_verified": False,
                  "dispatchable": False, "root_is_not_a_plan": True}
    except Exception as exc:
        report = {"version": VERSION, "session_id": folder.name,
                  "scene_identity": job["scene_identity"], "execution": job["execution"],
                  "task_status": "stopped", "stop": {"reason": type(exc).__name__,
                                                     "detail": str(exc)},
                  "attempts": [], "dispatchable": False}
        # A launch/preflight failure must also have an engineering failure envelope.
        path = folder / "v4/engineering_plan.json"
        if not path.exists():
            files.write(path, {"plan": None, "usable_as_plan": False,
                              "artifact_completeness": "incomplete", "stop": report["stop"]})
    files.write(folder / "v4_summary.json", report)
    return report


def accepts_result(folder, scene, report):
    return (folder is not None and report.get("session_id") == Path(folder).name
            and report.get("scene_identity") == scene_identity(scene))


def summary_text(report):
    lines = ["V4 · " + report["execution"] + " · " + report["task_status"],
             "现场状态未独立测量；模拟结论不是现场到达。根摘要不可作为发送队列。",
             "范围：" + report.get("scope_basis", "unknown")]
    for a in report["attempts"]:
        lines.append("%s / %s / target %s / %s" % (
            a["node_id"], a["visit_event_id"], a["target"],
            a["result"]["conclusion"]))
    if report.get("stop"):
        lines.append("停止：" + json.dumps(report["stop"], ensure_ascii=False))
    return "\n".join(lines)
