"""CLI for opt-in room-recursive segment planning v3 (symbolic only).

Example (scene200, controlled template, offline local backend):
  python tools/room_recursive_segments_v3.py --start-region region_exhibition_room_3 \
      --instruction "First, go to the rectangular table; then go to the workbench; \
finally, return to the rectangular table." \
      --via "visit_001@region_hallway=bench" --out-dir outputs/rr_v3_demo

``--via VISIT@REGION=PHRASE[#OBJECT_ID]`` adds a user-requested local stop ("go by
the bench in the hallway on the way") to one room segment of one visit.

``--backend model`` sends real, paid requests and needs --acknowledge-paid-api plus
the API key in --api-key-env. Default ``local`` makes no network request.

Exit codes: 0 complete plan, 3 controlled stop (engineering JSON has plan: null),
2 usage/input error.
"""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from embodied_pipeline.room_recursive import segment_planner_v3 as planner  # noqa: E402
from embodied_pipeline.room_recursive import segment_model_backend_v3 as model_backend  # noqa: E402,E501

DEFAULT_EVIDENCE = REPO_ROOT / "outputs" / "scene200_topology_pipeline_evidence_20261103_v1"
DEFAULT_SCENE = DEFAULT_EVIDENCE / "scene"
DEFAULT_OVERLAY = DEFAULT_EVIDENCE / "scene200_topology_overlay_v1.json"
#: Latest portable catalogue (v0.3.2, 30 skills); navigate_to_location/_object contracts
#: are checked at load time. The historical 33-skill v0.2.0 library stays selectable.
DEFAULT_LIBRARY = REPO_ROOT / "catalogues" / "skill_catalogue_v0_3_2.release.json"
HISTORICAL_LIBRARY = REPO_ROOT / "outputs" / "quadruped_atomic_skill_library.v0.1.json"
SCENE_FILES = ("scene_graph.json", "scene_graph_edges.json")
VIA_RE = re.compile(r"^(visit_\d{3})@([^=]+)=(.+?)(?:#(\d+))?$")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_scene(scene_dir, overlay_path):
    scene_dir = Path(scene_dir)
    hashes = {name: sha256_file(scene_dir / name) for name in SCENE_FILES}
    hashes["overlay"] = sha256_file(overlay_path)
    return {"nodes": read_json(scene_dir / "scene_graph.json"),
            "edges": read_json(scene_dir / "scene_graph_edges.json"),
            "overlay": read_json(overlay_path), "hashes": hashes}


def parse_via(values):
    intents = []
    for value in values or []:
        match = VIA_RE.match(value.strip())
        if not match:
            raise ValueError("--via must be VISIT@REGION=PHRASE[#OBJECT_ID]: " + value)
        intents.append({"visit_event_id": match.group(1), "region_id": match.group(2).strip(),
                        "phrase": match.group(3).strip(),
                        "object_id": int(match.group(4)) if match.group(4) else None})
    return intents


def make_backend(args, out_dir):
    recorded = read_json(args.bindings) if args.bindings else None
    if args.backend == "local":
        return planner.LocalBackend(recorded)
    if args.backend == "model":
        if not args.acknowledge_paid_api:
            raise ValueError("--backend model sends paid requests; add --acknowledge-paid-api")
        if not os.environ.get(args.api_key_env, "").strip():
            raise ValueError(args.api_key_env + " missing; no request made")
        return model_backend.ModelBackend(
            out_dir, model=args.model, base_url=args.base_url, api_key_env=args.api_key_env,
            timeout=args.timeout, max_requests=args.max_model_requests,
            recorded_bindings=recorded)
    module_name, _, attribute = args.backend.rpartition(":")
    if not module_name or not attribute:
        raise ValueError("--backend must be 'local', 'model' or 'module:factory'")
    factory = getattr(importlib.import_module(module_name), attribute)
    return factory(recorded_bindings=recorded)


def run(args):
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        raise FileExistsError("--out-dir must not exist: " + str(out_dir))
    scene = load_scene(args.scene_dir, args.overlay)
    library = read_json(args.skill_library)
    planner.catalogue_skills(library)  # contract check before anything is written
    intents = parse_via(args.via)
    backend = make_backend(args, out_dir)  # refuses before anything is written
    out_dir.mkdir(parents=True)
    task = {"record_id": args.record_id, "scene_id": args.scene_id,
            "instruction": args.instruction, "visits": args.visit,
            "local_intents": intents}
    document = planner.plan_task(task, scene, backend, library, args.start_region)
    document["input_sha256"] = dict(scene["hashes"],
                                    skill_library=sha256_file(args.skill_library))
    document["skill_library_path"] = str(args.skill_library)
    after = load_scene(args.scene_dir, args.overlay)["hashes"]
    if after != scene["hashes"]:
        document.update(plan=None, usable_as_plan=False, artifact_completeness="incomplete",
                        stop={"stage": "input_integrity", "stop_reason": "inputs_changed"})
    evidence = document.pop("evidence")
    write_new(out_dir / "segment_evidence.json", evidence)
    document["evidence_file"] = "segment_evidence.json"
    write_new(out_dir / "engineering_plan.json", document)
    print(json.dumps({"out_dir": str(out_dir),
                      "artifact_completeness": document["artifact_completeness"],
                      "stop": document["stop"],
                      "steps": None if document["plan"] is None
                      else document["plan"]["step_count"],
                      "model_requests_made": document["backend"].get("model_requests_made")},
                     ensure_ascii=False))
    return 0 if document["usable_as_plan"] else 3


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--instruction", help="Controlled global template instruction")
    task.add_argument("--visit", nargs="+", help="Ordered visit phrases, e.g. workbench")
    parser.add_argument("--via", action="append",
                        help="Local stop VISIT@REGION=PHRASE[#OBJECT_ID]; repeatable")
    parser.add_argument("--start-region", required=True)
    parser.add_argument("--out-dir", required=True, help="New directory")
    parser.add_argument("--scene-dir", default=str(DEFAULT_SCENE))
    parser.add_argument("--overlay", default=str(DEFAULT_OVERLAY))
    parser.add_argument("--skill-library", default=str(DEFAULT_LIBRARY))
    parser.add_argument("--backend", default="local",
                        help="'local' (deterministic, not a model, offline), 'model' "
                             "(paid, opt-in) or module:factory")
    parser.add_argument("--bindings", default=None,
                        help="JSON {visit_event_id: bind-next document} of external global "
                             "binding proposals; validated like any other proposal")
    parser.add_argument("--acknowledge-paid-api", action="store_true")
    parser.add_argument("--model", default=model_backend.MODEL)
    parser.add_argument("--base-url", default=model_backend.BASE_URL)
    parser.add_argument("--api-key-env", default=model_backend.API_KEY_ENV)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-model-requests", type=int, default=40)
    parser.add_argument("--record-id", default="rr_v3_0001")
    parser.add_argument("--scene-id", default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, ImportError, AttributeError) as exc:
        print("room_recursive_segments_v3: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
