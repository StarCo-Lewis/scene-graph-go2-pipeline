"""Opt-in node execution/observation loop; default is a symbolic simulator, offline."""

import asyncio
import importlib
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import room_recursive_segments_v3 as old
from embodied_pipeline.room_recursive import node_loop_v4 as loop
from embodied_pipeline.room_recursive import node_adapters_v4 as adapters
from embodied_pipeline.room_recursive.placement_v4 import run_with_placements

FAULTS = ("fail", "unknown", "stall_at_door", "wrong_object", "no_observation")


def custom_adapter(value, args):
    if not args.acknowledge_adapter_code:
        raise ValueError("module adapters execute supplied code; use --acknowledge-adapter-code")
    if not args.dispatch_registry:
        raise ValueError("module adapters require --dispatch-registry")
    module, sep, name = value.rpartition(":")
    if not sep or not module or not name:
        raise ValueError("adapter must be simulated, replay:FILE or module:factory")
    return getattr(importlib.import_module(module), name)()


def run(args):
    out = Path(args.out_dir)
    if out.exists():
        raise FileExistsError("out-dir must be new: " + str(out))
    if args.max_polls < 0:
        raise ValueError("--max-polls must be nonnegative")
    record_id = args.record_id
    if not record_id:
        if args.executor != "simulated" or args.observer != "simulated":
            raise ValueError("replay/external adapters require an explicit stable --record-id")
        record_id = "rr_v4_" + uuid.uuid4().hex
    scene = old.load_scene(args.scene_dir, args.overlay)
    library = old.read_json(args.skill_library)
    old.planner.catalogue_skills(library)
    faults = {}
    for text in args.sim_fault or []:
        node, sep, kind = text.partition("=")
        if not sep or kind not in FAULTS or not node.startswith("node_"):
            raise ValueError("--sim-fault must be node_NNN=" + "|".join(FAULTS))
        faults[node] = kind
    if faults and args.executor != "simulated":
        raise ValueError("--sim-fault requires the simulated executor")
    if args.executor == "simulated":
        executor = adapters.SimulatedExecutor(args.start_region, faults)
    elif args.executor.startswith("replay:"):
        executor = adapters.ReplayExecutor(old.read_json(args.executor[7:]))
    else:
        executor = custom_adapter(args.executor, args)
    if args.observer == "simulated":
        if args.executor != "simulated":
            raise ValueError("simulated observer requires simulated executor")
        observer = adapters.SimulatedObserver(executor)
    elif args.observer.startswith("replay:"):
        observer = adapters.ReplayObserver(old.read_json(args.observer[7:]))
    else:
        observer = custom_adapter(args.observer, args)
    verifier = (adapters.ArrivalVerifier() if args.verifier == "arrival"
                else custom_adapter(args.verifier, args))
    backend = old.make_backend(args, out)
    task = {"record_id": record_id, "scene_id": args.scene_id,
            "instruction": args.instruction, "visits": args.visit,
            "local_intents": old.parse_via(args.via)}
    run_args = (scene, backend, library, args.start_region, out, executor, observer,
                verifier, args.dispatch_registry, args.max_polls)
    if args.placement_host:
        if not args.record_id or not args.acknowledge_adapter_code:
            raise ValueError("--placement-host requires --record-id and --acknowledge-adapter-code")
        module, sep, name = args.placement_host.rpartition(":")
        if not module or not sep or not name:
            raise ValueError("--placement-host must be module:factory")
        factory = getattr(importlib.import_module(module), name)

        async def run_native():
            async with factory(record_id) as host:
                return await run_with_placements(task, *run_args, consumer=host.consumer,
                    placements=host.placements, observe_placement=host.observe_placement)

        doc = asyncio.run(run_native())
    else:
        doc = loop.run_task(task, *run_args)
    print(json.dumps({"out_dir": str(out), "record_id": record_id,
                      "artifact_completeness": doc["artifact_completeness"],
                      "stop": doc["stop"],
                      "completed_nodes": len(doc["partial_evidence"]["completed_nodes"]),
                      "execution_mode": executor.mode}, ensure_ascii=False))
    return 0 if doc["stop"] is None else 3


def build_parser():
    parser = old.build_parser()
    parser.description = __doc__
    parser.set_defaults(record_id=None)
    parser.add_argument("--placement-host", metavar="MODULE:FACTORY",
                        help="Native HumanoidAgent host for declared post-arrival placement checks")
    parser.add_argument("--executor", default="simulated")
    parser.add_argument("--observer", default="simulated")
    parser.add_argument("--verifier", default="arrival",
                        help="arrival or module:factory returning serialized/native ToolResult")
    parser.add_argument("--acknowledge-adapter-code", action="store_true")
    parser.add_argument("--dispatch-registry",
                        help="Persistent claims directory; default: out-dir parent/"
                             ".node_v4_dispatch_claims. Never delete to retry an unknown action.")
    parser.add_argument("--max-polls", type=int, default=10)
    parser.add_argument("--sim-fault", action="append", help="node_NNN=FAULT; repeatable")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, ImportError, AttributeError) as exc:
        print("room_recursive_nodes_v4: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
