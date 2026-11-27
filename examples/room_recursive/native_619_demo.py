"""Offline rehearsal of a two-room visit followed by a native placement check."""

import argparse
import asyncio
import json
from pathlib import Path
import sys


async def rehearse(framework_root, out, outcome="inside"):
    # The received 619 delivery includes the framework version used by its own rehearsal.
    delivery = Path(framework_root).resolve() / "deliveries/619_first_test"
    upstream = delivery / "upstream"
    if not (delivery / "first_test_619_root.py").is_file():
        raise ValueError("expected the HumanoidAgent 619 first-test delivery")
    sys.path[:0] = [str(delivery), str(upstream / "src"), str(upstream),
                    str(Path(__file__).resolve().parents[2])]
    import first_test_619_root as native
    from embodied_pipeline.room_recursive import node_adapters_v4 as nav
    from embodied_pipeline.room_recursive.placement_v4 import run_with_placements
    from tools import room_recursive_segments_v3 as planner

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    original = planner.read_json(delivery / "synthetic_task.json")
    scene, mapping = native._scene(original)
    memory = native.Memory(out / "native_memory")
    agent = native.TaskAwareAgent(None, native.ToolRegistry(), memory, native.SkillStore(),
                                  native.ResourceManager(), native.Limits(context_chars=100000))
    service = native.TaskService(agent)
    session = agent.create_session(original["instruction"], "offline-no-robot", "synthetic619")
    box = mapping["box"]
    goals = [dict(g, object_id=mapping[g["object_id"]], container_id=box,
                  predicate="in", subject=f"in({mapping[g['object_id']]},{box})")
             for g in original["goals"]]
    native_task = dict(original, goals=goals, external_task_id=original["task_id"],
                       visit_id="demo-visit", round_id="demo-round", synthetic=True)
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in
              ("item_id", "receptacle_id", "scene_version")},
              "required": ["item_id", "receptacle_id", "scene_version"], "additionalProperties": False}
    try:
        agent.registry.register(native.ToolSpec("fixture.place", native.Domain.EXECUTION,
            "Offline placement fixture", schema, {"type": "object"}, "demo"), native.SyntheticPlace())
        native.register_li_effect(service, allow_synthetic=True)
        agent.bind_task(session.id, scene, item_ids=tuple(g["object_id"] for g in goals),
            receptacle_id=box, protected_object_ids=(mapping["protected"],),
            constraints=tuple(original["constraints"]),
            execution_contracts=(native.ExecutionContract("fixture.place", "place"),),
            verification_tools=("li.verify_effect",), terminal_predicate="inside")
        binding = {"visit_id": "demo-visit", "round_id": "demo-round", "li_visit": 1,
                   "map_version": original["scene_version"], "coordinate_frame": "world",
                   "length_unit": "m", "identity_scope": "frame_local",
                   "item_roles": {g["li_item"]: g["goal_id"] for g in goals},
                   "tolerance": {"boundary_band_m": 0.02, "inside_margin_m": 0.005,
                                 "coverage_required": 1.0, "basis": "synthetic rehearsal"}}
        consumer = native.ChenT05Consumer(service, session.id, native_task, binding,
            observation_sources=("fixture.observation",), allow_synthetic=True)

        async def observe(command, requested):
            revision = agent.scenes[session.id].snapshot.map_version
            decision = native.Decision("call_tool", {"name": "fixture.place", "arguments": {
                "item_id": requested["item_id"], "receptacle_id": box, "scene_version": revision}})
            row = await agent._dispatch(session, decision, 0, 20)
            execution, = memory.search(filters={"call_id": row["call_id"], "domain": native.Domain.EXECUTION,
                                                 "event_type": "tool_finished", "status": "completed"}, limit=1)
            case = native._case(agent, session, consumer, requested["goal_id"], execution)
            if outcome == "outside":
                pose = next(o["payload"] for o in case["observations"] if o["payload"]["kind"] == "object_pose")
                pose["center"][0] = 1.0
            if outcome == "missing":
                case["observations"] = [o for o in case["observations"] if o["payload"]["kind"] != "object_pose"]
            record = memory.write(native.Record(session_id=session.id, task_id=session.task_id,
                source="fixture.observation", domain=native.Domain.STATE, event_type="tool_finished",
                status="completed", payload={"result": {"payload": {"raw": {"li_effect_case": case}}}},
                resource_refs=tuple(native.ResourceRef(**r) for r in case["resources"])))
            return {"observation_record_id": record.id, "execution_call_id": execution.call_id,
                    "scene_version": revision}

        directory = Path(__file__).resolve().parent
        nav_scene = planner.load_scene(directory, directory / "overlay.json")
        executor = nav.SimulatedExecutor("hall")
        task = {"record_id": session.task_id, "visits": ["open box", "red marker"]}
        return await run_with_placements(task, nav_scene, planner.planner.LocalBackend(),
            planner.read_json(planner.DEFAULT_LIBRARY), "hall", out / "v4", executor,
            nav.SimulatedObserver(executor), consumer=consumer, observe_placement=observe,
            placements={"visit_001": {"target_object_id": 12, "goal_id": goals[0]["goal_id"],
                                     "item_id": goals[0]["object_id"], "receptacle_id": box}})
    finally:
        await service.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--outcome", choices=("inside", "outside", "missing"), default="inside")
    args = parser.parse_args()
    report = asyncio.run(rehearse(args.framework_root, args.out, args.outcome))
    print(json.dumps({"task_status": report["task_status"], "stop": report["stop"]}, ensure_ascii=False))
    sys.exit(0 if report["stop"] is None else 3)
