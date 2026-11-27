"""Consume a host-owned placement observation on the HumanoidAgent event loop."""

import asyncio
from copy import deepcopy

from . import node_loop_v4


async def run_with_placements(task, *args, consumer, placements, observe_placement, **kwargs):
    """Run V4 while the native host keeps ownership of its session and evidence.

    placements maps V4 visit IDs to target_object_id (local), goal_id, item_id
    and receptacle_id (native). observe_placement(command, binding) is async and
    returns observation_record_id, execution_call_id and scene_version from the
    external placement. Call from the native consumer's owning event loop.
    """
    session = consumer.agent.sessions[consumer.session_id]
    if session.task_id != task["record_id"]:
        raise ValueError("V4 record_id must identify the native placement task")
    placements = deepcopy(placements)
    if not placements:
        raise ValueError("the placement host must specify at least one visit")
    for binding in placements.values():
        goal = consumer.goals[binding["goal_id"]]
        if (type(binding["target_object_id"]) is not int
                or goal["object_id"] != binding["item_id"]
                or goal["container_id"] != binding["receptacle_id"]):
            raise ValueError("visit binding differs from native placement goal")
    owner = asyncio.get_running_loop()

    async def consume(command, binding):
        source = await observe_placement(deepcopy(command), deepcopy(binding))
        observation_id = source["observation_record_id"]
        call_id = source["execution_call_id"]
        revision = source["scene_version"]
        ledger = consumer.agent.ledgers[session.id]
        active = next((g for g in ledger.active_goals() if g.item_id == binding["item_id"]), None)
        if (not call_id or not active or active.execution_call_id != call_id
                or active.execution_action != "place" or active.receptacle_id != binding["receptacle_id"]):
            raise ValueError("placement call differs from the active native goal")
        receipt = await consumer.consume(binding["goal_id"], observation_id, expected_revision=revision,
                                         retain_effect_ids=tuple(source.get("retain_effect_ids", ())))
        result = {"conclusion": "uncertain", "native_receipt": receipt,
                  "placement_call_id": call_id, "original_observation_id": observation_id}
        if receipt["native_status"] != "completed":
            return dict(result, reason="native verification did not complete")
        record = consumer.agent.memory.evidence(receipt["verification_record_id"])
        execution = consumer.agent.memory.evidence(receipt["execution_record_id"])
        verification = record.payload["result"]["verification"]
        if (receipt["session_id"] != session.id or receipt["task_id"] != session.task_id
                or receipt["original_observation_id"] != observation_id or receipt["scene_before"] != revision
                or execution.call_id != call_id or verification["related_call_id"] != call_id
                or verification["subject"] != binding["item_id"]
                or verification["conclusion"] != receipt["conclusion"]
                or receipt["conclusion"] not in ("success", "failure", "uncertain")):
            raise ValueError("native verification receipt differs from the placement")
        return dict(result, conclusion=receipt["conclusion"], reason=verification["reason"])

    def check(command, binding):
        return asyncio.run_coroutine_threadsafe(consume(command, binding), owner).result()

    return await asyncio.to_thread(node_loop_v4.run_task, task, *args,
                                   placement_bindings=placements, verify_placement=check, **kwargs)
