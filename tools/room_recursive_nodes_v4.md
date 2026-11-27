# Room-recursive v4: one node, one verdict, one memory commit

New opt-in entry: `python tools/room_recursive_nodes_v4.py`.
The existing `room_recursive_segments_v3.py` remains the aggregate symbolic planner
for historical comparisons. No old run, source lock or catalogue is rewritten.

## Order and boundaries

For each visit, bind only the current target and its recorded room, and compute the
BFS route with the existing `room_plan.plan_leg`. Same-referent revisits reuse the
same-task identity; the model backend saves that global binding request. Revisit
events still run their own node stages and verification. An injected identity drift
stops the task.

From the **committed current room**, select only the next node:

1. A user-requested `--via` stop in this room, if any remain.
2. Otherwise, the portal passage toward the next room.
3. Or the locked target if already in the target room.

Load that room's real source nodes, geometry and induced relations, preserving
source uncertainty flags. Run decomposition, local-role binding and skill matching
for **exactly one action/role/step**. Exit roles are topology portal references, never
invented scene objects. Other roles bind only active current-room objects; absent
`active` keeps the historical default of true. Write the node engineering JSON
**before** any adapter preparation/submission. Then:

`submit -> terminal feedback -> separate observation -> Verification -> record attempt in memory`

**Every dispatched attempt is recorded, for every verdict.** Only `success`
advances confirmed room/completion/binding state and allows the next node's planning.
Success appends the attempt and advances confirmed state in the same atomic snapshot
commit. Failure or uncertain appends only the attempt, then stops with root
`plan: null`; no retry, speculative subsequent node or speculative room handover.
A portal needs an
observation of the **destination room**: arriving at the door in the original room
does not pass. All `--via` stops, including multiple stops within one room, are
separate boundaries.

The root is an execution/session evidence report, **not a combined plan**:
`plan: null`, `usable_as_plan: false` even after success. Its `task_status` is
`completed` or `stopped`; `execution_report.verified_nodes` indexes the immutable
individual plans and verdicts. Successful completion is within the declared
simulation/replay scope, never proof of physical arrival.

## Offline commands

Run from the repository root. Use a new output directory for each run.

```sh
# Cross a doorway, reach the box, then return to the red marker.
python tools/room_recursive_nodes_v4.py \
  --scene-dir examples/room_recursive --overlay examples/room_recursive/overlay.json \
  --start-region hall --visit "open box" "red marker" \
  --out-dir outputs/rr_nodes_v4_success_new

# Stop at the first portal: approach to the door is NOT a passage.
python tools/room_recursive_nodes_v4.py \
  --scene-dir examples/room_recursive --overlay examples/room_recursive/overlay.json \
  --start-region hall --visit "open box" \
  --sim-fault node_001=stall_at_door --out-dir outputs/rr_nodes_v4_failure_new

python -m unittest embodied_pipeline.tests.test_room_recursive_nodes_v4_offline -v
```

Single-line commands work in PowerShell; the backslashes above are shell line
continuations. The source defaults, controlled `--instruction` grammar, `--visit`,
`--bindings`, backend options and v0.3.2 catalogue come from the v3 CLI.
`--scene-dir`, `--overlay` and `--skill-library` select other compatible inputs.
The built-in planner produces navigation nodes. The optional placement host below
consumes separate execution and observation records for an explicitly mapped visit.

New flags:

| Flag | Meaning |
| --- | --- |
| `--executor simulated` | Default symbolic world; no robot dispatch |
| `--executor replay:FILE` | Recorded controller feedback keyed by `node_NNN` |
| `--observer simulated` | Default observer of the same synthetic world |
| `--observer replay:FILE` | Separately supplied observation records, unchanged |
| `--executor/--observer module:factory` | Inject trusted adapters; factory takes no arguments |
| `--verifier arrival` | Default observation-based region/object predicate check |
| `--verifier module:factory` | Inject serialized/native `ToolResult.verification` producer |
| `--acknowledge-adapter-code` | Required for custom adapter imports; not robot permission |
| `--dispatch-registry DIR` | Persistent at-most-once claims; mandatory for custom adapters |
| `--max-polls 10` | Bounded polling after submit; no new submit |
| `--sim-fault node_NNN=FAULT` | Repeatable fault injection; see below |
| `--record-id ID` | Stable external task identity; required for replay/external adapters |

Faults: `fail`, `unknown`, `stall_at_door`, `wrong_object`, `no_observation`.
Without an explicit record ID, wholly simulated CLI runs get a fresh UUID-based
session identity. An explicit record ID keeps `command_id=record_id:node_NNN`
stable across runs. Real execution permission is always false in built-in commands.

Exit codes: **0** completed in the stated evidence scope, **3** stopped with root
report, **2** input/usage/existing-directory error.

## What is wired

- Real research implementations of BFS, room slicing, grounding validators and
  skill checks. Four planning callbacks reuse the v3 backend; `local` is the default.
  The optional model backend retains its explicit paid opt-in, request cap and
  audited one-attempt transport. No live model call was made for this change.
- Execution adapters use the existing `ControllerAdapter` method boundary:
  `prepare(command, binding)`, `submit(command, prepared)`, `poll(command_id)`,
  `cancel(command_id)`. `prepare` must return `status: prepared` and the same
  command ID. The loop does not automatically cancel or retry uncertain actions.
  A host adapter must bound each synchronous method's execution time; `max-polls`
  limits the number of polls, not a blocking external method's duration.
- Correlated `go_feedback` uses the existing `navigation_outcome.outcome` reducer.
  GO/ROS success remains controller evidence, not independently verified arrival.
- The verifier accepts the **serialized or dataclass** common-framework
  `ToolResult.verification` boundary (`subject`, `conclusion`, `reason`, `evidence`,
  `related_call_id`, `failure_type`). Native `ResourceRef.id` may be present.
  Anchored URI, media type, call ID and observation SHA must match. This is boundary
  compatibility, **not** an assembled common-framework Agent/ToolRouter.
- No Li containment algorithm is used for navigation. No TCP/ROS dispatch,
  real navigation observation, sensor calibration or hardware verification is wired.

`SimulatedObserver` is separate code but shares the executor's synthetic world. It
explicitly sets `independent_of_executor: false`. Its success only demonstrates the
ordering and reducer. Replay observations can be independent supplied evidence;
their provenance assertion is trusted input, not authentication by this program.
All built-in reports keep `physical_arrival_verified: false`.

## Adapter and replay records

Each adapter has `mode` and `source`. An observer implements `observe(command)`.
A verifier implements `verify(command, receipt, observation, evidence_ref)`.
Custom implementations are trusted Python code, not isolated plugins. Production
use still needs separate authorization, calibrated observations and transport
timeouts; none is supplied by `--acknowledge-adapter-code`.

Replay controller file:

```json
{
  "node_001": {
    "command_id": "my-task:node_001",
    "status": "succeeded",
    "action_started_at": 100,
    "action_finished_at": 110
  }
}
```

Separately supplied replay observation file:

```json
{
  "node_001": {
    "observation_id": "observation-unique-1",
    "source": "independent_fixture_observer",
    "synthetic": true,
    "independent_of_executor": true,
    "task_id": "my-task",
    "node_id": "node_001",
    "command_id": "my-task:node_001",
    "scene_sha256": "<exact hash of the loaded scene, recorded in input.json>",
    "observed_at": 111,
    "robot_region_id": "<observed room>",
    "near_object_ids": [133]
  }
}
```

These snippets describe the format, not observations of the real scene. Use
`--executor replay:controller.json --observer replay:observations.json --record-id
my-task` with a new output directory and a deliberate persistent registry.
The offline regression constructs a complete, separate synthetic replay fixture.
Replay preserves original action/observation times; it does not replace them with
current time. Require finite timestamps with `start <= finish <= observed` and
`observed - finish <= 300s`. Missing, NaN, wrong-call, wrong-scene, reused or
unattested observations cannot advance confirmed state; their uncertain attempts
are still recorded. External adapters must use a
consistent clock and supply the observed room and near-object predicates.

## Files, memory and duplicate protection

Per node: `room_payload.json`, `decomposition.json`, `binding_proposal.json`,
`skill_proposal.json`, **`engineering_plan.json`**, `dispatch.lock`, `prepared.json`,
`dispatch_record.json`, `observation.json`, `verdict.json`. Planning failure writes
an incomplete node engineering JSON. Plans are immutable dispatch-time snapshots;
execution and verification results are separate files.

Root: `input.json`, visit binding records, `events.jsonl`, `task_memory.json`,
`memory_log.jsonl`, root `engineering_plan.json`, and `stop.json` when stopped.
Memory schema `node_loop_memory_v2_every_dispatched_attempt` adds an ordered
`attempts` array. Each entry contains the node/visit/call identity, target object
or portal and requested local intent, involved objects, skill steps, supplied
constraints, controller feedback, reported observation position/provenance,
verification result, and evidence file paths with SHA256 values. Missing evidence
has a null hash and a read error. Held objects are null/unknown: navigation does not
observe them. Unsupplied constraints and positions stay null; expected destination
values are never substituted for missing observations. Reported positions remain
distinct from the confirmed `current_room`, including on failure.

Confirmed room/local bindings, completed nodes/visits/intents, referents and
verification records change only on success. The journal and event record identify
`commit_kind: verified_success` or `attempt_only`. Root `partial_evidence` includes
the recorded attempt count and an ordered index, based on the last successfully
replaced memory snapshot. Revisited objects retain their identity and get distinct
visit/node attempts. Evidence and node plan bytes are rechecked before success.

The attempt boundary is invocation of `executor.submit`, not the claim or
`prepare`. Planning ambiguity, duplicate claims and preparation failures produce
no attempt entry. If `submit` raises, acknowledgement may have been lost: record
one uncertain attempt, retain the claim, and stop. Missing observations, observer
or verifier exceptions and failed/uncertain verdicts likewise leave one attempt.
Receipt/verdict write failures fall back to an uncertain attempt if memory storage
is still writable; missing files are explicit in the evidence references.

Memory uses pending write -> fsynced commit journal -> atomic snapshot replacement.
If snapshot replacement fails, stop before another planning request. The durable
journal is authoritative; the snapshot can lag. No automatic resume is implemented.
Unwritable storage or process termination can leave incomplete artifacts needing
operator review; they never authorize another node. Attempt history is committed
after the verdict, not a crash-proof streaming update during execution. Existing
claims/dispatch evidence remain the recovery clues if execution is interrupted.

Before calling the executor, exclusively claim a hash of the stable command ID in
the registry (default: output parent's `.node_v4_dispatch_claims`). Claims are never
automatically released, even on preparation/transport failure. A new output
directory alone cannot bypass the same task/node claim. No automatic retry or
resume exists. Do not delete claims, change a real task ID or swap registries to
retry an unknown physical action; reconcile its state first. This is a local
filesystem guarantee, not distributed controller deduplication.

No new flags are required for attempt recording. `observer.observe(command)` stays
the reserved observation Skill interface; this change connects no real robot,
sensor or model and adds no automatic retry.

For the published V3/V4 regression on Windows, set `TMP`, `TEMP`, `TMPDIR` to the same
short writable native directory before running:

```sh
python -m unittest embodied_pipeline.tests.test_room_recursive_nodes_v4_offline embodied_pipeline.tests.test_room_recursive_segments_v3_offline -q
```

## Verify a placement at a visit

The standalone navigation loop runs without HumanoidAgent. In a host with the
619 first-test delivery (tested at `8ec3816`), await
`embodied_pipeline.room_recursive.placement_v4.run_with_placements` on the
consumer's owning event loop. Pass the usual V4 arguments, the existing
`ChenT05Consumer`, a visit-to-goal mapping, and an async observation callback.
The CLI accepts the same integration through `--placement-host module:factory`,
`--record-id NATIVE_TASK_ID` and `--acknowledge-adapter-code`. The factory takes
the task ID and returns an async context manager exposing `consumer`, `placements`
and `observe_placement`. Host startup and shutdown remain with that context manager.

Each visit mapping declares the local navigation target ID and the native goal,
item and receptacle IDs. The host owns this cross-scene identity mapping. After
confirmed terminal arrival, the callback receives the navigation command and
mapping and supplies the **separate placement** execution call ID, original
observation record ID and expected native scene revision. The native consumer
invokes Li's registered `li.verify_effect` and owns evidence validation and native
scene evolution. A host can explicitly supply its native `retain_effect_ids`.
The 619 client's navigation approval authorizes only its navigation goal.

The node directory stores the arrival verdict and a separate `placement_verdict.json`.
The latter retains native record IDs, item/goal identities and original conclusion.
Task memory records the placement check whatever its outcome. Only success completes
that visit and permits planning the next. Failure, uncertainty or a host exception
stops the loop with the last verified navigation position. A recorded placement
check describes that attempt at its source revision.

### Reproduce with the original verifier

Use a local 619 checkout containing `deliveries/619_first_test` and a Python
environment with its declared dependencies. Run the following from this repository.
All robot actions and observations in this example are synthetic. The navigation
planner, native verification tool, native journal and V4 memory writer are exercised.
The rehearsal checks placement of the first item followed by a navigation visit.

```sh
python examples/room_recursive/native_619_demo.py \
  --framework-root /path/to/HumanoidAgent-619-first-test --out runs/inside
```

Use `--outcome outside` or `--outcome missing` with a fresh output directory to
reproduce a controlled stop (exit 3). Set `HUMANOIDAGENT_619_ROOT` to the checkout
path to run `python -m unittest embodied_pipeline.tests.test_room_recursive_placement`.
The 619 navigation UI uses its original arrival and manual-send flow. A live
manipulation host must supply its own placement executor and observation source.
