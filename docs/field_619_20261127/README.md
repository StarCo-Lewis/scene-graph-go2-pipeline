# 619 G1 field client and navigation handoff

The Windows field console plans one V4 node at a time. It can run the local backend or send a scene and instruction to Qwen after operator approval. For the 619 navigation handoff it reads a fresh localized pose, proposes a stand point, and waits for an explicit single-goal approval. The navigation team's FAST-LIO, LiveBEV and action server supply localization and robot control. This repository contributes the client, the authenticated bridge extension and the planning handoff.

## Run the public example

Use Python 3.10 or later with Tk. From the repository root:

```bash
python -B -m embodied_pipeline field-console --g1-619 --smoke-test
python -B -m unittest embodied_pipeline.tests.test_field_console_v4 embodied_pipeline.tests.test_619_livebev_pose.BridgeTests
```

Remove `--smoke-test` to keep the window open. A clean checkout opens the bundled synthetic scene. Select local planning and simulated execution in the V4 planning tab to try an instruction such as `Navigate to the chair (ID 2).` Select the declared single scope for this fixture.

For site testing, place the authorized scene files (`scene_graph.json`, `scene_graph_edges.json`, `scene_metadata.json`) under `outputs/real_scene_runs/d3_619_graph_20261022_094742_334872/scene/` or select the real scene with `--scene`. Place the matching navigation team's grid at `embodied_pipeline/ui/assets/navigation_619/619_map_v1_clean_5cm.npz`. The navigation map and site recordings are supplied separately. The desktop executable can also be selected via `FIELD_UI_PYTHON`.

## Changes tested

- An explicit initialization request publishes a 619 pose seed and waits for its corresponding arrow echo before starting localization. A fresh measured robot pose supplies the client fields. See the [bridge extension](../../tools/619_livebev/README.md).
- The first valid pose fills a stand point for the current node. Pose refreshes retain the goal and the operator's clearance entry. An explicit recalculation replaces the candidate. A temporary loss of registration suspends dispatch.
- Approval identifies the current node, connection and reviewed goal. Dispatch errors identify the failed check in the terminal record. A navigation result returns control to the planner for an independent post-action observation.

## Field record

One request for the floorboard (ID 119) was accepted. The controller reported `arrived` after 13.835 seconds. The operator ended the node during independent verification, so the final task state was `stopped` with reason `uncertain`. The [field record](result.json) contains the correlated result and source hashes. This is one run.

Earlier in the day a navigation request was rejected while the navigation service was waiting for a pose. In a separate run, approval succeeded but a client-side ValueError stopped dispatch before submission. That earlier terminal record lacks the exception message, so its exact failing predicate cannot be established retrospectively. The installation test also reproduced a patch mismatch caused by CRLF in the deployed Linux Python file; the updated installer preserves its original line endings.

The release was checked offline with a clean synthetic-scene GUI launch. With the private site inputs provisioned in an isolated copy, 71 tests passed across the V4 console, node handoff, 619 panel and pose extension. Model transport, ROS and the robot were not contacted by those tests.

The public-only command above passed 31 tests without the private scene or grid. The synthetic chair task also completed with the local backend and simulated execution.
