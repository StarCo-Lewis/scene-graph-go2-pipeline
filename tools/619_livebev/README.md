# 619 LiveBEV localization extension

The Windows field console uses the existing authenticated TCP connection. Install the two server-side files on the navigation repository version that provides `posnav/bridge/tcp_bridge.py`. The console detects support from the `livebev` member of the bridge hello/status response. No additional listening port or credentials are used.

## Field installation

From WSL, run this command in the directory containing the extension files:

```bash
bash ./install_readonly_wsl.sh
```

Run while idle with port 8888 free. The installer checks and applies the patch to a private copy. The November 27 PC2 bridge uses CRLF on Linux; the installer handles that during the patch and preserves the deployed newline style. On a new installation it prints the path to a byte-for-byte backup of the original bridge. The launcher loads the 619 map configuration and starts the bridge in the foreground with motion forwarding disabled. Keep the terminal open for the client test.

## Behavior

- The extension reads `action.coordinate_frame` and `action.map_from_scene_xy_yaw` from the same YAML as the navigation launcher. It uses the action server's identity transform default if the transform field is absent. Input uses scene metres and radians. The ROS initial-pose message uses frame `map` and a yaw quaternion. Measured poses use the inverse transform.
- Status comes from `/g1/live_bev/status`. Its `pose` is the selected seed. Only fresh `PoseStamped` messages on `/g1/live_bev/robot` provide measured positions. The 619 field check requires running localization and ICP fitness of at least 0.99. Both message timestamps and receipt age are checked for the robot pose; periodically published status must also stay fresh.
- An authenticated `livebev_initialize` request is allowed with motion disabled. It publishes one `PoseWithCovarianceStamped` on `/g1/live_bev/initialpose_2d`. Only the matching accepted `/g1/live_bev/initial_arrow` echo (original stamp, map frame and pose) triggers one `/g1/live_bev/start` request. A successful service reply still waits for measured localization. No automatic retries, reset, stop or navigation command are issued by this extension.
- The TCP navigation goal and its approval process are unchanged. The operator reviews the derived stand point and explicitly approves each goal. Live robot, registration accuracy, and the deployed navigation version require on-site verification.
