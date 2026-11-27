"""Field-console tab: 619 G1 single numeric stand-pose goal (joint-test note v2).

Standalone use is independent of scene objects, engineering plans and start
poses. Optionally, a running V4 task with execution=field_g1_619 binds its
current node here: source_action_id comes from the node, the stand pose is
entered/confirmed on site (optionally prefilled from an existing navigation
point table or map candidate), approval and the single send go through the
V4 rendezvous, and only the correlated terminal is forwarded to V4.
Reuses NavigationClient / Ros2NavigationClient through G1Controller; the Tk
after() loop pumps client events. Nothing is sent without both on-site
confirmations plus a single-use approval dialog, and nothing is resent.
"""
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import uuid
import math
import time

from .._legacy import ROOT
from ..execution import g1_619_call as g1
from ..execution.navigation_contract import node_navigation_steps
from ..execution.navigation_free_space import free_approach, preview_approach, scene_grid
from . import navigation_controls as nav
from . import field_backend as files, v4_field_bridge as bridge, v4_field_runner as runner
from .v4_controls import scope_summary

LOG_PARENT = ROOT / "outputs/real_scene_runs"
# Same direct-ROS2 journal as the legacy page: one durable pending_goal.json.
ROS2_RUNTIME = ROOT / "outputs/field_control_state/ros2_direct"
TRANSPORT_LABELS = {"TCP 网桥": "tcp", "ROS2 直连": "ros2"}
G1_EXECUTION = bridge.G1FieldExecutor.mode
POSE_KEYS = (("gx", "g_x", "x"), ("gy", "g_y", "y"), ("gyaw", "g_yaw", "yaw"))
OPERATOR_TEXT = ("现场人员确认：遥控器在手、周围净空、无人员/桌椅变动、机器人姿态正常，"
                 "允许本次单目标（导航侧 static_test 无动态避障；有变化先停下问人）")
FRAME_TEXT = "导航侧确认：619 地图与 IMU 参考点一致（LiveBEV READY、ICP≥0.99 等由导航侧自检）"


class G1Panel(ttk.Frame):
    def __init__(self, parent, console, controller=None):
        super().__init__(parent, padding=12)
        self.console = console
        # Resolve nav.PENDING at use time: the one lock shared with legacy/V4.
        self.ctl = controller or g1.G1Controller(LOG_PARENT, ROS2_RUNTIME,
                                                 pending_path=lambda: nav.PENDING)
        self.transport = tk.StringVar(value="TCP 网桥")
        self.host = tk.StringVar(value=g1.DEFAULT_HOST)
        self.port = tk.StringVar(value=str(g1.DEFAULT_PORT))
        self.token = tk.StringVar()
        self.inputs = {k: tk.StringVar() for k in
                       ("gx", "gy", "gyaw", "source_action_id", "request_id",
                        "clearance_m", "clearance_source")}
        self.operator_ok = tk.BooleanVar(value=False)
        self.frame_ok = tk.BooleanVar(value=False)
        self.next_step = tk.StringVar()
        self.hold_note = tk.StringVar()
        self.handshake = tk.StringVar(value="尚未握手。只读握手不发送目标。")
        self.outcome = tk.StringVar(value="尚无请求。")
        self.decision = tk.StringVar(value="")
        self.hold_text = tk.StringVar(value="")
        self.log_text = tk.StringVar(value="日志：首次连接时在新目录创建")
        self.v4 = None  # Current bound V4 node (field_g1_619 only).
        self.v4_instruction = tk.StringVar()
        self.v4_text = tk.StringVar(value="未绑定 V4 节点：本页按单独数值目标使用。")
        self.v4_scope = tk.StringVar()
        self.v4_start = {k: tk.StringVar() for k in ("x", "y", "yaw")}
        self.live_state = "unsupported"
        self.live_until = 0.
        self.live_request_until = 0.
        self.live_values = None
        self.updating_start = False
        self.live_label = tk.StringVar(value="定位：等待连接 619 网桥")
        for var in self.v4_start.values():
            var.trace_add("write", self.refresh_v4_pose)
        self.bounds, self.bounds_error = None, None
        try:
            self.bounds = g1.map_bounds()
        except Exception as exc:  # Advisory only; sending never depends on it.
            self.bounds_error = str(exc)
        for var in self.inputs.values():
            var.trace_add("write", self.inputs_changed)
        self.build()
        # Explicit initial states: no send/cancel/disconnect before a handshake; resolve
        # only when a restored hold (e.g. unresolved_previous_send) exists.
        self.resolve_button.configure(state="normal" if self.ctl.holds else "disabled")
        self.after(200, self.poll)

    def build(self):
        ttk.Label(self, text="619 G1 单次数值目标（桌前站位 X/Y/yaw）｜可单独使用，或接 V4 当前节点；"
                  "无默认目标｜每次批准只发一次、不自动重发｜arrived 只交回任务层",
                  foreground="#8a4b0f", wraplength=980).pack(fill="x", pady=(0, 8))
        self.build_v4_section()
        conn = ttk.LabelFrame(self, text="1 · 只读握手（坐标标识必须是 619 全标识；803 可能同 IP）", padding=8)
        conn.pack(fill="x")
        row = ttk.Frame(conn)
        row.pack(fill="x")
        self.transport_box = ttk.Combobox(row, textvariable=self.transport, state="readonly",
                                          values=list(TRANSPORT_LABELS), width=10)
        self.transport_box.pack(side="left")
        for label, var, width in (("IP", self.host, 16), ("端口", self.port, 6)):
            ttk.Label(row, text=label).pack(side="left", padx=(10, 2))
            ttk.Entry(row, textvariable=var, width=width).pack(side="left")
        ttk.Label(row, text="口令").pack(side="left", padx=(10, 2))
        self.token_entry = ttk.Entry(row, textvariable=self.token, show="*", width=22)
        self.token_entry.pack(side="left")
        ttk.Label(row, text="（留空则读 FIELD_BRIDGE_TOKEN；从不落盘）").pack(side="left", padx=4)
        self.connect_button = ttk.Button(row, text="只读握手", command=lambda: self.guard(self.connect))
        self.connect_button.pack(side="left", padx=6)
        self.disconnect_button = ttk.Button(row, text="断开", state="disabled",
                                            command=lambda: self.guard(self.disconnect))
        self.disconnect_button.pack(side="left")
        ttk.Label(conn, textvariable=self.handshake, wraplength=980).pack(fill="x", pady=(6, 0))

        goal = ttk.LabelFrame(self, text="2 · 目标与现场确认（米/弧度，IMU 参考点；s_* 固定 0，仅记录不重置定位）",
                              padding=8)
        goal.pack(fill="x", pady=8)
        grid = ttk.Frame(goal)
        grid.pack(fill="x")
        fields = (("目标 X (m)", "gx", 10), ("目标 Y (m)", "gy", 10), ("yaw (rad, ±π)", "gyaw", 10),
                  ("source_action_id（Agent 调用编号）", "source_action_id", 26),
                  ("request_id（可选，规范 UUID）", "request_id", 38),
                  ("人工确认离桌/墙/沙发净空 (m, ≥0.45)", "clearance_m", 10),
                  ("净空确认来源（谁/如何）", "clearance_source", 38))
        self.entries = {}
        for i, (label, key, width) in enumerate(fields):
            ttk.Label(grid, text=label).grid(row=i // 3, column=(i % 3) * 2, sticky="w", padx=(0, 4), pady=2)
            entry = ttk.Entry(grid, textvariable=self.inputs[key], width=width)
            entry.grid(row=i // 3, column=(i % 3) * 2 + 1, sticky="w", padx=(0, 14), pady=2)
            self.entries[key] = entry
        ttk.Checkbutton(goal, text=OPERATOR_TEXT, variable=self.operator_ok).pack(anchor="w", pady=(6, 0))
        ttk.Checkbutton(goal, text=FRAME_TEXT, variable=self.frame_ok).pack(anchor="w")
        actions = ttk.Frame(goal)
        actions.pack(fill="x", pady=(6, 0))
        self.send_button = ttk.Button(actions, text="批准并发送一次", style="Primary.TButton",
                                      state="disabled", command=lambda: self.guard(self.send))
        self.send_button.pack(side="left")
        self.cancel_button = ttk.Button(actions, text="请求取消（不是急停）", state="disabled",
                                        command=lambda: self.guard(self.ctl.cancel))
        self.cancel_button.pack(side="left", padx=8)

        result = ttk.LabelFrame(self, text="3 · 终态与 Agent 下一步", padding=8)
        result.pack(fill="x")
        ttk.Label(result, textvariable=self.outcome, wraplength=980).pack(fill="x")
        ttk.Label(result, textvariable=self.decision, wraplength=980, foreground="#17253e").pack(fill="x")
        ttk.Label(result, textvariable=self.hold_text, wraplength=980, foreground="#b42318").pack(fill="x")
        hold = ttk.Frame(result)
        hold.pack(fill="x", pady=4)
        ttk.Label(hold, text="现场核查/复位/问人结论").pack(side="left")
        ttk.Entry(hold, textvariable=self.hold_note, width=60).pack(side="left", padx=4)
        self.resolve_button = ttk.Button(hold, text="记录并解除停止条件", state="disabled",
                                         command=lambda: self.guard(self.resolve))
        self.resolve_button.pack(side="left")
        step = ttk.Frame(result)
        step.pack(fill="x")
        ttk.Label(step, text="Agent 下一步").pack(side="left")
        ttk.Entry(step, textvariable=self.next_step, width=60).pack(side="left", padx=4)
        self.next_button = ttk.Button(step, text="记录下一步与时间", state="disabled",
                                      command=lambda: self.guard(self.record_next))
        self.next_button.pack(side="left")
        ttk.Label(self, textvariable=self.log_text, foreground="#475569").pack(fill="x", pady=(8, 0))

    def build_v4_section(self):
        api = self.console.api
        box = ttk.LabelFrame(self, text="0 · Agent 规划（V4）→ 当前节点到本页单发 → 回执 → 独立观察 → 下一节点",
                             padding=8)
        box.pack(fill="x", pady=(0, 8))
        row = ttk.Frame(box)
        row.pack(fill="x")
        ttk.Label(row, text="英文任务").pack(side="left")
        ttk.Entry(row, textvariable=self.v4_instruction, width=58).pack(side="left", padx=4)
        ttk.Label(row, text="规划").pack(side="left")
        ttk.Combobox(row, textvariable=api.v4_backend, values=("local", "WSL Qwen (paid)"),
                     state="readonly", width=16).pack(side="left", padx=4)
        self.v4_run_button = ttk.Button(row, text="运行 V4（本页逐节点执行）",
                                        command=lambda: self.guard(self.run_v4))
        self.v4_run_button.pack(side="left")
        row = ttk.Frame(box)
        row.pack(fill="x")
        ttk.Checkbutton(row, variable=api.single_scope,
                        text="无房间索引：我声明按单区导航（非实测房间/净空）").pack(side="left")
        ttk.Label(row, textvariable=self.v4_scope, foreground="#475569").pack(side="left", padx=8)
        ttk.Label(box, text="跨房间 overlay/声明起点、WSL Qwen 密钥在“规划 / V4”页填写；"
                  "D3619 实景无房间索引，不会自动当作房间。", foreground="#475569").pack(anchor="w")
        ttk.Label(box, textvariable=self.v4_text, wraplength=980, foreground="#17253e").pack(
            fill="x", pady=(4, 0))
        row = ttk.Frame(box)
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text="机器人当前位姿 X / Y（米）/ yaw（弧度）").pack(side="left")
        self.start_entries = []
        for key in ("x", "y", "yaw"):
            entry = ttk.Entry(row, textvariable=self.v4_start[key], width=10)
            entry.pack(side="left", padx=1)
            self.start_entries.append(entry)
        self.v4_map_button = ttk.Button(row, text="按当前位姿重算目标",
                                        state="disabled",
                                        command=lambda: self.guard(self.v4_map_candidate))
        self.v4_map_button.pack(side="left", padx=4)
        self.v4_table_button = ttk.Button(row, text="从已有导航点表取站位…", state="disabled",
                                          command=lambda: self.guard(self.v4_points_table))
        self.v4_table_button.pack(side="left")
        row = ttk.Frame(box)
        row.pack(fill="x")
        self.init_button = ttk.Button(row, text="用当前位姿初始化 LiveBEV", state="disabled",
                                     command=lambda: self.guard(self.initialize_localization))
        self.init_button.pack(side="left")
        ttk.Label(row, textvariable=self.live_label, wraplength=820).pack(side="left", padx=6)
        ttk.Label(box, text=f"候选只用 BBOX 外 {g1.MIN_CLEARANCE_M:g} m（619 初测值，不沿用映射页默认 0.4 m）"
                  "与栅格圆盘筛选；BBOX 距离≠现场净空，净空仍须人工确认并写来源。不会用物体中心。",
                  foreground="#475569").pack(anchor="w")
        row = ttk.Frame(box)
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text="独立观察：实际 region_id").pack(side="left")
        ttk.Entry(row, textvariable=api.observed_region, width=22).pack(side="left", padx=2)
        ttk.Label(row, text="确实到达物体 ID").pack(side="left")
        ttk.Entry(row, textvariable=api.observed_ids, width=10).pack(side="left", padx=2)
        self.v4_observe_button = ttk.Button(row, text="提交观察", state="disabled",
                                            command=lambda: self.guard(api.record_observation))
        self.v4_observe_button.pack(side="left", padx=2)
        self.v4_uncertain_button = ttk.Button(
            row, text="不确定 / 停止", state="disabled",
            command=lambda: self.guard(lambda: api.record_observation(True)))
        self.v4_uncertain_button.pack(side="left", padx=2)
        self.v4_stop_button = ttk.Button(row, text="停止 V4 等待（非急停）", state="disabled",
                                         command=lambda: self.guard(api.abandon_node))
        self.v4_stop_button.pack(side="left", padx=2)

    # -- actions ------------------------------------------------------------
    def guard(self, fn):
        try:
            fn()
        except Exception as exc:
            self.outcome.set("未执行：" + str(exc))
            self.console.log("619 G1：" + str(exc))

    def inputs_changed(self, *_):
        # Any edit invalidates the on-site confirmations for this request.
        self.operator_ok.set(False)
        self.frame_ok.set(False)
        if _ and self.v4:
            # Do not replace a target/clearance the operator has started editing.
            self.v4["awaiting_first_live_goal"] = False

    def connect(self):
        other = getattr(self.console, "controls", None)
        if other is not None and (other.active or (other.client and not other.client.closed.is_set())):
            raise ValueError("导航点映射/控制页已有连接或活动任务；先断开，避免两路同时控制。")
        mode = TRANSPORT_LABELS[self.transport.get()]
        self.ctl.connect(mode, self.host.get(), self.port.get(), self.token.get())
        self.update_localization({}, connected=False)
        self.token.set("")  # Do not keep the secret in the widget after use.
        self.handshake.set("正在只读握手（" + self.transport.get() + "），不发送目标…")
        self.log_text.set("日志：" + str(self.ctl.log.path))

    def disconnect(self):
        if self.ctl.trip is not None and not messagebox.askyesno(
                "断开不等于停止", "仍在等待终态。断开会请求取消但不保证停止，请用遥控器。确认断开？",
                parent=self):
            return
        self.ctl.disconnect()

    def send(self):
        if self.v4 is not None:
            return self.approve_v4()
        if self.v4_owns_page():
            raise ValueError("V4 现场任务（field_g1_619）正在运行：本页只发送已绑定的当前节点，"
                             "节点未就绪前不能单独发送。")
        values = {k: v.get() for k, v in self.inputs.items()}
        candidate = self.ctl.prepare(values["gx"], values["gy"], values["gyaw"],
                                     values["source_action_id"], values["request_id"],
                                     values["clearance_m"], values["clearance_source"], self.bounds)
        blockers = self.ctl.send_blockers(self.operator_ok.get(), self.frame_ok.get())
        if blockers:
            raise ValueError("；".join(blockers))
        goal = candidate["request"]["goal"]
        text = (f"向 {self.ctl.transport.upper()} 发送一个目标：\n"
                f"g_x={goal['g_x']}  g_y={goal['g_y']}  g_yaw={goal['g_yaw']} rad\n"
                f"source_action_id={candidate['request']['source_action_id']}\n"
                f"request_id={candidate['request_id'] or '客户端生成'}\n"
                f"净空 {candidate['clearance']['clearance_m']} m（{candidate['clearance']['source']}）\n"
                + (candidate["extent_advisory"] + "\n" if candidate["extent_advisory"] else "") +
                "只发一次，不自动重发。确认现场许可？")
        approved = messagebox.askyesno("619 G1 逐次批准", text, parent=self)
        rid = self.ctl.send_once(candidate, self.operator_ok.get(), self.frame_ok.get(), approved is True)
        for key in ("gx", "gy", "gyaw", "request_id", "clearance_m", "clearance_source"):
            self.inputs[key].set("")  # No reuse of a previous target.
        self.inputs_changed()
        self.outcome.set(f"已发送 request_id={rid}，等待 goal_accepted / goal_rejected…")
        self.decision.set("")

    def resolve(self):
        cleared = self.ctl.resolve_holds(self.hold_note.get())
        self.hold_note.set("")
        self.console.log("619 G1 停止条件已由现场解除：" + ",".join(cleared))

    def record_next(self):
        row = self.ctl.record_next_step(self.next_step.get())
        self.next_step.set("")
        self.decision.set(f"已记录 Agent 下一步（{row['decided_utc']}）：{row['agent_next_step']}")

    # -- V4 node hand-off ---------------------------------------------------------
    def v4_owns_page(self):
        api = self.console.api
        return bool(api.busy and api.running_execution == G1_EXECUTION)

    def run_v4(self):
        api = self.console.api
        text = self.v4_instruction.get().strip()
        visits = runner.parse_instruction(text)
        if self.ctl.trip is not None:
            raise ValueError("本页仍有未得到终态的请求；先核对。")
        api.engine.set("V4")
        api.v4_execution.set(G1_EXECUTION)
        self.console.instruction.delete("1.0", "end")
        self.console.instruction.insert("1.0", text)
        api.start("single_goal" if len(visits) == 1 else "ordered_goals")

    def bind_v4(self, folder, directory, node):
        """Bind the current V4 node; nothing is approved or sent here."""
        command = node["command"]
        try:
            self.v4_source_check(folder)
            step = node_navigation_steps(node)[0]
            target = step["arguments"]["target"]["element_id"]
            scene_node = next(n for n in self.console.scene["nodes"] if n["id"] == target)
        except Exception:
            bridge.abandon(folder, command)
            raise
        if self.v4 is not None:
            self.unbind_v4()
        self.v4 = {"folder": folder, "directory": directory, "command": command,
                   "target": target, "label": scene_node.get("object_tag"),
                   "segment": command.get("segment", {}).get("kind"),
                   "candidate": None, "config": None, "request_id": None,
                   "terminal_published": False, "pose_source": None}
        for key in ("gx", "gy", "gyaw", "request_id", "clearance_m", "clearance_source"):
            self.inputs[key].set("")
        self.inputs["source_action_id"].set(command["command_id"])
        self.entries["source_action_id"].configure(state="readonly")
        self.inputs_changed()
        self.v4_text.set(
            f"V4 当前节点 {command['node_id']}（{self.v4['segment']}）→ 目标 ID {target} "
            f"{self.v4['label']}｜有效定位首次回填目标后保留；如需更新请点「按当前位姿重算目标」。")
        self.v4["awaiting_first_live_goal"] = True
        if self.live_values is not None and self.localization_allows_goal():
            self.set_live_start(tuple(format(v, ".8f") for v in self.live_values))
            self.fill_first_live_goal()
        elif self.live_state == "unsupported":
            self.refresh_v4_pose()
            self.v4["awaiting_first_live_goal"] = True
        else:
            self.outcome.set("等待首次有效定位后回填本节点的目标站位。")
        try:
            self.console.tabs.select(self)
        except Exception:
            pass

    def unbind_v4(self):
        had_node = self.v4 is not None
        if self.v4 is not None and self.inputs["source_action_id"].get() == self.v4["command"]["command_id"]:
            self.inputs["source_action_id"].set("")
        self.v4 = None
        if had_node:
            if self.live_values is None:
                for var in self.v4_start.values():
                    var.set("")
            for key in ("gx", "gy", "gyaw", "clearance_m", "clearance_source"):
                self.inputs[key].set("")
        self.entries["source_action_id"].configure(state="normal")
        self.v4_text.set("未绑定 V4 节点：本页按单独数值目标使用。")

    def v4_source_check(self, folder):
        """The bound V4 source must be the D3619 619-frame scene, byte-identical to the job."""
        job = files.read(folder / "v4_job.json")
        raw_frame = files.read(folder / "scene/scene_metadata.json").get("coordinate_frame")
        frames = {"scene_snapshot": raw_frame,
                  "v4_overlay": job["scene"]["overlay"].get("coordinate_frame"),
                  "console_scene": self.console.scene["metadata"].get("coordinate_frame")}
        wrong = {k: f for k, f in frames.items() if f != g1.FRAME_619}
        if wrong:
            raise ValueError("V4 场景坐标系不是 619 全标识，不能交给 G1 页：" + repr(wrong))
        identity = job["scene_identity"]
        if (runner.scene_identity(files.load_scene(folder / "scene")) != identity
                or runner.scene_identity(files.load_scene(self.console.scene["folder"])) != identity
                or runner.scene_identity(self.console.scene) != identity):
            raise ValueError("当前场景文件/身份与 V4 任务绑定的不一致；不批准、不发送。")
        return job

    def require_unapproved_v4(self):
        if self.v4 is None:
            raise ValueError("没有绑定的 V4 节点。")
        if self.v4["config"] is not None:
            raise ValueError("当前节点已批准；不能再改站位或第二次批准。")
        return self.v4

    def fill_pose(self, value, source):
        v = self.require_unapproved_v4()
        goal = g1.build_goal(repr(float(value["x"])), repr(float(value["y"])),
                             repr(float(value["yaw"])))
        for key, field, _ in POSE_KEYS:
            self.inputs[key].set(repr(goal[field]))  # Resets both confirmations.
        for key in ("clearance_m", "clearance_source"):
            self.inputs[key].set("")
        v["pose_source"] = {**source, "values": {f: goal[f] for _, f, _ in POSE_KEYS}}
        self.outcome.set("已填入站位候选（未发送）：" + source["kind"]
                         + "；需现场确认净空≥0.45 m 与来源，并重新勾选确认。")

    def refresh_v4_pose(self, *_):
        if (self.updating_start or self.v4 is None or self.v4["config"] is not None
                or self.live_state != "unsupported"):
            return
        for key in ("gx", "gy", "gyaw", "clearance_m", "clearance_source"):
            self.inputs[key].set("")
        self.v4["pose_source"] = None
        values = [var.get().strip() for var in self.v4_start.values()]
        if any(values) and not all(values):
            self.outcome.set("请填完整现场起点 X、Y、yaw，随后自动更新目标站位。")
            return
        try:
            self.v4_map_candidate(preview=not any(values))
        except (ValueError, OSError, KeyError) as exc:
            self.outcome.set("无法自动填入目标站位：" + str(exc))

    def v4_map_candidate(self, *, preview=False):
        v = self.require_unapproved_v4()
        if not self.localization_allows_goal():
            raise ValueError("请等待有效定位后再重算目标。")
        node = next(n for n in self.console.scene["nodes"] if n["id"] == v["target"])
        # 619 initial value, deliberately not the legacy mapping page's 0.4 m default.
        standoff = g1.MIN_CLEARANCE_M
        grid = scene_grid(self.console.scene)
        if preview:
            start = None
            value = preview_approach(node, standoff, grid)
        else:
            start = {k: g1.parse_number(var.get(), "现场起点 " + k)
                     for k, var in self.v4_start.items()}
            value = free_approach(node, start, standoff, grid)
        self.fill_pose(value, {
            "kind": "map_bbox_preview" if preview else "map_bbox_candidate", "bbox_standoff_m": standoff,
            "bbox_standoff_is_not_site_clearance": True,
            "operator_start_pose": None if self.live_values is not None else start,
            "livebev_start_pose": start if self.live_values is not None else None,
            "policy": "BBOX ring + grid disc check; map order" if preview else
                      "existing navigation_free_space.free_approach (BBOX ring + grid disc check)",
            "not_object_centre": True, "robot_body_clearance_verified": False})

    def v4_points_table(self):
        v = self.require_unapproved_v4()
        path = filedialog.askopenfilename(title="选择 navigation_points.json",
                                          filetypes=[("JSON", "*.json")], parent=self)
        if not path:
            return
        value = nav.mapped_point(path, self.console.scene, v["target"])
        self.fill_pose(value, {"kind": "navigation_points_table", "file": str(path),
                               "target_element_id": v["target"],
                               "table_point_is_not_site_clearance": True})

    def v4_candidate(self):
        v = self.v4
        values = {k: var.get() for k, var in self.inputs.items()}
        if values["source_action_id"] != v["command"]["command_id"]:
            raise ValueError("source_action_id 必须取自当前 V4 节点。")
        return self.ctl.prepare(values["gx"], values["gy"], values["gyaw"],
                                values["source_action_id"], values["request_id"],
                                values["clearance_m"], values["clearance_source"], self.bounds)

    def approve_v4(self):
        v = self.require_unapproved_v4()
        if not self.localization_allows_goal():
            raise ValueError("等待 LiveBEV 返回新鲜、已配准的机器人位姿。")
        self.v4_source_check(v["folder"])
        candidate = self.v4_candidate()
        blockers = self.ctl.send_blockers(self.operator_ok.get(), self.frame_ok.get())
        if blockers:
            raise ValueError("；".join(blockers))
        if not candidate["request_id"]:
            candidate = {**candidate, "request_id": str(uuid.uuid4())}  # Bound by approval.
        goal = candidate["request"]["goal"]
        source = v["pose_source"]
        if not source or any(source["values"][f] != goal[f] for _, f, _ in POSE_KEYS):
            source = {"kind": "operator_entered_after_site_confirmation"}
        command = v["command"]
        config = {"execution": G1_EXECUTION, "command_id": command["command_id"],
                  "node_id": command["node_id"], "task_id": command["task_id"],
                  "target_element_id": v["target"], "request": candidate["request"],
                  "request_id": candidate["request_id"], "clearance": candidate["clearance"],
                  "pose_source": source, "operator_confirmed": True, "frame_confirmed": True,
                  "transport": self.ctl.transport, "client_connection_id": self.ctl.connection_id}
        text = (f"批准 V4 节点 {command['node_id']}（目标 ID {v['target']} {v['label']}）单发：\n"
                f"g_x={goal['g_x']}  g_y={goal['g_y']}  g_yaw={goal['g_yaw']} rad\n"
                f"站位来源：{source['kind']}\n"
                f"source_action_id={command['command_id']}\nrequest_id={candidate['request_id']}\n"
                f"净空 {candidate['clearance']['clearance_m']} m（{candidate['clearance']['source']}）\n"
                "只发一次，不自动重发；终态后需独立现场观察才推进 V4。确认现场许可？")
        if messagebox.askyesno("619 G1 · V4 节点逐次批准", text, parent=self) is not True:
            raise ValueError("未获本次逐次批准；不发送。")
        self.console.api.approve_node(config)
        v["candidate"], v["config"] = candidate, config
        self.ctl.ensure_log().write({"type": "v4_node_approved", "command_id": command["command_id"],
                                     "node_id": command["node_id"], "task_id": command["task_id"],
                                     "target_element_id": v["target"], "request_id": candidate["request_id"],
                                     "pose_source": source, "approval": "operator_dialog_single_use"})
        self.outcome.set("已批准当前 V4 节点，等待 V4 派发门后单发；不允许再次批准。")

    def dispatch_v4(self):
        """Called once when V4 publishes dispatch_ready for the bound, approved node."""
        v = self.v4
        if v is None or v["config"] is None or v["request_id"] is not None:
            raise ValueError("No approved, unsent G1 V4 node")
        candidate = v["candidate"]
        if not self.localization_allows_goal():
            raise ValueError("LiveBEV 位姿已过期或发生变化，请重新检查。")
        current = {k: self.inputs[k].get() for k in candidate["raw_inputs"]}
        if current != candidate["raw_inputs"]:
            changed = [key for key in current if current[key] != candidate["raw_inputs"][key]]
            raise ValueError("批准后输入发生变化：" + "、".join(changed))
        if not self.operator_ok.get() or not self.frame_ok.get():
            raise ValueError(f"派发时现场确认状态已变化：人员确认={self.operator_ok.get()}，"
                             f"导航侧确认={self.frame_ok.get()}")
        api = self.console.api
        config = v["config"]
        if (self.ctl.transport, self.ctl.connection_id) != (
                config["transport"], config["client_connection_id"]):
            raise ValueError("批准后连接已切换（transport/connection_id 变化）；旧批准作废，不发送。")
        self.v4_source_check(v["folder"])
        api.claim_node_send(v["config"])  # Live, unexpired authorization with the same config.
        try:
            rid = self.ctl.send_once(candidate, self.operator_ok.get(), self.frame_ok.get(), True)
        except Exception as exc:
            directory = bridge.channel(v["folder"], v["command"])
            if not (directory / "terminal.json").exists():
                bridge.publish(directory / "terminal.json", bridge.bound(
                    v["command"], status="unknown", **bridge.dispatch_error(exc),
                    dispatch_attempted="uncertain" if self.ctl.trip is not None else False))
            raise
        v["request_id"] = rid
        api.node_sent(rid)
        for key in ("gx", "gy", "gyaw", "request_id", "clearance_m", "clearance_source"):
            self.inputs[key].set("")
        self.inputs_changed()
        self.outcome.set(f"V4 节点已单发 request_id={rid}，等待终态；不自动发下一段。")

    def forward_v4_terminal(self, applied):
        v = self.v4
        if v is None or v["request_id"] is None or v["terminal_published"]:
            return
        rid, chosen, last = v["request_id"], None, self.ctl.last_terminal
        for row, verdict in applied:
            if row.get("type") == "execution_state_unknown" and row.get("request_id") == rid:
                chosen = (row, verdict)  # Unknown stops V4; the late result is only logged.
                break
            # Only the exact row that closed this request's trip, never a later
            # connection_lost (or anything else) from the same batch.
            if last and last["request_id"] == rid and row is self.ctl.last_terminal_row:
                chosen = (row, last["outcome"])
                break
        if chosen is None:
            return
        directory = bridge.channel(v["folder"], v["command"])
        status = "already_closed"
        if not (directory / "terminal.json").exists():
            status = bridge.g1_terminal(v["folder"], v["command"], rid, *chosen)
        v["terminal_published"] = True
        self.ctl.ensure_log().write({"type": "v4_terminal_forwarded", "request_id": rid,
                                     "command_id": v["command"]["command_id"], "v4_status": status,
                                     "advance_requires_independent_observation": True})
        self.v4_text.set(f"V4 节点 {v['command']['node_id']} 收到关联终态：{status}。终态不等于到达；"
                         "成功时请录入独立现场观察（实际 region 与确实到达的物体），否则 V4 已停止。")

    # -- event pump -----------------------------------------------------------
    def set_live_start(self, values):
        self.updating_start = True
        try:
            for key, value in zip(("x", "y", "yaw"), values):
                self.v4_start[key].set(value)
        finally:
            self.updating_start = False

    def fill_first_live_goal(self):
        if self.v4 and self.v4.get("awaiting_first_live_goal") and self.v4["config"] is None:
            self.v4["awaiting_first_live_goal"] = False
            self.guard(self.v4_map_candidate)

    def localization_allows_goal(self):
        if self.live_state == "unsupported":  # Legacy bridge / direct ROS workflow.
            return True
        return self.live_state == "ready" and time.monotonic() < self.live_until

    def update_localization(self, row, connected=True):
        loc = row.get("livebev")
        label = "等待定位连接" if not connected else "此连接未提供 LiveBEV 位姿接口"
        state = "unsupported" if not loc else "unavailable"
        values = None
        now = time.monotonic()
        if isinstance(loc, dict) and row.get("coordinate_frame") == loc.get("frame") == g1.FRAME_619:
            state = loc.get("state", "unavailable")
            labels = {"idle": "尚未定位，请填一次当前位姿后点初始化", "initializing": "正在初始化",
                      "localizing": "已启动，等待新鲜地图位姿和 ICP 配准", "ready": "已读取实测位姿",
                      "unavailable": "暂无新鲜定位状态"}
            label = labels.get(state, labels["unavailable"])
            detail = row.get("livebev_init_error") or loc.get("message")
            if detail:
                label += " · " + str(detail)
            if state == "ready":
                p, lease = loc.get("pose"), loc.get("valid_for_s")
                if (isinstance(p, (tuple, list)) and len(p) == 3 and
                        all(type(v) in (int, float) and math.isfinite(v) for v in p)
                        and abs(p[2]) <= math.pi and type(lease) in (int, float) and 0 < lease <= 2):
                    values = tuple(p)
                    self.live_until = now + lease
                else:
                    state, label = "unavailable", "定位数据无效"
        if state != "idle" or row.get("livebev_init_error"):
            self.live_request_until = 0.
        elif now < self.live_request_until:
            label = "已提交当前位姿，等待 LiveBEV 确认"
        self.live_state = state
        old = self.live_values
        keep_last = (connected and isinstance(loc, dict) and
                     row.get("coordinate_frame") == loc.get("frame") == g1.FRAME_619 and
                     state in ("localizing", "unavailable") and old is not None)
        if values is None:
            if keep_last:
                label = "显示上次有效位姿，暂不可发送 · " + label
            elif old is not None:
                self.live_values = None
                self.inputs_changed()
                self.set_live_start(("", "", ""))
        else:
            # Avoid rewriting a reviewed stand point on every noisy heartbeat.
            moved = old is None or math.hypot(values[0]-old[0], values[1]-old[1]) > .05
            if old is not None:
                a = values[2]-old[2]
                moved |= abs(math.atan2(math.sin(a), math.cos(a))) > math.radians(3)
            if moved or not all(v.get() for v in self.v4_start.values()):
                self.live_values = values
                if old is not None and moved:
                    self.inputs_changed()
                self.set_live_start(tuple(format(v, ".8f") for v in values))
            self.fill_first_live_goal()
        self.live_label.set("定位：" + label)
        for entry in self.start_entries:
            entry.configure(state="readonly" if values is not None or keep_last else "normal")

    def can_initialize_localization(self):
        row = self.ctl.status or {}
        return (self.live_state == "idle" and self.ctl.transport == "tcp" and self.ctl.connected()
                and row.get("coordinate_frame") == g1.FRAME_619 and row.get("fallback") is False
                and row.get("busy") is False and not self.ctl.trip and not (self.v4 and self.v4["config"])
                and time.monotonic() >= self.live_request_until)

    def initialize_localization(self):
        if not self.can_initialize_localization():
            raise ValueError("需要空闲的 619 定位接口；请先核对连接和定位状态。")
        values = [g1.parse_number(self.v4_start[k].get(), "当前位姿 "+k) for k in ("x","y","yaw")]
        if abs(values[2]) > math.pi:
            raise ValueError("当前 yaw 使用弧度，范围 ±π")
        from ..execution.tcp_protocol import PROTOCOL
        self.live_request_until = time.monotonic() + 10
        self.ctl.client.send({"protocol": PROTOCOL, "type": "livebev_initialize",
                              "coordinate_frame": g1.FRAME_619, "pose": values})
        self.live_label.set("定位：已提交当前位姿，等待 LiveBEV 确认")

    def show_status(self, row):
        self.update_localization(row)
        report = self.ctl.report or {}
        checks = report.get("read_only_checks", {})
        mark = lambda ok: "✓" if ok else "✗"
        self.handshake.set(
            f"{self.ctl.transport.upper()} · frame={row.get('coordinate_frame')} {mark(checks.get('coordinate_frame_is_619'))}"
            f" · fallback={row.get('fallback')} {mark(checks.get('fallback_false'))}"
            f" · action_available={row.get('action_available')} {mark(checks.get('action_available'))}"
            f" · motion_enabled={row.get('motion_enabled')} · busy={row.get('busy')}\n"
            f"只读检查{'通过' if report.get('read_only_ok') else '未通过'}；发送条件"
            f"{'满足' if report.get('send_ok') else '不满足：' + ','.join(report.get('send_problems', []))}。"
            f"frame 依据：{report.get('frame_basis')}；busy 仅指 {report.get('busy_scope')}，"
            "最终以 goal_accepted/goal_rejected 为准。")

    def poll(self):
        try:
            self.ctl.touch()
            applied = self.ctl.pump()
            for row, verdict in applied:
                kind = row.get("type")
                if kind in ("hello", "status"):
                    self.show_status(row)
                elif kind == "connect_failed":
                    self.update_localization({}, connected=False)
                    self.handshake.set("握手失败，未发送目标：" + str(row.get("data", {}).get("error")))
                elif kind == "feedback":
                    data = row.get("data", {})
                    self.outcome.set(f"执行中：stage={data.get('stage')} remaining_dist={data.get('remaining_dist')}"
                                     f" remaining_yaw={data.get('remaining_yaw')}（反馈不代表结束）")
                else:
                    if kind == "connection_lost":
                        self.update_localization({}, connected=False)
                    self.outcome.set(f"{kind}：{verdict.get('label')}")
                    if kind not in ("status",):
                        self.console.log(f"619 G1 {kind} {verdict.get('code')}")
                    if kind == "execution_state_unknown" and self.ctl.trip is not None:
                        self.decision.set("宿主决策（待核查）：" + g1.host_decision(verdict)["text"]
                                          + "；请求仍保留，等待迟到终态，不自动补发。")
                if verdict.get("terminal") and self.ctl.last_terminal:
                    decision = self.ctl.last_terminal["host_decision"]
                    self.decision.set("宿主决策：" + decision["text"] + "；请记录 Agent 下一步。")
            self.forward_v4_terminal(applied)
            holds = self.ctl.holds
            self.hold_text.set("停止条件（需现场处理后解除）：" + "；".join(
                f"{k}：{v.get('text')}" for k, v in holds.items()) if holds else "")
            online = self.ctl.connected()
            if self.live_state == "ready" and time.monotonic() >= self.live_until:
                self.update_localization({"livebev": {"state": "unavailable", "frame": g1.FRAME_619},
                                          "coordinate_frame": g1.FRAME_619})
            self.init_button.configure(state="normal" if self.can_initialize_localization() else "disabled")
            ready = online and not self.ctl.send_blockers(self.operator_ok.get(), self.frame_ok.get())
            if self.v4 is not None:
                ready = ready and self.v4["config"] is None and self.localization_allows_goal()
            elif self.v4_owns_page():
                ready = False
            self.send_button.configure(state="normal" if ready else "disabled")
            self.send_button.configure(text="批准当前 V4 节点（单发）" if self.v4 else "批准并发送一次")
            unapproved = self.v4 is not None and self.v4["config"] is None
            self.v4_map_button.configure(state="normal" if unapproved and self.localization_allows_goal() else "disabled")
            self.v4_table_button.configure(state="normal" if unapproved else "disabled")
            awaiting = bool(self.v4 and (self.v4["directory"] / "awaiting_observation.json").exists())
            for button in (self.v4_observe_button, self.v4_uncertain_button):
                button.configure(state="normal" if awaiting else "disabled")
            self.v4_stop_button.configure(state="normal" if self.v4_owns_page() else "disabled")
            self.v4_run_button.configure(state="disabled" if self.console.api.busy else "normal")
            self.v4_scope.set(scope_summary(self.console.api))
            self.cancel_button.configure(state="normal" if online and self.ctl.trip else "disabled")
            self.connect_button.configure(state="disabled" if online else "normal")
            self.disconnect_button.configure(state="normal" if online else "disabled")
            self.resolve_button.configure(state="normal" if holds else "disabled")
            self.next_button.configure(state="normal" if self.ctl.last_terminal else "disabled")
            self.token_entry.configure(state="normal" if self.transport.get() == "TCP 网桥" else "disabled")
        except Exception as exc:
            self.ctl.holds["unknown_effect"] = {"text": "客户端观察异常：" + str(exc)}
            self.outcome.set("客户端观察错误，需人工核对：" + str(exc))
        self.after(200, self.poll)
