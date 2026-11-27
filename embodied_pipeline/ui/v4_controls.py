"""V4 methods shared by the existing API panel, on the Tk thread only."""
import json
import threading
import tkinter as tk
from tkinter import ttk, messagebox

from . import field_backend as files, v4_field_runner as runner, v4_field_bridge as bridge

FIELD_EXECUTIONS = ("field_manual", "field_g1_619")
NO_ROOM_INDEX_GUIDE = (
    "当前场景没有房间索引（overlay），V4 不会自己把整张图当成房间。\n"
    "· 同一区域内导航：勾选“无房间索引时：我明确声明当前图仅按单区导航处理”。"
    "这只是你的声明，不是实测房间，也不代表净空或可通行。\n"
    "· 跨房间：填写同场景 overlay 文件和声明起点 region_id。")


def scope_summary(api):
    """One line describing the V4 scope that the next run would use."""
    if api.overlay.get().strip():
        start = api.start_region.get().strip() or "未填写（跨房间必填）"
        return "范围：同场景 overlay · 声明起点 " + start
    if api.single_scope.get():
        return "范围：操作员声明单区 region_declared_scope（非实测房间/净空）"
    return "范围：未声明 —— 无房间索引时需勾选单区声明，或提供 overlay"


class V4Controls:
    def build_v4(self):
        self.engine = tk.StringVar(value="V4")
        self.v4_backend = tk.StringVar(value="local")
        self.v4_execution = tk.StringVar(value="simulated")
        self.single_scope = tk.BooleanVar(value=False)
        self.overlay = tk.StringVar()
        self.start_region = tk.StringVar()
        self.observed_region = tk.StringVar()
        self.observed_ids = tk.StringVar()
        self.manual_node = None
        self.v4_loaded = set()
        self.v4_transport_id = None
        self.running_execution = None
        row = ttk.Frame(self)
        row.pack(fill="x")
        for label, var, choices in (
                ("引擎", self.engine, ("V4", "legacy")),
                ("规划", self.v4_backend, ("local", "WSL Qwen (paid)")),
                ("执行", self.v4_execution, ("simulated", "field_manual", "field_g1_619"))):
            ttk.Label(row, text=label).pack(side="left")
            ttk.Combobox(row, textvariable=var, values=choices, state="readonly",
                         width=20).pack(side="left", padx=4)
        ttk.Checkbutton(self, variable=self.single_scope,
                        text="无房间索引时：我明确声明当前图仅按单区导航处理（非实测房间/净空）"
                        ).pack(anchor="w")
        ttk.Label(self, text="单区声明的标识为 region_declared_scope；不表示机器人位置已测量。"
                  ).pack(anchor="w")
        for label, var in (("跨房间 overlay 文件（可空）", self.overlay),
                           ("声明起点 region_id（单区可空）", self.start_region)):
            row = ttk.Frame(self)
            row.pack(fill="x")
            ttk.Label(row, text=label, width=34).pack(side="left")
            ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True)
        ttk.Label(self, text="field_manual：当前节点到原映射页逐次确认；终态后在此独立录入观察。"
                  " 无合法门点时阻断。\nfield_g1_619：当前节点到“619 G1”页逐次批准、单发；"
                  "观察可在该页录入。\n观察不要照抄预期/GO success；不确定则记录尝试并停止。"
                  " simulated 不产生现场发送队列。").pack(anchor="w")
        row = ttk.Frame(self)
        row.pack(fill="x")
        for label, var in (("实际观察 region_id", self.observed_region),
                           ("确实到达的物体 ID（逗号分隔）", self.observed_ids)):
            ttk.Label(row, text=label).pack(side="left")
            ttk.Entry(row, textvariable=var, width=24).pack(side="left")
        ttk.Button(row, text="提交独立观察", command=lambda: self.console.guarded(
            self.record_observation)).pack(side="left")
        ttk.Button(row, text="观察不确定 / 停止", command=lambda: self.console.guarded(
            lambda: self.record_observation(True))).pack(side="left")
        ttk.Button(self, text="停止 V4 等待（不急停；已发送运动仍须现场停止）",
                   command=lambda: self.console.guarded(self.abandon_node)).pack(anchor="w")

    def start_v4(self, navigation_mode):
        from . import api_planner
        c = self.console
        if self.busy or c.controls.active or c.controls.uncertain or c.controls.queue_running:
            raise ValueError("先结束当前规划或核对未决导航状态。")
        g1 = getattr(c, "g1_panel", None)
        if g1 is not None and g1.ctl.trip is not None:
            raise ValueError("619 G1 页仍有未得到终态的请求；先核对后再开始 V4。")
        if not self.overlay.get().strip() and not self.single_scope.get():
            raise ValueError(NO_ROOM_INDEX_GUIDE)
        paid = self.v4_backend.get() != "local"
        command = None
        if paid:
            api_planner.validate_api(self.model.get(), self.url.get(), self.key.get())
            command = api_planner.launch_command(c.python.get(), self.distro.get().strip())
            if not messagebox.askyesno("付费 V4 规划",
                    "将用 WSL Qwen 逐节点调用模型，发送任务和场景信息并可能计费。\n"
                    "执行模式：" + self.v4_execution.get() + "\n现场发送仍逐节点人工确认。继续？"):
                return
        folder = runner.prepare(
            c.scene, c.instruction.get("1.0", "end").strip(), navigation_mode,
            declared_single=self.single_scope.get(), overlay_path=self.overlay.get().strip(),
            start_region=self.start_region.get().strip(), execution=self.v4_execution.get())
        self.running_execution = self.v4_execution.get()
        c.session, c.plan_seen, c.summary_seen = folder, None, None
        c.loaded_plan_path, c.loaded_plan_hash = None, None
        c.controls.reset_for_plan()
        c.navigation_mode.set(navigation_mode)
        self.manual_node, self.v4_transport_id = None, None
        self.v4_loaded.clear()
        if g1 is not None:
            g1.unbind_v4()
        self.observed_region.set("")
        self.observed_ids.set("")
        c.set_text(c.command_box, "由窗口后台运行 V4；不提交旧队列、不重复运行。")
        c.set_text(c.plan_box, "V4 运行中 · " + self.v4_execution.get() + "\n" + str(folder))
        self.busy = True
        self.active_job = folder
        self.button.configure(state="disabled")
        self.state.set("V4 运行中；每节点写工程 JSON → 执行 → 独立观察 → 验证 → 记录尝试。")
        c.status.set(self.state.get())
        config = None
        if paid:
            config = api_planner.config_for(folder, self.model.get(), self.url.get(),
                                            self.key.get(), c.embed_python.get(),
                                            c.embed_model.get())
            config["runner"] = "field_v4"
            config["v4_job_sha256"] = files.sha(folder / "v4_job.json")
            files.write(folder / "api_launch.json", api_planner.public_config(config))
        secret = self.key.get()

        def work():
            try:
                if paid:
                    result = api_planner.launch_wsl(command, config)
                else:
                    report = runner.run(folder)
                    result = {"exit_code": 0 if report["task_status"] == "completed" else 3,
                              "message": ""}
                self.events.put({"folder": folder, "v4": True, **result})
            except Exception as exc:
                message = type(exc).__name__ + ": " + str(exc)
                if secret:
                    message = message.replace(secret, "[REDACTED]")
                self.events.put({"folder": folder, "v4": True, "exit_code": 2,
                                 "message": message})
        threading.Thread(target=work, daemon=True).start()

    def poll_v4_node(self):
        c = self.console
        if not self.busy or not c.session or not (c.session / "v4_job.json").exists():
            return
        job = files.read(c.session / "v4_job.json")
        if (job["execution"] not in FIELD_EXECUTIONS
                or not runner.accepts_result(c.session, c.scene, job)):
            return
        g1_mode = job["execution"] == "field_g1_619"
        for path in sorted((c.session / "v4/nodes").glob("*/awaiting_approval.json")):
            directory = path.parent
            if directory.name not in self.v4_loaded:
                if c.controls.active or c.controls.uncertain or (
                        g1_mode and c.g1_panel.ctl.trip is not None):
                    return
                node = files.read(directory / "engineering_plan.json")
                bridge.check(files.read(path), node["command"])
                self.manual_node = node["command"]
                self.v4_transport_id = None
                self.v4_loaded.add(directory.name)
                c.set_text(c.plan_box, "V4 当前单节点（未发送，非整队）\n"
                           + json.dumps(node["command"], ensure_ascii=False, indent=2))
                if g1_mode:
                    # Only the G1 page may approve/send this node; no legacy plan is loaded.
                    c.g1_panel.bind_v4(c.session, directory, node)
                    self.state.set(directory.name + "：到“619 G1”页核对站位并逐次批准单发。")
                else:
                    c.loaded_plan_path = directory / "engineering_plan.json"
                    c.loaded_plan_hash = files.sha(c.loaded_plan_path)
                    c.controls.reset_for_plan()
                    self.state.set(directory.name + "：到导航映射/控制页核对当前节点并确认发送。")
                self.observed_region.set("")
                self.observed_ids.set("")
            if self.manual_node and self.manual_node["node_id"] == directory.name:
                if ((directory / "dispatch_ready.json").exists()
                        and not (directory / "send_claim.json").exists()
                        and not (directory / "terminal.json").exists()):
                    try:
                        if g1_mode:
                            c.g1_panel.dispatch_v4()
                        else:
                            c.controls.dispatch(v4_authorized=True)
                    except Exception as exc:
                        # No retry after approval/config drift or uncertain send.
                        detail = bridge.dispatch_error(exc)
                        if not (directory / "terminal.json").exists():
                            bridge.publish(directory / "terminal.json",
                                           bridge.bound(self.manual_node, status="unknown",
                                                        dispatch_attempted=(
                                                            directory / "sent.json").exists(),
                                                        **detail))
                        reason = detail.get("error_message", detail["error"])
                        self.state.set(f"派发停止（{detail['error_at']}）：{reason}")
                        c.log(self.state.get())
                if (directory / "awaiting_observation.json").exists():
                    self.state.set(directory.name + "：终态不等于到达。请录入独立现场观察或不确定。")

    def approve_node(self, config):
        bridge.approve(self.console.session, self.manual_node, config)
        self.state.set("当前节点已人工确认，等待 V4 派发门；不允许再次点击发送。")

    def claim_node_send(self, config):
        bridge.claim_send(self.console.session, self.manual_node, config)

    def node_sent(self, request_id):
        bridge.ensure_live(self.console.session, self.manual_node)
        self.v4_transport_id = request_id
        bridge.publish(bridge.channel(self.console.session, self.manual_node) / "sent.json",
                       bridge.bound(self.manual_node, request_id=request_id))

    def abandon_node(self):
        folder = self.console.session
        if folder and self.running_execution in FIELD_EXECUTIONS:
            path = folder / "v4_stop.json"
            if not path.exists():
                bridge.publish(path, {"session_id": folder.name,
                                      "reason": "operator_stop_not_physical_stop"})
        if self.manual_node and self.console.session:
            bridge.abandon(self.console.session, self.manual_node)

    def node_feedback(self, row):
        if not self.manual_node or not self.v4_transport_id:
            return
        directory = bridge.channel(self.console.session, self.manual_node)
        if (directory / "terminal.json").exists():
            return
        if row.get("type") == "connection_lost":
            row = {**row, "request_id": self.v4_transport_id}
        bridge.terminal(self.console.session, self.manual_node, self.v4_transport_id, row)

    def record_observation(self, uncertain=False):
        if not self.manual_node:
            raise ValueError("没有等待观察的当前 V4 节点。")
        text = self.observed_ids.get().strip()
        ids = [int(v.strip()) for v in text.split(",")] if text else []
        bridge.observe(self.console.session, self.manual_node,
                       self.observed_region.get().strip(), ids, uncertain=uncertain)
        self.state.set("观察已独占保存，等待验证；未自动确认到达。")

    def finish_v4(self, row):
        c = self.console
        path = row["folder"] / "v4_summary.json"
        if path.exists():
            report = files.read(path)
            if runner.accepts_result(c.session, c.scene, report):
                c.set_text(c.plan_box, runner.summary_text(report))
                self.state.set("V4 " + report["execution"] + " · " + report["task_status"]
                               + "；尝试已记录，现场/模拟状态分开，摘要不可发送。")
                c.status.set(self.state.get())
        else:
            self.state.set("V4 后台未生成摘要；不重试：" + row.get("message", ""))
            c.status.set(self.state.get())
        self.manual_node = None
        g1 = getattr(c, "g1_panel", None)
        if g1 is not None:
            g1.unbind_v4()
        c.loaded_plan_path, c.loaded_plan_hash = None, None
        c.send_button.configure(state="disabled")
        self.busy = False
        self.running_execution = None
        self.button.configure(state="normal")
