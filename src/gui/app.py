import re

import customtkinter as ctk

ctk.set_appearance_mode("system")  # "light", "dark" or "system"

CANVAS_BASE_SIZE = 460
AUTO_STEP_DELAY_MS = 300

COLORS = {
    "unvisited": "#2B2D31",
    "visited": "#E6E8EC",
    "grid_line": "#949BA4",
    "wumpus": "#960000",
    "gold": "#FFD700",
    "pit": "#323232",
    "breeze": "#ADD8E6",
    "stench": "#FFB6C1",
    "breeze_stench": "#D8B4FE",
}

BENCHMARK_GROUPS = {
    "Outcomes": [
        "Full Wins",
        "Partial Wins",
        "Safe Retreats",
        "Deaths",
        "Timeouts",
    ],
    "Gold & Efficiency": [
        "Gold Collected",
        "Gold Returned",
        "Average Score",
        "Average Steps",
        "Total Actions",
        "Avg Actions/Ep",
    ],
    "Agent Survival": [
        "Dead Agents/Ep",
        "Agent Death Rate",
        "Agent Survival",
        "Episodes w/ Death",
        "Timed-Out Agents",
    ],
    "Communication": [
        "Total Messages",
        "Avg Messages/Ep",
    ],
}

SHORT_LABELS = {
    "Agent Death Rate": "Death Rate",
    "Agent Survival": "Survival",
    "Timed-Out Agents": "Timed-Out",
}


class WumpusWorldApp:
    def __init__(
        self,
        root: ctk.CTk,
        on_start_mode,
        on_step,
        on_reset,
        on_benchmark,
        available_variants: tuple[str, ...] = ("none",),
        variant_labels: dict[str, str] | None = None,
        initial_variant: str = "none",
    ):
        self.root = root
        self.root.title("Multiagent Wumpus World")
        self.root.resizable(False, False)

        self.on_start_mode = on_start_mode
        self.on_step = on_step
        self.on_reset = on_reset
        self.on_benchmark = on_benchmark

        self.available_variants = available_variants
        self.variant_labels = variant_labels or {v: v for v in available_variants}
        self._label_to_variant = {
            self.variant_labels.get(v, v): v for v in self.available_variants
        }
        self.variant_display_values = list(self._label_to_variant.keys())
        default_variant = (
            initial_variant
            if initial_variant in self.available_variants
            else self.available_variants[0]
        )
        default_label = self.variant_labels.get(default_variant, default_variant)
        self._current_mode = "single"
        self._current_variant = default_variant
        self.legend_variant_var = ctk.StringVar(value=default_label)
        self.bench_variant_var = ctk.StringVar(value=default_label)

        self.auto_running = False
        self._auto_step_id: str | None = None
        self.current_state: dict | None = None
        self.fog_of_war = ctk.BooleanVar(value=True)

        scale = ctk.ScalingTracker.get_widget_scaling(root)
        self.canvas_px = int(CANVAS_BASE_SIZE * scale)

        self.menu_frame = ctk.CTkFrame(root, fg_color="transparent")
        self.sim_frame = ctk.CTkFrame(root, fg_color="transparent")
        self.benchmark_frame = ctk.CTkFrame(root, fg_color="transparent")

        self._build_menu()
        self._build_simulation()
        self._build_benchmark()

        # Keep legend_variant_frame packed while measuring so Multi-Agent mode fits.
        self.sim_frame.pack(fill="both", expand=True)
        self.root.update_idletasks()
        target_w = int(self.sim_frame.winfo_reqwidth() / scale)
        target_h = int(self.sim_frame.winfo_reqheight() / scale)
        self.sim_frame.pack_forget()

        for frame in (self.menu_frame, self.sim_frame, self.benchmark_frame):
            frame.configure(width=target_w, height=target_h)
            frame.pack_propagate(False)

        self._show_frame(self.menu_frame)

        # Keyboard shortcuts for simulation controls
        self.root.bind("<space>", self._on_key_step)
        self.root.bind("<Right>", self._on_key_step)
        self.root.bind("<Return>", self._on_key_auto)
        self.root.bind("<r>", self._on_key_reset)
        self.root.bind("<R>", self._on_key_reset)
        self.root.bind("<f>", self._on_key_fog)
        self.root.bind("<F>", self._on_key_fog)
        self.root.bind("<Escape>", self._on_key_menu)

    def _stop_auto_run(self) -> None:
        self.auto_running = False
        if self._auto_step_id is not None:
            self.root.after_cancel(self._auto_step_id)
            self._auto_step_id = None

    def _show_frame(self, target_frame: ctk.CTkFrame) -> None:
        self._stop_auto_run()
        for frame in (self.menu_frame, self.sim_frame, self.benchmark_frame):
            frame.pack_forget()
        target_frame.pack(fill="both", expand=True)

    def _build_menu(self) -> None:
        container = ctk.CTkFrame(self.menu_frame, fg_color="transparent")
        container.place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(
            container,
            text="Multiagent Wumpus World",
            font=("Arial", 24, "bold"),
        ).pack(pady=(0, 8))

        ctk.CTkLabel(
            container,
            text="Select a mode to start",
            font=("Arial", 13),
            text_color="#5C6370",
        ).pack(pady=(0, 28))

        ctk.CTkButton(
            container,
            text="Single Agent",
            width=240,
            height=42,
            font=("Arial", 14, "bold"),
            command=lambda: self._launch_simulation("single", "none"),
        ).pack(pady=8)

        ctk.CTkButton(
            container,
            text="Multi Agent",
            width=240,
            height=42,
            font=("Arial", 14, "bold"),
            command=lambda: self._launch_simulation(
                "multi", self._label_to_variant[self.legend_variant_var.get()]
            ),
        ).pack(pady=8)

        ctk.CTkButton(
            container,
            text="Benchmark",
            width=240,
            height=42,
            font=("Arial", 14),
            fg_color="#2B7A78",
            hover_color="#205C5A",
            command=lambda: self._show_frame(self.benchmark_frame),
        ).pack(pady=8)

    def _build_simulation(self) -> None:
        top_bar = ctk.CTkFrame(self.sim_frame, fg_color="transparent")
        top_bar.pack(fill="x", padx=20, pady=(12, 4))

        ctk.CTkButton(
            top_bar,
            text="← Main Menu [Esc]",
            width=145,
            height=28,
            fg_color="#5C6370",
            hover_color="#434952",
            command=lambda: self._show_frame(self.menu_frame),
        ).pack(side="left")

        self.sim_title = ctk.CTkLabel(
            top_bar, text="Single Agent Mode", font=("Arial", 14, "bold")
        )
        self.sim_title.pack(side="left", expand=True, padx=16)

        self.center_frame = ctk.CTkFrame(self.sim_frame, fg_color="transparent")
        self.center_frame.pack(padx=20, pady=5)

        self.canvas = ctk.CTkCanvas(
            self.center_frame,
            width=self.canvas_px,
            height=self.canvas_px,
            bg=COLORS["unvisited"],
            highlightthickness=1,
            highlightbackground=COLORS["grid_line"],
        )
        self.canvas.pack(side="left", padx=(0, 24))

        self._build_legend(self.center_frame)

        self.status_label = ctk.CTkLabel(self.sim_frame, text="", font=("Arial", 10))
        self.status_label.pack(pady=(8, 4))

        self.button_frame = ctk.CTkFrame(self.sim_frame, fg_color="transparent")
        self.button_frame.pack(pady=(4, 12))

        self.step_button = ctk.CTkButton(
            self.button_frame, text="Next Step [Space/→]", command=self._handle_step
        )
        self.step_button.pack(side="left", padx=6)

        self.auto_button = ctk.CTkButton(
            self.button_frame,
            text="Auto Run [Enter]",
            fg_color="#2B7A78",
            hover_color="#205C5A",
            command=self._toggle_auto_run,
        )
        self.auto_button.pack(side="left", padx=6)

        self.reset_button = ctk.CTkButton(
            self.button_frame,
            text="New Seed [R]",
            fg_color="#5C6370",
            hover_color="#434952",
            command=self._handle_reset,
        )
        self.reset_button.pack(side="left", padx=6)

    def _build_legend(self, parent: ctk.CTkFrame) -> None:
        legend_items = [
            ("Agent", COLORS["visited"], "A>", "black"),
            ("Gold", COLORS["gold"], "", "black"),
            ("Pit", COLORS["pit"], "", "white"),
            ("Wumpus", COLORS["wumpus"], "", "white"),
            ("Breeze", COLORS["breeze"], "", "black"),
            ("Stench", COLORS["stench"], "", "black"),
            ("Breeze + Stench", COLORS["breeze_stench"], "", "black"),
            ("Visited", COLORS["visited"], "", "black"),
            ("Unvisited", COLORS["unvisited"], "", "white"),
        ]

        legend_frame = ctk.CTkFrame(parent, fg_color="transparent")
        legend_frame.pack(side="left", anchor="n", pady=4)

        for label_text, color, symbol, text_color in legend_items:
            row = ctk.CTkFrame(legend_frame, fg_color="transparent")
            row.pack(fill="x", pady=4)

            ctk.CTkLabel(
                row,
                text=symbol,
                width=26,
                height=26,
                corner_radius=4,
                fg_color=color,
                text_color=text_color,
                font=("Consolas", 11, "bold"),
            ).pack(side="left")

            ctk.CTkLabel(
                row,
                text=label_text,
                font=("Arial", 12),
            ).pack(side="left", padx=10)

        self.fog_switch = ctk.CTkSwitch(
            legend_frame,
            text="Fog of War [F]",
            variable=self.fog_of_war,
            font=("Arial", 12),
            command=self._on_fog_toggle,
        )
        self.fog_switch.pack(anchor="w", pady=(16, 0))

        self.legend_variant_frame = ctk.CTkFrame(legend_frame, fg_color="transparent")
        ctk.CTkLabel(
            self.legend_variant_frame,
            text="Variant",
            font=("Arial", 11),
            text_color="#5C6370",
        ).pack(anchor="w", pady=(0, 2))
        self.legend_variant_menu = ctk.CTkOptionMenu(
            self.legend_variant_frame,
            values=self.variant_display_values,
            variable=self.legend_variant_var,
            width=140,
            height=28,
            command=self._on_legend_variant_change,
        )
        self.legend_variant_menu.pack(anchor="w")
        self.legend_variant_frame.pack(anchor="w", pady=(12, 0))

    def _on_legend_variant_change(self, selected_label: str) -> None:
        if self._current_mode != "multi":
            return
        variant = self._label_to_variant[selected_label]
        if variant == self._current_variant:
            return
        self._launch_simulation("multi", variant)

    def _launch_simulation(self, mode: str, variant: str = "none") -> None:
        board_state, status_text = self.on_start_mode(mode, variant)
        self._current_mode = mode
        self._current_variant = variant
        self.current_state = board_state
        self.sim_title.configure(
            text="Single Agent Mode" if mode == "single" else "Multi Agent Mode"
        )
        if mode == "single":
            self.legend_variant_frame.pack_forget()
        else:
            self.legend_variant_frame.pack(anchor="w", pady=(12, 0))

        self.status_label.configure(text=status_text)
        self.step_button.configure(state="normal")
        self.auto_button.configure(state="normal", text="Auto Run [Enter]")
        self._draw_board(self.current_state)
        self._show_frame(self.sim_frame)

    def _on_fog_toggle(self) -> None:
        if self.current_state is not None:
            self._draw_board(self.current_state)

    def _draw_board(self, state: dict) -> None:
        self.canvas.delete("all")
        hide_unvisited = self.fog_of_war.get()

        width = state.get("width", 10)
        height = state.get("height", 10)
        tile_size = self.canvas_px / max(width, height)

        for x in range(width):
            for y in range(height):
                cell = (x, y)
                x1 = x * tile_size
                y1 = (height - 1 - y) * tile_size  # (0, 0) is bottom-left
                x2 = x1 + tile_size
                y2 = y1 + tile_size

                if hide_unvisited and cell not in state["visited"]:
                    color = COLORS["unvisited"]
                elif cell in state["pits"]:
                    color = COLORS["pit"]
                elif cell in state["wumpuses"]:
                    color = COLORS["wumpus"]
                elif cell in state["gold"]:
                    color = COLORS["gold"]
                elif cell in state["breeze_tiles"] and cell in state["stench_tiles"]:
                    color = COLORS["breeze_stench"]
                elif cell in state["breeze_tiles"]:
                    color = COLORS["breeze"]
                elif cell in state["stench_tiles"]:
                    color = COLORS["stench"]
                else:
                    color = COLORS["visited"]

                self.canvas.create_rectangle(
                    x1, y1, x2, y2, fill=color, outline=COLORS["grid_line"]
                )

        # Group agents by cell so co-located agents are rendered properly
        agents_by_cell: dict[tuple[int, int], list[dict]] = {}
        for agent in state["agents"]:
            agents_by_cell.setdefault(agent["position"], []).append(agent)

        quadrant_offsets = [(-0.24, -0.22), (0.24, -0.22), (-0.24, 0.22), (0.24, 0.22)]

        for (ax, ay), cell_agents in agents_by_cell.items():
            base_cx = ax * tile_size + tile_size / 2
            base_cy = (height - 1 - ay) * tile_size + tile_size / 2
            is_dark_tile = (ax, ay) in state["pits"] or (ax, ay) in state["wumpuses"]

            if len(cell_agents) == 1:
                agent = cell_agents[0]
                font_size = max(8, int(tile_size * 0.34))
                fill = "white" if is_dark_tile else agent.get("color", "black")
                self.canvas.create_text(
                    base_cx,
                    base_cy,
                    text=agent["label"],
                    fill=fill,
                    font=("Consolas", font_size, "bold"),
                )
            else:
                font_size = max(7, int(tile_size * 0.23))
                for idx, agent in enumerate(cell_agents[:4]):
                    ox, oy = quadrant_offsets[idx]
                    fill = "white" if is_dark_tile else agent.get("color", "black")
                    self.canvas.create_text(
                        base_cx + ox * tile_size,
                        base_cy + oy * tile_size,
                        text=agent["label"],
                        fill=fill,
                        font=("Consolas", font_size, "bold"),
                    )

    def _handle_step(self) -> None:
        result = self.on_step()
        if result is None:
            return

        board_state, status_text, is_done = result
        self.current_state = board_state
        self._draw_board(self.current_state)
        self.status_label.configure(text=status_text)

        if is_done:
            self._stop_auto_run()
            self.step_button.configure(state="disabled")
            self.auto_button.configure(state="disabled", text="Auto Run [Enter]")

    def _handle_reset(self) -> None:
        self._stop_auto_run()
        board_state, status_text = self.on_reset()
        self.current_state = board_state
        self._draw_board(self.current_state)
        self.status_label.configure(text=status_text)
        self.step_button.configure(state="normal")
        self.auto_button.configure(state="normal", text="Auto Run [Enter]")

    def _toggle_auto_run(self) -> None:
        if self.auto_running:
            self._stop_auto_run()
            self.auto_button.configure(text="Auto Run [Enter]")
        else:
            self._stop_auto_run()
            self.auto_running = True
            self.auto_button.configure(text="Pause [Enter]")
            self._auto_step()

    def _auto_step(self) -> None:
        self._auto_step_id = None
        if not self.auto_running:
            return
        self._handle_step()
        if self.auto_running:
            self._auto_step_id = self.root.after(AUTO_STEP_DELAY_MS, self._auto_step)

    def _on_key_step(self, event=None) -> None:
        if (
            self.sim_frame.winfo_ismapped()
            and str(self.step_button.cget("state")) == "normal"
        ):
            self._handle_step()

    def _on_key_auto(self, event=None) -> None:
        if (
            self.sim_frame.winfo_ismapped()
            and str(self.auto_button.cget("state")) == "normal"
        ):
            self._toggle_auto_run()

    def _on_key_reset(self, event=None) -> None:
        if self.sim_frame.winfo_ismapped():
            self._handle_reset()

    def _on_key_fog(self, event=None) -> None:
        if self.sim_frame.winfo_ismapped():
            self.fog_of_war.set(not self.fog_of_war.get())
            self._on_fog_toggle()

    def _on_key_menu(self, event=None) -> None:
        if self.sim_frame.winfo_ismapped() or self.benchmark_frame.winfo_ismapped():
            self._show_frame(self.menu_frame)

    def _build_benchmark(self) -> None:
        top_bar = ctk.CTkFrame(self.benchmark_frame, fg_color="transparent")
        top_bar.pack(fill="x", padx=20, pady=(12, 4))

        ctk.CTkButton(
            top_bar,
            text="← Main Menu [Esc]",
            width=145,
            height=28,
            fg_color="#5C6370",
            hover_color="#434952",
            command=lambda: self._show_frame(self.menu_frame),
        ).pack(side="left")

        container = ctk.CTkFrame(self.benchmark_frame, fg_color="transparent")
        container.pack(expand=True, padx=16, pady=(0, 8))

        ctk.CTkLabel(
            container,
            text="Simulation Benchmark",
            font=("Arial", 20, "bold"),
        ).pack(pady=(0, 12))

        controls = ctk.CTkFrame(container, fg_color="transparent")
        controls.pack(pady=(0, 16))

        self.bench_mode_var = ctk.StringVar(value="Single Agent")
        self.bench_mode_menu = ctk.CTkOptionMenu(
            controls,
            values=["Single Agent", "Multi Agent"],
            variable=self.bench_mode_var,
            width=130,
            command=self._on_bench_mode_change,
        )
        self.bench_mode_menu.pack(side="left", padx=6)

        self.bench_variant_menu = ctk.CTkOptionMenu(
            controls,
            values=self.variant_display_values,
            variable=self.bench_variant_var,
            width=135,
            state="disabled",
        )
        self.bench_variant_menu.pack(side="left", padx=6)

        self.bench_episodes_var = ctk.StringVar(value="500")
        self.bench_episodes_menu = ctk.CTkOptionMenu(
            controls,
            values=["100", "250", "500", "1000"],
            variable=self.bench_episodes_var,
            width=95,
        )
        self.bench_episodes_menu.pack(side="left", padx=6)

        self.run_bench_button = ctk.CTkButton(
            controls,
            text="Run Benchmark",
            fg_color="#2B7A78",
            hover_color="#205C5A",
            width=130,
            command=self._start_benchmark,
        )
        self.run_bench_button.pack(side="left", padx=6)

        self.benchmark_status_label = ctk.CTkLabel(
            container,
            text="Select mode, variant, and episode count, then click 'Run Benchmark'.",
            font=("Consolas", 12),
            justify="left",
        )
        self.benchmark_status_label.pack(pady=(8, 0))

        self.benchmark_cards_frame = ctk.CTkFrame(container, fg_color="transparent")
        self.benchmark_header_label = ctk.CTkLabel(
            self.benchmark_cards_frame,
            text="",
            font=("Consolas", 13, "bold"),
        )
        self.benchmark_header_label.pack(anchor="w", padx=6, pady=(0, 8))

        grid_frame = ctk.CTkFrame(self.benchmark_cards_frame, fg_color="transparent")
        grid_frame.pack(fill="both", expand=True)
        grid_frame.grid_columnconfigure((0, 1), weight=1, uniform="bench")

        self._benchmark_card_labels: dict[str, ctk.CTkLabel] = {}
        for idx, title in enumerate(BENCHMARK_GROUPS):
            card = ctk.CTkFrame(
                grid_frame,
                fg_color=("gray92", "#24272C"),
                border_width=1,
                border_color=("gray75", "#434952"),
                corner_radius=6,
            )
            card.grid(
                row=idx // 2,
                column=idx % 2,
                padx=6,
                pady=6,
                sticky="nsew",
            )

            ctk.CTkLabel(
                card,
                text=title,
                font=("Arial", 15, "bold"),
                anchor="w",
            ).pack(fill="x", padx=12, pady=(10, 4))

            body_label = ctk.CTkLabel(
                card,
                text="",
                font=("Consolas", 14),
                justify="left",
                anchor="nw",
            )
            body_label.pack(fill="both", expand=True, padx=12, pady=(0, 10))
            self._benchmark_card_labels[title] = body_label

    def _parse_benchmark_report(
        self, report_text: str
    ) -> tuple[str, dict[str, tuple[str, str]]] | None:
        lines = [line.strip() for line in report_text.splitlines() if line.strip()]
        if not lines:
            return None
        header_match = re.match(r"^Benchmark \((.+?)\) over (\d+) episodes:$", lines[0])
        if not header_match:
            return None

        mode_info, episodes = header_match.groups()
        mode_label = (
            "Single Agent" if mode_info.startswith("Single Agent") else mode_info
        )
        metrics: dict[str, tuple[str, str]] = {}
        for line in lines[1:]:
            match = re.match(r"^(.+?):\s+(\S+)(?:\s+(\([^)]+\)))?$", line)
            if not match:
                return None
            label, value, pct = match.groups()
            metrics[label] = (value, pct or "")
        return f"{mode_label} · {episodes} Episodes", metrics

    def _format_card_text(
        self, keys: list[str], metrics: dict[str, tuple[str, str]]
    ) -> str:
        rows = [(SHORT_LABELS.get(k, k), *metrics[k]) for k in keys if k in metrics]
        if not rows:
            return "—"

        label_w = max(len(lbl) for lbl, _, _ in rows)
        pct_w = max((len(p) for _, _, p in rows if p), default=0)
        right_w = max(len(v) + (1 + pct_w if pct_w and p else 0) for _, v, p in rows)
        if pct_w:
            val_w = right_w - 1 - pct_w
            return "\n".join(
                (
                    f"{lbl:<{label_w}}  {v:>{val_w}} {p:>{pct_w}}"
                    if p
                    else f"{lbl:<{label_w}}  {v:>{right_w}}"
                )
                for lbl, v, p in rows
            )
        return "\n".join(f"{lbl:<{label_w}}  {v:>{right_w}}" for lbl, v, _ in rows)

    def _on_bench_mode_change(self, mode_label: str) -> None:
        if mode_label == "Single Agent":
            none_label = self.variant_labels.get("none", "none")
            self.bench_variant_var.set(none_label)
            self.bench_variant_menu.configure(state="disabled")
        else:
            self.bench_variant_menu.configure(state="normal")

    def _start_benchmark(self) -> None:
        mode_label = self.bench_mode_var.get()
        mode = "single" if mode_label == "Single Agent" else "multi"
        variant = (
            "none"
            if mode == "single"
            else self._label_to_variant[self.bench_variant_var.get()]
        )
        episodes = int(self.bench_episodes_var.get())

        self.run_bench_button.configure(state="disabled")
        self.bench_mode_menu.configure(state="disabled")
        self.bench_variant_menu.configure(state="disabled")
        self.bench_episodes_menu.configure(state="disabled")
        self.benchmark_cards_frame.pack_forget()
        self.benchmark_status_label.configure(
            text=f"Running {episodes} episodes ({mode_label}, variant={variant})..."
        )
        self.benchmark_status_label.pack(pady=(8, 0))
        self.root.after(50, lambda: self._execute_benchmark(episodes, mode, variant))

    def _execute_benchmark(self, episodes: int, mode: str, variant: str) -> None:
        report_text = self.on_benchmark(episodes, mode, variant)
        parsed = self._parse_benchmark_report(report_text)
        if parsed is not None:
            header, metrics = parsed
            self.benchmark_header_label.configure(text=header)
            for title, keys in BENCHMARK_GROUPS.items():
                self._benchmark_card_labels[title].configure(
                    text=self._format_card_text(keys, metrics)
                )
            self.benchmark_status_label.pack_forget()
            self.benchmark_cards_frame.pack()
        else:
            self.benchmark_cards_frame.pack_forget()
            self.benchmark_status_label.configure(text=report_text)
            self.benchmark_status_label.pack(pady=(8, 0))

        self.run_bench_button.configure(state="normal")
        self.bench_mode_menu.configure(state="normal")
        self.bench_variant_menu.configure(
            state="normal" if mode == "multi" else "disabled"
        )
        self.bench_episodes_menu.configure(state="normal")
