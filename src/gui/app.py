import customtkinter as ctk

ctk.set_appearance_mode("light")  # "light", "dark" or "system"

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


class WumpusWorldApp:
    def __init__(
        self, root: ctk.CTk, initial_state: dict, initial_status: str, on_step, on_reset
    ):
        self.root = root
        self.root.title("Multiagent Wumpus World")
        self.root.resizable(False, False)

        self.on_step = on_step
        self.on_reset = on_reset
        self.auto_running = False
        self.current_state = initial_state
        self.fog_of_war = ctk.BooleanVar(value=True)

        self.label = ctk.CTkLabel(
            root, text="Multiagent Wumpus World", font=("Arial", 14, "bold")
        )
        self.label.pack(pady=(12, 8))

        self.center_frame = ctk.CTkFrame(root, fg_color="transparent")
        self.center_frame.pack(padx=20, pady=5)

        scale = ctk.ScalingTracker.get_widget_scaling(root)
        self.canvas_px = int(CANVAS_BASE_SIZE * scale)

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

        self.status_label = ctk.CTkLabel(root, text=initial_status, font=("Arial", 10))
        self.status_label.pack(pady=(8, 4))

        self.button_frame = ctk.CTkFrame(root, fg_color="transparent")
        self.button_frame.pack(pady=(4, 12))

        self.step_button = ctk.CTkButton(
            self.button_frame, text="Next Step", command=self._handle_step
        )
        self.step_button.pack(side="left", padx=6)

        self.auto_button = ctk.CTkButton(
            self.button_frame,
            text="Auto Run",
            fg_color="#2B7A78",
            hover_color="#205C5A",
            command=self._toggle_auto_run,
        )
        self.auto_button.pack(side="left", padx=6)

        self.reset_button = ctk.CTkButton(
            self.button_frame,
            text="New Seed",
            fg_color="#5C6370",
            hover_color="#434952",
            command=self._handle_reset,
        )
        self.reset_button.pack(side="left", padx=6)

        self._draw_board(self.current_state)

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
            text="Fog of War",
            variable=self.fog_of_war,
            font=("Arial", 12),
            command=self._on_fog_toggle,
        )
        self.fog_switch.pack(anchor="w", pady=(16, 0))

    def _on_fog_toggle(self) -> None:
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
                y1 = (height - 1 - y) * tile_size  # (0,0) is bottom-left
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

        font_size = max(8, int(tile_size * 0.34))
        for agent in state["agents"]:
            ax, ay = agent["position"]
            cx = ax * tile_size + tile_size / 2
            cy = (height - 1 - ay) * tile_size + tile_size / 2
            default_color = (
                "white"
                if ((ax, ay) in state["pits"] or (ax, ay) in state["wumpuses"])
                else "black"
            )
            self.canvas.create_text(
                cx,
                cy,
                text=agent["label"],
                fill=agent.get("color", default_color),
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
            self.auto_running = False
            self.step_button.configure(state="disabled")
            self.auto_button.configure(state="disabled", text="Auto Run")

    def _handle_reset(self) -> None:
        self.auto_running = False
        board_state, status_text = self.on_reset()
        self.current_state = board_state
        self._draw_board(self.current_state)
        self.status_label.configure(text=status_text)
        self.step_button.configure(state="normal")
        self.auto_button.configure(state="normal", text="Auto Run")

    def _toggle_auto_run(self) -> None:
        self.auto_running = not self.auto_running
        if self.auto_running:
            self.auto_button.configure(text="Pause")
            self._auto_step()
        else:
            self.auto_button.configure(text="Auto Run")

    def _auto_step(self) -> None:
        if self.auto_running:
            self._handle_step()
            if self.auto_running:
                self.root.after(AUTO_STEP_DELAY_MS, self._auto_step)
