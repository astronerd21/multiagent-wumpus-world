import customtkinter as ctk

ctk.set_appearance_mode("light")  # "light", "dark" or "system"

TILE_SIZE = 60
GRID_SIZE = 10

COLORS = {
    "unvisited": "#2B2D31",
    "visited": "#E6E8EC",
    "grid_line": "#949BA4",
    "agent": "#0064FF",
    "wumpus": "#960000",
    "gold": "#FFD700",
    "pit": "#323232",
    "breeze": "#ADD8E6",
    "stench": "#FFB6C1",
    "breeze_stench": "#D8B4FE",
}


class WumpusWorldApp:
    def __init__(
        self, root: ctk.CTk, initial_state: dict, initial_status: str, on_step
    ):
        self.root = root
        self.root.title("Multiagent Wumpus World")
        self.root.geometry("800x600")
        self.root.resizable(False, False)
        self.on_step = on_step

        self.label = ctk.CTkLabel(
            root, text="Multiagent Wumpus World", font=("Arial", 14)
        )
        self.label.pack(pady=10)

        canvas_size = GRID_SIZE * TILE_SIZE
        self.canvas = ctk.CTkCanvas(
            root,
            width=canvas_size,
            height=canvas_size,
            bg=COLORS["unvisited"],
            highlightthickness=1,
            highlightbackground=COLORS["grid_line"],
        )
        self.canvas.pack(pady=10)

        self.status_label = ctk.CTkLabel(root, text=initial_status, font=("Arial", 10))
        self.status_label.pack(pady=5)

        self.step_button = ctk.CTkButton(
            root, text="Next Step", command=self._handle_step
        )
        self.step_button.pack(pady=10)

        self._draw_board(initial_state)

    def _draw_board(self, state: dict) -> None:
        self.canvas.delete("all")

        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                cell = (x, y)
                x1 = x * TILE_SIZE
                y1 = (GRID_SIZE - 1 - y) * TILE_SIZE  # (0,0) is bottom-left
                x2 = x1 + TILE_SIZE
                y2 = y1 + TILE_SIZE

                if cell not in state["visited"]:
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

        for agent in state["agents"]:
            ax, ay = agent["position"]
            cx = ax * TILE_SIZE + TILE_SIZE // 2
            cy = (GRID_SIZE - 1 - ay) * TILE_SIZE + TILE_SIZE // 2
            text_color = (
                "white"
                if ((ax, ay) in state["pits"] or (ax, ay) in state["wumpuses"])
                else "black"
            )
            self.canvas.create_text(
                cx,
                cy,
                text=agent["label"],
                fill=text_color,
                font=("Consolas", 13, "bold"),
            )

    def _handle_step(self) -> None:
        result = self.on_step()
        if result is None:
            return

        board_state, status_text, is_done = result
        self._draw_board(board_state)
        self.status_label.configure(text=status_text)

        if is_done:
            self.step_button.configure(state="disabled")
