import customtkinter as ctk

ctk.set_appearance_mode("light")  # "light", "dark" or "system"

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
    def __init__(self, root: ctk.CTk, initial_board: str, initial_status: str, on_step):
        self.root = root
        self.root.title("Multiagent Wumpus World")
        self.root.geometry("800x400")
        self.on_step = on_step

        self.label = ctk.CTkLabel(
            root, text="Multiagent Wumpus World", font=("Arial", 14)
        )
        self.label.pack(pady=10)

        self.board_label = ctk.CTkLabel(
            root, text=initial_board, font=("Courier", 12), justify="left"
        )
        self.board_label.pack(pady=10)

        self.status_label = ctk.CTkLabel(root, text=initial_status, font=("Arial", 10))
        self.status_label.pack(pady=5)

        self.step_button = ctk.CTkButton(
            root, text="Next Step", command=self._handle_step
        )
        self.step_button.pack(pady=10)

    def _handle_step(self) -> None:
        result = self.on_step()
        if result is None:
            return

        board_text, status_text, is_done = result
        self.board_label.configure(text=board_text)
        self.status_label.configure(text=status_text)

        if is_done:
            self.step_button.configure(state="disabled")
