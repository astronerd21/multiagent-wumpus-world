import argparse
import random
import customtkinter as ctk
from src.environment.world import WumpusWorld
from src.agents.single_agent import LogicalSingleAgent

DEFAULT_WORLD_CONFIG = {
    "width": 10,
    "height": 10,
    "pit_prob": 0.1,
    "num_wumpuses": 3,
    "num_gold": 2,
}

ctk.set_appearance_mode("light")  # "light", "dark" or "system"


class WumpusWorldApp:
    def __init__(self, root: ctk.CTk, seed: int = 42):
        self.root = root
        self.root.title("Multiagent Wumpus World")
        self.root.geometry("800x400")
        self.seed = seed

        self.label = ctk.CTkLabel(
            root, text="Multiagent Wumpus World", font=("Arial", 14)
        )
        self.label.pack(pady=10)

        # World and agent setup
        self.world = WumpusWorld(**DEFAULT_WORLD_CONFIG, seed=self.seed)

        self.agent = LogicalSingleAgent(
            agent_id="agent_1",
            world_width=self.world.width,
            world_height=self.world.height,
        )
        self.world.register_agent(self.agent.agent_id, start_pos=(0, 0))
        self.percept = self.world.get_percept(self.agent.agent_id)

        self.board_label = ctk.CTkLabel(
            root, text=self.world.render_ascii(), font=("Courier", 12), justify="left"
        )
        self.board_label.pack(pady=10)

        self.status_label = ctk.CTkLabel(
            root, text=f"Seed: {self.seed} | Step: 0 | Score: 0", font=("Arial", 10)
        )
        self.status_label.pack(pady=5)

        self.step_button = ctk.CTkButton(
            root, text="Next Step", command=self.step_simulation
        )
        self.step_button.pack(pady=10)

    def step_simulation(self) -> None:
        if self.world.is_done():
            return

        self.agent.perceive(self.percept)
        action = self.agent.choose_action()
        percepts = self.world.step({self.agent.agent_id: action})
        self.percept = percepts[self.agent.agent_id]
        state = self.world.agents[self.agent.agent_id]

        self.board_label.configure(text=self.world.render_ascii())
        status = (
            f"Seed: {self.seed} | "
            f"Step: {self.world.step_count} | "
            f"Action: {action.name} | "
            f"Score: {state.score}"
        )
        if self.world.is_done():
            status += " (Finished)"
            self.step_button.configure(state="disabled")

        self.status_label.configure(text=status)


def run_episode(seed: int = 42, verbose: bool = True) -> dict:
    world = WumpusWorld(**DEFAULT_WORLD_CONFIG, seed=seed)

    agent = LogicalSingleAgent(
        agent_id="agent_1", world_width=world.width, world_height=world.height
    )
    world.register_agent(agent.agent_id, start_pos=(0, 0))

    if verbose:
        print(f"=== Starting Episode (seed={seed}) ===")
        print(world.render_ascii())

    percept = world.get_percept(agent.agent_id)
    while not world.is_done():
        agent.perceive(percept)
        action = agent.choose_action()
        percepts = world.step({agent.agent_id: action})
        percept = percepts[agent.agent_id]

        if verbose:
            print(f"Step {world.step_count}: Percept={percept} -> Action={action.name}")
            print(world.render_ascii())
            print("-" * 30)

    state = world.agents[agent.agent_id]
    return {
        "seed": seed,
        "steps": world.step_count,
        "alive": state.alive,
        "has_gold": state.has_gold,
        "escaped": state.escaped,
        "score": state.score,
    }


def run_benchmark(episodes: int = 500) -> None:
    results = [run_episode(seed=i, verbose=False) for i in range(episodes)]
    wins = sum(1 for r in results if r["has_gold"] and r["escaped"])
    deaths = sum(1 for r in results if not r["alive"])
    avg_score = sum(r["score"] for r in results) / episodes
    avg_steps = sum(r["steps"] for r in results) / episodes

    print(f"Benchmark over {episodes} episodes:")
    print(f"  Wins (Gold + Escaped): {wins} ({wins / episodes:.1%})")
    print(f"  Deaths:                {deaths} ({deaths / episodes:.1%})")
    print(
        f"  Safe Retreats:         {episodes - wins - deaths} ({(episodes - wins - deaths) / episodes:.1%})"
    )
    print(f"  Average Score:         {avg_score:.2f}")
    print(f"  Average Steps:         {avg_steps:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wumpus World Single-Agent Baseline")
    parser.add_argument(
        "--benchmark", type=int, default=0, help="Run N headless episodes"
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run single episode in terminal instead of GUI",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed for single run"
    )
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else random.randint(0, 999_999)

    if args.benchmark > 0:
        run_benchmark(args.benchmark)
    elif args.cli:
        res = run_episode(seed=seed, verbose=True)
        print("Result:", res)
    else:
        root = ctk.CTk()
        app = WumpusWorldApp(root, seed=seed)
        root.mainloop()
