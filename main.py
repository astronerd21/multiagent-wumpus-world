import argparse
import random
from src.environment.world import WumpusWorld
from src.agents.single_agent import LogicalSingleAgent

DEFAULT_WORLD_CONFIG = {
    "width": 10,
    "height": 10,
    "pit_prob": 0.1,
    "num_wumpuses": 3,
    "num_gold": 2,
}


def run_episode(seed: int = 42, verbose: bool = True) -> dict:
    world = WumpusWorld(**DEFAULT_WORLD_CONFIG, seed=seed)

    agent = LogicalSingleAgent(
        agent_id="agent_1", world_width=world.width, world_height=world.height, target_gold=len(world.gold),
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


def start_gui(seed: int) -> None:
    import customtkinter as ctk
    from src.gui.app import WumpusWorldApp

    world = WumpusWorld(**DEFAULT_WORLD_CONFIG, seed=seed)
    agent = LogicalSingleAgent(
        agent_id="agent_1",
        world_width=world.width,
        world_height=world.height,
        target_gold=len(world.gold),
    )
    world.register_agent(agent.agent_id, start_pos=(0, 0))
    percept = world.get_percept(agent.agent_id)

    def step_simulation():
        nonlocal percept
        if world.is_done():
            return None

        agent.perceive(percept)
        action = agent.choose_action()
        percepts = world.step({agent.agent_id: action})
        percept = percepts[agent.agent_id]
        state = world.agents[agent.agent_id]

        status = (
            f"Seed: {seed} | "
            f"Step: {world.step_count} | "
            f"Action: {action.name} | "
            f"Score: {state.score}"
        )
        if world.is_done():
            status += " (Finished)"

        return world.render_ascii(), status, world.is_done()

    root = ctk.CTk()
    WumpusWorldApp(
        root,
        initial_board=world.render_ascii(),
        initial_status=f"Seed: {seed} | Step: 0 | Score: 0",
        on_step=step_simulation,
    )
    root.mainloop()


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
        start_gui(seed=seed)
