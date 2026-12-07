import argparse
import random
from src.environment.models import Direction
from src.environment.world import WumpusWorld
from src.agents.single_agent import LogicalSingleAgent

DEFAULT_WORLD_CONFIG = {
    "width": 10,
    "height": 10,
    "pit_prob": 0.1,
    "num_wumpuses": 3,
    "num_gold": 2,
}

DIRECTION_ARROWS = {
    Direction.NORTH: "A^",
    Direction.EAST: "A>",
    Direction.SOUTH: "Av",
    Direction.WEST: "A<",
}


def run_episode(seed: int = 42, verbose: bool = True) -> dict:
    world = WumpusWorld(**DEFAULT_WORLD_CONFIG, seed=seed)
    target_gold = len(world.gold)

    agent = LogicalSingleAgent(
        agent_id="agent_1",
        world_width=world.width,
        world_height=world.height,
        target_gold=target_gold,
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
        "max_steps": world.max_steps,
        "alive": state.alive,
        "has_gold": state.has_gold,
        "gold_count": state.gold_count,
        "target_gold": target_gold,
        "escaped": state.escaped,
        "score": state.score,
    }


def format_benchmark(episodes: int = 500, mode: str = "single") -> str:
    if episodes <= 0:
        raise ValueError("episodes must be greater than zero")
    if mode == "multi":
        return "Multi Agent benchmark is not implemented yet."

    results = [run_episode(seed=i, verbose=False) for i in range(episodes)]
    outcomes = {
        name: 0
        for name in ("Full Wins", "Partial Wins", "Safe Retreats", "Deaths", "Timeouts")
    }
    for result in results:
        gold_count = result["gold_count"]
        target_gold = result["target_gold"]
        if gold_count < 0 or target_gold < 0:
            raise ValueError("gold counts must not be negative")
        if gold_count > target_gold:
            raise ValueError("gold_count cannot exceed target_gold")

        # Death takes precedence, including on the final allowed step.
        if not result["alive"]:
            outcome = "Deaths"
        elif result["escaped"]:
            # With no gold available, escaping completes the full objective.
            if gold_count == target_gold:
                outcome = "Full Wins"
            elif gold_count > 0:
                outcome = "Partial Wins"
            else:
                outcome = "Safe Retreats"
        elif result["steps"] >= result["max_steps"]:
            outcome = "Timeouts"
        else:
            raise ValueError("episode ended without escape, death, or timeout")
        outcomes[outcome] += 1
    avg_score = sum(r["score"] for r in results) / episodes
    avg_steps = sum(r["steps"] for r in results) / episodes

    return (
        f"Benchmark ({mode.title()} Agent) over {episodes} episodes:\n"
        + "".join(
            f"  {name}: {count} ({count / episodes:.1%})\n"
            for name, count in outcomes.items()
        )
        + f"  Average Score:         {avg_score:.2f}\n"
        f"  Average Steps:         {avg_steps:.2f}"
    )


def run_benchmark(episodes: int = 500) -> None:
    print(format_benchmark(episodes))


def start_gui(seed: int) -> None:
    import customtkinter as ctk
    from src.gui.app import WumpusWorldApp

    current_seed = seed
    current_mode = "single"

    def create_simulation(sim_seed: int, mode: str = "single"):
        new_world = WumpusWorld(**DEFAULT_WORLD_CONFIG, seed=sim_seed)
        new_agent = LogicalSingleAgent(
            agent_id="agent_1",
            world_width=new_world.width,
            world_height=new_world.height,
            target_gold=len(new_world.gold),
        )
        new_world.register_agent(new_agent.agent_id, start_pos=(0, 0))
        new_percept = new_world.get_percept(new_agent.agent_id)
        new_visited = {state.position for state in new_world.agents.values()}
        return new_world, new_agent, new_percept, new_visited

    world, agent, percept, visited = create_simulation(current_seed, current_mode)

    def get_board_state() -> dict:
        for agent_state in world.agents.values():
            visited.add(agent_state.position)

        breeze_tiles = {n for pos in world.pits for n in world.get_neighbors(pos)}
        stench_tiles = {n for pos in world.wumpuses for n in world.get_neighbors(pos)}
        active_agents = [
            {
                "position": s.position,
                "label": DIRECTION_ARROWS.get(s.direction, "A"),
            }
            for s in world.agents.values()
            if s.alive and not s.escaped
        ]

        return {
            "width": world.width,
            "height": world.height,
            "visited": visited,
            "pits": world.pits,
            "wumpuses": world.wumpuses,
            "gold": world.gold,
            "breeze_tiles": breeze_tiles,
            "stench_tiles": stench_tiles,
            "agents": active_agents,
        }

    def start_mode(mode: str):
        nonlocal current_mode, world, agent, percept, visited
        current_mode = mode
        world, agent, percept, visited = create_simulation(current_seed, current_mode)
        return get_board_state(), f"Seed: {current_seed} | Step: 0 | Score: 0"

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
            f"Seed: {current_seed} | "
            f"Step: {world.step_count} | "
            f"Score: {state.score}"
        )
        if world.is_done():
            status += " (Finished)"

        return get_board_state(), status, world.is_done()

    def reset_simulation():
        nonlocal current_seed, world, agent, percept, visited
        current_seed = random.randint(0, 999_999)
        world, agent, percept, visited = create_simulation(current_seed, current_mode)
        return get_board_state(), f"Seed: {current_seed} | Step: 0 | Score: 0"

    root = ctk.CTk()
    WumpusWorldApp(
        root,
        on_start_mode=start_mode,
        on_step=step_simulation,
        on_reset=reset_simulation,
        on_benchmark=format_benchmark,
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
