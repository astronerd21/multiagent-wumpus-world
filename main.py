import argparse
import random

from src.agents.base_agent import BaseAgent
from src.agents.multi_agent import LogicalMultiAgent
from src.agents.single_agent import LogicalSingleAgent
from src.environment.models import Direction
from src.environment.world import WumpusWorld

BASE_WORLD_CONFIG = {
    "width": 10,
    "height": 10,
    "pit_prob": 0.1,
    "num_wumpuses": 3,
    "num_gold": 2,
}

SINGLE_WORLD_CONFIG = {
    **BASE_WORLD_CONFIG,
    "wumpus_hp": 1,
    "allow_arrow_resupply": False,
}

MULTI_WORLD_CONFIG = {
    **BASE_WORLD_CONFIG,
    "wumpus_hp": 2,
    "allow_arrow_resupply": True,
}

DIRECTION_ARROWS = {
    Direction.NORTH: "^",
    Direction.EAST: ">",
    Direction.SOUTH: "v",
    Direction.WEST: "<",
}

# (agent_id, exploration profile, spawn direction, GUI label, GUI color)
# All agents spawn facing into the board so no turns are wasted on the walls.
MULTI_AGENT_SPECS = [
    ("agent_1", Direction.EAST, Direction.EAST, "1", "#0055D4"),
    ("agent_2", Direction.NORTH, Direction.NORTH, "2", "#008040"),
    ("agent_3", Direction.WEST, Direction.EAST, "3", "#8E24AA"),
    ("agent_4", Direction.SOUTH, Direction.NORTH, "4", "#C65102"),
]


def _setup_world_and_agents(
    seed: int, mode: str
) -> tuple[WumpusWorld, dict[str, BaseAgent], dict[str, object]]:
    if mode == "single":
        config = SINGLE_WORLD_CONFIG
    elif mode == "multi":
        config = MULTI_WORLD_CONFIG
    else:
        raise ValueError(f"Unknown mode: {mode}")
    world = WumpusWorld(**config, seed=seed)
    target_gold = len(world.gold)
    agents: dict[str, BaseAgent] = {}

    if mode == "single":
        agent = LogicalSingleAgent(
            agent_id="agent_1",
            world_width=world.width,
            world_height=world.height,
            target_gold=target_gold,
        )
        world.register_agent(agent.agent_id, start_pos=(0, 0), direction=Direction.EAST)
        agents[agent.agent_id] = agent
    elif mode == "multi":
        for agent_id, profile, direction, _, _ in MULTI_AGENT_SPECS:
            agent = LogicalMultiAgent(
                agent_id=agent_id,
                world_width=world.width,
                world_height=world.height,
                target_gold=target_gold,
                start_pos=(0, 0),
                direction=direction,
                profile=profile,
            )
            world.register_agent(agent_id, start_pos=(0, 0), direction=direction)
            agents[agent_id] = agent
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    percepts = {agent_id: world.get_percept(agent_id) for agent_id in agents}
    return world, agents, percepts


def run_episode(seed: int = 42, verbose: bool = True, mode: str = "single") -> dict:
    world, agents, percepts = _setup_world_and_agents(seed=seed, mode=mode)
    target_gold = len(world.gold)

    if verbose:
        print(f"=== Starting {mode.title()} Episode (seed={seed}) ===")
        print(world.render_ascii())

    while not world.is_done():
        actions = {}
        for agent_id, agent in agents.items():
            state = world.agents[agent_id]
            if not state.alive or state.escaped:
                continue
            agent.perceive(percepts[agent_id])
            actions[agent_id] = agent.choose_action()

        percepts = world.step(actions)

        if verbose:
            action_summary = ", ".join(
                f"{aid}={act.name}" for aid, act in actions.items()
            )
            print(f"Step {world.step_count}: {action_summary}")
            print(world.render_ascii())
            print("-" * 30)

    if mode == "single":
        state = world.agents["agent_1"]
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

    states = list(world.agents.values())
    any_alive = any(s.alive for s in states)
    any_escaped = any(s.escaped for s in states)
    collected_gold = sum(s.gold_count for s in states if s.escaped and s.has_gold)
    total_score = sum(s.score for s in states)

    return {
        "seed": seed,
        "steps": world.step_count,
        "max_steps": world.max_steps,
        "alive": any_alive,
        "any_alive": any_alive,
        "all_dead": not any_alive,
        "has_gold": collected_gold > 0,
        "gold_count": collected_gold,
        "target_gold": target_gold,
        "escaped": any_escaped,
        "score": total_score,
    }


def format_benchmark(episodes: int = 500, mode: str = "single") -> str:
    if episodes <= 0:
        raise ValueError("episodes must be greater than zero")
    if mode not in ("single", "multi"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    results = [run_episode(seed=i, verbose=False, mode=mode) for i in range(episodes)]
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

        # Death takes precedence only when no agent survived (single: agent died; multi: all died).
        if not result["alive"]:
            outcome = "Deaths"
        elif result["escaped"]:
            # With no gold available, escaping completes the full objective.
            if gold_count >= target_gold:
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

    count_w = max(len(str(episodes)), 4)
    right_col_w = count_w + 9

    lines = [f"Benchmark ({mode.title()} Agent) over {episodes} episodes:"]
    for name, count in outcomes.items():
        label = f"{name}:"
        pct = f"({count / episodes:.1%})"
        lines.append(f"  {label:<16}{count:>{count_w}} {pct:>8}")
    lines.append(f"  {'Average Score:':<16}{avg_score:>{right_col_w}.2f}")
    lines.append(f"  {'Average Steps:':<16}{avg_steps:>{right_col_w}.2f}")
    return "\n".join(lines)


def run_benchmark(episodes: int = 500, mode: str = "single") -> None:
    print(format_benchmark(episodes, mode=mode))


def start_gui(seed: int) -> None:
    import customtkinter as ctk
    from src.gui.app import WumpusWorldApp

    current_seed = seed
    current_mode = "single"
    agent_visuals = {
        agent_id: (prefix, color) for agent_id, _, _, prefix, color in MULTI_AGENT_SPECS
    }

    def create_simulation(sim_seed: int, mode: str = "single"):
        new_world, new_agents, new_percepts = _setup_world_and_agents(
            seed=sim_seed, mode=mode
        )
        new_visited = {state.position for state in new_world.agents.values()}
        return new_world, new_agents, new_percepts, new_visited

    world, agents, percepts, visited = create_simulation(current_seed, current_mode)

    def get_board_state() -> dict:
        for agent_state in world.agents.values():
            visited.add(agent_state.position)

        breeze_tiles = {n for pos in world.pits for n in world.get_neighbors(pos)}
        stench_tiles = {n for pos in world.wumpuses for n in world.get_neighbors(pos)}

        active_agents = []
        for agent_id, s in world.agents.items():
            if not s.alive or s.escaped:
                continue
            arrow = DIRECTION_ARROWS.get(s.direction, "")
            if current_mode == "multi":
                prefix, color = agent_visuals.get(agent_id, ("A", "black"))
                active_agents.append(
                    {
                        "position": s.position,
                        "label": f"{prefix}{arrow}",
                        "color": color,
                    }
                )
            else:
                active_agents.append(
                    {
                        "position": s.position,
                        "label": f"A{arrow}",
                    }
                )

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

    def format_status() -> str:
        total_score = sum(s.score for s in world.agents.values())
        status = (
            f"Seed: {current_seed} | "
            f"Step: {world.step_count} | "
            f"Score: {total_score}"
        )
        if current_mode == "multi":
            alive_count = sum(
                1 for s in world.agents.values() if s.alive and not s.escaped
            )
            escaped_count = sum(1 for s in world.agents.values() if s.escaped)
            status += f" | Active: {alive_count}/4 | Escaped: {escaped_count}"
        if world.is_done():
            status += " (Finished)"
        return status

    def start_mode(mode: str):
        nonlocal current_mode, world, agents, percepts, visited
        current_mode = mode
        world, agents, percepts, visited = create_simulation(current_seed, current_mode)
        return get_board_state(), format_status()

    def step_simulation():
        nonlocal percepts
        if world.is_done():
            return None

        actions = {}
        for agent_id, agent in agents.items():
            state = world.agents[agent_id]
            if not state.alive or state.escaped:
                continue
            agent.perceive(percepts[agent_id])
            actions[agent_id] = agent.choose_action()

        percepts = world.step(actions)
        return get_board_state(), format_status(), world.is_done()

    def reset_simulation():
        nonlocal current_seed, world, agents, percepts, visited
        current_seed = random.randint(0, 999_999)
        world, agents, percepts, visited = create_simulation(current_seed, current_mode)
        return get_board_state(), format_status()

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
    parser = argparse.ArgumentParser(description="Wumpus World Simulation")
    parser.add_argument(
        "--benchmark", type=int, default=0, help="Run N headless episodes"
    )
    parser.add_argument(
        "--mode",
        choices=["single", "multi"],
        default="single",
        help="Simulation mode for CLI or benchmark (default: single)",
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
        run_benchmark(args.benchmark, mode=args.mode)
    elif args.cli:
        res = run_episode(seed=seed, verbose=True, mode=args.mode)
        print("Result:", res)
    else:
        start_gui(seed=seed)
