import argparse
import random
from collections import deque

from src.agents.base_agent import BaseAgent
from src.agents.multi_agent import LogicalMultiAgent
from src.agents.single_agent import LogicalSingleAgent
from src.communication.message_bus import Message, MessageBus, MessageType
from src.environment.models import Action, Direction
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

VALID_VARIANTS = ("none", "comm", "cnp", "planning")
IMPLEMENTED_VARIANTS = ("none", "comm")

VARIANT_LABELS = {
    "none": "None (A)",
    "comm": "Comm (B)",
    "cnp": "CNP (C)",
    "planning": "Planning (D)",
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


def _validate_mode_and_variant(mode: str, variant: str) -> None:
    if mode not in ("single", "multi"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if variant not in VALID_VARIANTS:
        valid_str = ", ".join(VALID_VARIANTS)
        raise ValueError(f"Unknown variant: {variant!r}. Expected one of: {valid_str}.")
    if mode == "single" and variant != "none":
        raise ValueError(
            f"Variant {variant!r} is only supported in multi-agent mode "
            f"(got mode='single')."
        )
    if variant not in IMPLEMENTED_VARIANTS:
        raise NotImplementedError(f"Variant {variant!r} is not implemented yet.")


def _setup_world_and_agents(
    seed: int, mode: str, variant: str = "none"
) -> tuple[WumpusWorld, dict[str, BaseAgent], dict[str, object]]:
    _validate_mode_and_variant(mode, variant)
    config = SINGLE_WORLD_CONFIG if mode == "single" else MULTI_WORLD_CONFIG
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
    elif variant in ("none", "comm"):
        for agent_id, profile, direction, _, _ in MULTI_AGENT_SPECS:
            agent = LogicalMultiAgent(
                agent_id=agent_id,
                world_width=world.width,
                world_height=world.height,
                target_gold=target_gold,
                start_pos=(0, 0),
                direction=direction,
                profile=profile,
                allow_arrow_resupply=world.allow_arrow_resupply,
            )
            world.register_agent(agent_id, start_pos=(0, 0), direction=direction)
            agents[agent_id] = agent
    else:
        raise NotImplementedError(f"Variant {variant!r} is not implemented yet.")

    percepts = {agent_id: world.get_percept(agent_id) for agent_id in agents}
    return world, agents, percepts


def _initialize_simulation(seed: int, mode: str, variant: str):
    world, agents, percepts = _setup_world_and_agents(seed, mode, variant)
    bus = MessageBus() if variant != "none" else None
    for agent_id, agent in agents.items():
        state = world.agents[agent_id]
        if state.alive and not state.escaped:
            agent.perceive(percepts[agent_id])
            if bus is not None:
                for message in agent.drain_outbox(step=world.step_count):
                    bus.send(message)
    return world, agents, percepts, bus


def _simulation_step(world, agents, bus=None):
    """Deliver prior messages, act once, and process each resulting percept."""
    if bus is not None:
        inboxes = bus.deliver(world.agents, step=world.step_count + 1)
        for agent_id, messages in inboxes.items():
            agents[agent_id].receive_messages(messages)

    active = {
        agent_id
        for agent_id, state in world.agents.items()
        if state.alive and not state.escaped
    }
    actions = {
        agent_id: agent.choose_action()
        for agent_id, agent in agents.items()
        if agent_id in active
    }
    percepts = world.step(actions)
    for agent_id, agent in agents.items():
        state = world.agents[agent_id]
        if agent_id in active and not state.alive and bus is not None:
            bus.send(
                Message(
                    sender_id=agent_id,
                    msg_type=MessageType.AGENT_DEAD,
                    payload={"pos": state.position},
                    step=world.step_count - 1,
                )
            )
        elif state.alive and not state.escaped:
            agent.perceive(percepts[agent_id])
            if bus is not None:
                for message in agent.drain_outbox(step=world.step_count):
                    bus.send(message)
    return percepts, actions


def _reachable_safe_cells(world) -> set[tuple[int, int]]:
    start = (0, 0)
    if start in world.pits:
        return set()
    reachable = {start}
    pending = deque([start])
    while pending:
        for neighbor in world.get_neighbors(pending.popleft()):
            if neighbor not in world.pits and neighbor not in reachable:
                reachable.add(neighbor)
                pending.append(neighbor)
    return reachable


COORDINATION_MESSAGE_TYPES = {
    MessageType.CFP,
    MessageType.BID,
    MessageType.ACCEPT,
    MessageType.REJECT,
    MessageType.DONE,
    MessageType.CANCEL,
    MessageType.PLAN,
    MessageType.REPLAN_REQUEST,
    MessageType.PLAN_DONE,
    MessageType.PLAN_ABORT,
}


def run_episode(
    seed: int = 42,
    verbose: bool = True,
    mode: str = "single",
    variant: str = "none",
) -> dict:
    world, agents, percepts, bus = _initialize_simulation(
        seed=seed, mode=mode, variant=variant
    )
    target_gold = len(world.gold)
    reachable_safe_cells = _reachable_safe_cells(world)
    solvable_no_pits = world.gold.issubset(reachable_safe_cells)
    initial_wumpuses = len(world.wumpuses)
    visited_cells = {state.position for state in world.agents.values()}
    pit_deaths = 0
    wumpus_deaths = 0
    shots = 0
    hits = 0
    wumpus_kills = 0
    move_actions = 0
    same_step_new_cell_collisions = 0
    total_actions = 0

    if verbose:
        header_variant = f", variant={variant}" if mode == "multi" else ""
        print(f"=== Starting {mode.title()} Episode (seed={seed}{header_variant}) ===")
        print(world.render_ascii())

    while not world.is_done():
        visited_before = set(visited_cells)
        active_before = {
            agent_id
            for agent_id, state in world.agents.items()
            if state.alive and not state.escaped
        }
        positions_before = {
            agent_id: world.agents[agent_id].position for agent_id in active_before
        }
        wumpuses_before = set(world.wumpuses)
        percepts, actions = _simulation_step(world, agents, bus)
        total_actions += sum(action != Action.NO_OP for action in actions.values())
        shots += sum(action == Action.SHOOT for action in actions.values())
        hits += sum(
            action == Action.SHOOT and percepts[agent_id].hit_wumpus
            for agent_id, action in actions.items()
        )
        wumpus_kills += len(wumpuses_before - world.wumpuses)

        entered_cells: dict[tuple[int, int], int] = {}
        for agent_id in active_before:
            state = world.agents[agent_id]
            if not state.alive:
                if state.position in world.pits:
                    pit_deaths += 1
                elif state.position in wumpuses_before:
                    wumpus_deaths += 1
            if (
                actions.get(agent_id) == Action.MOVE_FORWARD
                and state.position != positions_before[agent_id]
            ):
                move_actions += 1
                entered_cells[state.position] = entered_cells.get(state.position, 0) + 1
            visited_cells.add(state.position)
        same_step_new_cell_collisions += sum(
            1
            for cell, count in entered_cells.items()
            if cell not in visited_before and count >= 2
        )

        if verbose:
            action_summary = ", ".join(
                f"{aid}={act.name}" for aid, act in actions.items()
            )
            print(f"Step {world.step_count}: {action_summary}")
            print(world.render_ascii())
            print("-" * 30)

    timed_out = world.step_count >= world.max_steps
    message_count = bus.message_count if bus is not None else 0
    messages_by_type = {
        message_type: (
            bus.message_type_counts.get(message_type, 0) if bus is not None else 0
        )
        for message_type in MessageType
    }
    belief_messages = sum(
        count
        for message_type, count in messages_by_type.items()
        if message_type not in COORDINATION_MESSAGE_TYPES | {MessageType.AGENT_DEAD}
    )
    coord_messages = sum(
        messages_by_type[message_type]
        for message_type in COORDINATION_MESSAGE_TYPES
    )
    agent_dead_messages = messages_by_type[MessageType.AGENT_DEAD]
    message_metrics = {
        "message_count": message_count,
        "messages_by_type": messages_by_type,
        "belief_messages": belief_messages,
        "coord_messages": coord_messages,
        "agent_dead_messages": agent_dead_messages,
        "reachable_safe_cells": len(reachable_safe_cells),
        "solvable_no_pits": solvable_no_pits,
        "initial_wumpuses": initial_wumpuses,
        "pit_deaths": pit_deaths,
        "wumpus_deaths": wumpus_deaths,
        "shots": shots,
        "hits": hits,
        "wumpus_kills": wumpus_kills,
        "unique_visited": len(visited_cells),
        "move_actions": move_actions,
        "same_step_new_cell_collisions": same_step_new_cell_collisions,
    }

    if mode == "single":
        state = world.agents["agent_1"]
        gold_collected = state.gold_count
        gold_returned = state.gold_count if (state.escaped and state.has_gold) else 0
        dead_agents = 0 if state.alive else 1
        timed_out_agents = 1 if (timed_out and state.alive and not state.escaped) else 0
        return {
            "seed": seed,
            "mode": mode,
            "variant": variant,
            "steps": world.step_count,
            "max_steps": world.max_steps,
            "num_agents": 1,
            "alive": state.alive,
            "has_gold": state.has_gold,
            "gold_count": state.gold_count,
            "gold_collected": gold_collected,
            "gold_returned": gold_returned,
            "target_gold": target_gold,
            "escaped": state.escaped,
            "score": state.score,
            "total_actions": total_actions,
            "dead_agents": dead_agents,
            "timed_out_agents": timed_out_agents,
            **message_metrics,
        }

    states = list(world.agents.values())
    num_agents = len(states)
    any_alive = any(s.alive for s in states)
    any_escaped = any(s.escaped for s in states)
    gold_collected = sum(s.gold_count for s in states)
    gold_returned = sum(s.gold_count for s in states if s.escaped and s.has_gold)
    total_score = sum(s.score for s in states)
    dead_agents = sum(1 for s in states if not s.alive)
    timed_out_agents = (
        sum(1 for s in states if s.alive and not s.escaped) if timed_out else 0
    )

    return {
        "seed": seed,
        "mode": mode,
        "variant": variant,
        "steps": world.step_count,
        "max_steps": world.max_steps,
        "num_agents": num_agents,
        "alive": any_alive,
        "any_alive": any_alive,
        "all_dead": not any_alive,
        "has_gold": gold_returned > 0,
        "gold_count": gold_returned,
        "gold_collected": gold_collected,
        "gold_returned": gold_returned,
        "target_gold": target_gold,
        "escaped": any_escaped,
        "score": total_score,
        "total_actions": total_actions,
        "dead_agents": dead_agents,
        "timed_out_agents": timed_out_agents,
        **message_metrics,
    }


def format_benchmark(
    episodes: int = 500, mode: str = "single", variant: str = "none"
) -> str:
    if episodes <= 0:
        raise ValueError("episodes must be greater than zero")
    _validate_mode_and_variant(mode, variant)

    results = [
        run_episode(seed=i, verbose=False, mode=mode, variant=variant)
        for i in range(episodes)
    ]
    outcomes = {
        name: 0
        for name in ("Full Wins", "Partial Wins", "Safe Retreats", "Deaths", "Timeouts")
    }

    for r in results:
        gold_count, target_gold = r["gold_count"], r["target_gold"]
        if gold_count < 0 or target_gold < 0:
            raise ValueError("gold counts must not be negative")
        if gold_count > target_gold:
            raise ValueError("gold_count cannot exceed target_gold")

        if not r["alive"]:
            outcome = "Deaths"
        elif r["escaped"]:
            if gold_count >= target_gold:
                outcome = "Full Wins"
            elif gold_count > 0:
                outcome = "Partial Wins"
            else:
                outcome = "Safe Retreats"
        elif r["steps"] >= r["max_steps"]:
            outcome = "Timeouts"
        else:
            raise ValueError("episode ended without escape, death, or timeout")
        outcomes[outcome] += 1

    total_target = sum(r["target_gold"] for r in results)
    gold_col = sum(r["gold_collected"] for r in results)
    gold_ret = sum(r["gold_returned"] for r in results)
    total_actions = sum(r["total_actions"] for r in results)
    total_dead = sum(r["dead_agents"] for r in results)
    total_runs = sum(r["num_agents"] for r in results)
    ep_with_death = sum(1 for r in results if r["dead_agents"] > 0)
    total_timed_out = sum(r["timed_out_agents"] for r in results)
    total_msgs = sum(r["message_count"] for r in results)
    total_solvable = sum(r["solvable_no_pits"] for r in results)
    total_belief = sum(r["belief_messages"] for r in results)
    total_coord = sum(r["coord_messages"] for r in results)
    total_survived = total_runs - total_dead

    def pct(num: int, den: int) -> str:
        return f"({num / den:.1%})" if den > 0 else "(0.0%)"

    rows: list[tuple[str, str, str | None]] = [
        *((name, str(count), pct(count, episodes)) for name, count in outcomes.items()),
        ("Average Score", f"{sum(r['score'] for r in results) / episodes:.2f}", None),
        ("Average Steps", f"{sum(r['steps'] for r in results) / episodes:.2f}", None),
        ("Gold Collected", f"{gold_col}/{total_target}", pct(gold_col, total_target)),
        ("Gold Returned", f"{gold_ret}/{total_target}", pct(gold_ret, total_target)),
        ("Total Actions", str(total_actions), None),
        ("Avg Actions/Ep", f"{total_actions / episodes:.2f}", None),
        ("Dead Agents/Ep", f"{total_dead / episodes:.2f}", None),
        ("Agent Death Rate", f"{total_dead}/{total_runs}", pct(total_dead, total_runs)),
        (
            "Agent Survival",
            f"{total_survived}/{total_runs}",
            pct(total_survived, total_runs),
        ),
        ("Episodes w/ Death", str(ep_with_death), pct(ep_with_death, episodes)),
        (
            "Timed-Out Agents",
            f"{total_timed_out}/{total_runs}",
            pct(total_timed_out, total_runs),
        ),
        ("Total Messages", str(total_msgs), None),
        ("Avg Messages/Ep", f"{total_msgs / episodes:.2f}", None),
        (
            "Win / Solvable",
            f"{outcomes['Full Wins']}/{total_solvable}",
            pct(outcomes["Full Wins"], total_solvable),
        ),
        (
            "Belief Msgs/Ep",
            f"{total_belief / episodes:.2f}",
            pct(total_belief, total_msgs),
        ),
        (
            "Coord Msgs/Ep",
            f"{total_coord / episodes:.2f}",
            pct(total_coord, total_msgs),
        ),
        (
            "Msgs/Action",
            f"{total_msgs / total_actions:.2f}" if total_actions else "0.00",
            None,
        ),
    ]

    val_w = max(len(val) for _, val, p in rows if p is not None)
    max_plain = max(len(val) for _, val, p in rows if p is None)
    right_w = max(val_w + 9, max_plain)
    val_w = right_w - 9

    lines = [
        f"Benchmark ({mode.title()} Agent, variant={variant}) over {episodes} episodes:"
    ]
    for label, val, p in rows:
        if p is None:
            lines.append(f"  {f'{label}:':<20}{val:>{right_w}}")
        else:
            lines.append(f"  {f'{label}:':<20}{val:>{val_w}} {p:>8}")
    return "\n".join(lines)


def run_benchmark(
    episodes: int = 500, mode: str = "single", variant: str = "none"
) -> None:
    print(format_benchmark(episodes, mode=mode, variant=variant))


def start_gui(seed: int, initial_variant: str = "none") -> None:
    import customtkinter as ctk

    from src.gui.app import WumpusWorldApp

    current_seed = seed
    current_mode = "single"
    current_variant = "none"
    agent_visuals = {
        agent_id: (prefix, color) for agent_id, _, _, prefix, color in MULTI_AGENT_SPECS
    }

    def create_simulation(sim_seed: int, mode: str = "single", variant: str = "none"):
        new_world, new_agents, new_percepts, new_bus = _initialize_simulation(
            seed=sim_seed, mode=mode, variant=variant
        )
        new_visited = {state.position for state in new_world.agents.values()}
        return new_world, new_agents, new_percepts, new_visited, new_bus

    world, agents, percepts, visited, bus = create_simulation(
        current_seed, current_mode, current_variant
    )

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
            total_agents = len(world.agents)
            alive_count = sum(
                1 for s in world.agents.values() if s.alive and not s.escaped
            )
            escaped_count = sum(1 for s in world.agents.values() if s.escaped)
            status += (
                f" | Active: {alive_count}/{total_agents} | Escaped: {escaped_count}"
            )
        if world.is_done():
            status += " (Finished)"
        return status

    def start_mode(mode: str, variant: str = "none"):
        nonlocal current_mode, current_variant, world, agents, percepts, visited, bus
        _validate_mode_and_variant(mode, variant)
        current_mode = mode
        current_variant = variant
        world, agents, percepts, visited, bus = create_simulation(
            current_seed, current_mode, current_variant
        )
        return get_board_state(), format_status()

    def step_simulation():
        nonlocal percepts
        if world.is_done():
            return None

        percepts, _ = _simulation_step(world, agents, bus)

        return get_board_state(), format_status(), world.is_done()

    def reset_simulation():
        nonlocal current_seed, world, agents, percepts, visited, bus
        current_seed = random.randint(0, 999_999)
        world, agents, percepts, visited, bus = create_simulation(
            current_seed, current_mode, current_variant
        )
        return get_board_state(), format_status()

    root = ctk.CTk()
    WumpusWorldApp(
        root,
        on_start_mode=start_mode,
        on_step=step_simulation,
        on_reset=reset_simulation,
        on_benchmark=format_benchmark,
        available_variants=IMPLEMENTED_VARIANTS,
        variant_labels=VARIANT_LABELS,
        initial_variant=initial_variant,
    )
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wumpus World Simulation")
    parser.add_argument(
        "--benchmark",
        type=int,
        default=None,
        help="Run N headless episodes",
    )
    parser.add_argument(
        "--mode",
        choices=("single", "multi"),
        default="single",
        help="Simulation mode for CLI or benchmark (default: single)",
    )
    parser.add_argument(
        "--variant",
        choices=VALID_VARIANTS,
        default="none",
        help="Multi-agent coordination variant (default: none for Variant A)",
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

    if args.benchmark is not None and args.benchmark <= 0:
        parser.error("--benchmark must be greater than zero")

    try:
        _validate_mode_and_variant(args.mode, args.variant)
    except (ValueError, NotImplementedError) as exc:
        parser.error(str(exc))

    seed = args.seed if args.seed is not None else random.randint(0, 999_999)

    if args.benchmark is not None:
        run_benchmark(args.benchmark, mode=args.mode, variant=args.variant)
    elif args.cli:
        res = run_episode(seed=seed, verbose=True, mode=args.mode, variant=args.variant)
        print("Result:", res)
    else:
        start_gui(seed=seed, initial_variant=args.variant)
