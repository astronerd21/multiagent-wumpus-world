"""Shared factories for deterministic world and agent tests."""

from typing import Dict, Optional, Callable, Iterable, Tuple

from src.agents.base_agent import BaseAgent
from src.agents.multi_agent import LogicalMultiAgent
from src.agents.single_agent import LogicalSingleAgent
from src.environment.models import Action, Direction, Percept
from src.environment.world import WumpusWorld

Cell = Tuple[int, int]


def make_world(
    width: int = 4,
    height: int = 4,
    pits: Iterable[Cell] = (),
    wumpuses: Iterable[Cell] = (),
    gold: Iterable[Cell] = (),
    agents: Iterable[str] = (),
    seed: int = 0,
    wumpus_hp: int = 1,
    allow_arrow_resupply: bool = False,
) -> WumpusWorld:
    """Epmty wolrd, hazards/gold placed by hand."""
    world = WumpusWorld(
        width=width,
        height=height,
        pit_prob=0.0,
        num_wumpuses=0,
        num_gold=0,
        seed=seed,
        wumpus_hp=wumpus_hp,
        allow_arrow_resupply=allow_arrow_resupply,
    )
    world.pits = set(pits)
    world.wumpuses = set(wumpuses)
    world._wumpus_health = {pos: world.wumpus_hp for pos in world.wumpuses}
    world.gold = set(gold)
    for agent_id in agents:
        world.register_agent(agent_id)
    return world


def make_agent(
    width: int = 4, height: int = 4, target_gold: int = 1, agent_id: str = "a1"
) -> LogicalSingleAgent:
    return LogicalSingleAgent(
        agent_id=agent_id,
        world_width=width,
        world_height=height,
        target_gold=target_gold,
    )


def make_multi_agent(
    direction: Direction = Direction.EAST,
    agent_id: str = "a1",
    width: int = 4,
    height: int = 4,
    target_gold: int = 1,
) -> LogicalMultiAgent:
    return LogicalMultiAgent(
        agent_id=agent_id,
        world_width=width,
        world_height=height,
        target_gold=target_gold,
        direction=direction,
    )


def observe(
    agent: LogicalSingleAgent,
    percept: Percept = Percept(),
    pos: Optional[Cell] = None,
    last_action: Optional[Action] = None,
) -> None:
    """Feed one percept to an agent as if it stood on `pos`."""
    if pos is not None:
        agent.pos = pos
    agent.last_action = last_action
    agent.perceive(percept)


def play(
    world: WumpusWorld,
    agents: Dict[str, BaseAgent],
    before_step: Optional[Callable[[WumpusWorld, Dict[str, BaseAgent]], None]] = None,
) -> WumpusWorld:
    """Run the same perceive/act/step loop as main.run_episode.

    `before_step` is called once per step, after the living agents perceived
    and before the world executes their actions.
    """
    percepts = {aid: world.get_percept(aid) for aid in agents}
    while not world.is_done():
        actions = {}
        for agent_id, agent in agents.items():
            state = world.agents[agent_id]
            if not state.alive or state.escaped:
                continue
            agent.perceive(percepts[agent_id])
            actions[agent_id] = agent.choose_action()
        if before_step is not None:
            before_step(world, agents)
        percepts = world.step(actions)
    return world
