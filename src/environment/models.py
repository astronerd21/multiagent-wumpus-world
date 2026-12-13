from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Tuple, Optional, List


class Direction(Enum):
    NORTH = (0, 1)
    EAST = (1, 0)
    SOUTH = (0, -1)
    WEST = (-1, 0)

    def turn_left(self) -> "Direction":
        order = [Direction.NORTH, Direction.WEST, Direction.SOUTH, Direction.EAST]
        return order[(order.index(self) + 1) % 4]

    def turn_right(self) -> "Direction":
        order = [Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.WEST]
        return order[(order.index(self) + 1) % 4]


class Action(Enum):
    MOVE_FORWARD = auto()
    TURN_LEFT = auto()
    TURN_RIGHT = auto()
    GRAB = auto()
    SHOOT = auto()
    CLIMB = auto()
    NO_OP = auto()


@dataclass(frozen=True)
class Percept:
    stench: bool = False
    breeze: bool = False
    glitter: bool = False
    bump: bool = False
    scream: bool = False
    grabbed_gold: bool = False
    hit_wumpus: bool = False


@dataclass
class AgentState:
    agent_id: str
    position: Tuple[int, int] = (0, 0)
    direction: Direction = Direction.EAST
    alive: bool = True
    has_gold: bool = False
    has_arrow: bool = True
    escaped: bool = False
    score: int = 0
    gold_count: int = 0
