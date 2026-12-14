from src.agents.single_agent import LogicalSingleAgent
from src.environment.models import Direction


class LogicalMultiAgent(LogicalSingleAgent):
    """
    Homogeneous multi-agent extension of LogicalSingleAgent.
    Uses distinct initial orientations and deterministic neighbor ordering
    to diversify BFS exploration paths without altering single-agent logic.
    """

    def __init__(
        self,
        agent_id: str,
        world_width: int,
        world_height: int,
        target_gold: int,
        start_pos: tuple[int, int] = (0, 0),
        direction: Direction = Direction.EAST,
    ):
        super().__init__(
            agent_id=agent_id,
            world_width=world_width,
            world_height=world_height,
            target_gold=target_gold,
        )
        self.pos = start_pos
        self.direction = direction

        self.visited = {start_pos}
        self.safe = {start_pos}
        self.no_pit = {start_pos}
        self.no_wumpus = {start_pos}

        direction_offsets = {
            Direction.EAST: 0,
            Direction.NORTH: 1,
            Direction.WEST: 2,
            Direction.SOUTH: 3,
        }
        self._neighbor_offset = direction_offsets.get(
            direction, sum(ord(c) for c in agent_id) % 4
        )

    def _get_neighbors(self, pos: tuple[int, int]) -> list[tuple[int, int]]:
        x, y = pos
        base_candidates = [(x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)]
        rotated = (
            base_candidates[self._neighbor_offset :]
            + base_candidates[: self._neighbor_offset]
        )
        return [
            (nx, ny)
            for nx, ny in rotated
            if 0 <= nx < self.world_width and 0 <= ny < self.world_height
        ]
