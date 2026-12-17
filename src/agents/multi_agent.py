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
        profile: Direction | None = None,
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

        self.profile = direction if profile is None else profile

    def _neighbor_order(self, x: int, y: int) -> tuple[Direction, ...]:
        """Expansion order for cell (x, y); depends only on the fixed profile."""
        east, north = Direction.EAST, Direction.NORTH
        west, south = Direction.WEST, Direction.SOUTH

        if self.profile == east:
            return (east, north, west, south)
        if self.profile == north:
            return (north, east, south, west)
        if self.profile == west:
            return (north, east, south, west) if x > y else (east, north, south, west)
        return (east, north, west, south) if y > x else (north, east, west, south)

    def _get_neighbors(self, pos: tuple[int, int]) -> list[tuple[int, int]]:
        x, y = pos
        candidates = [
            (x + d.value[0], y + d.value[1]) for d in self._neighbor_order(x, y)
        ]
        return [
            (nx, ny)
            for nx, ny in candidates
            if 0 <= nx < self.world_width and 0 <= ny < self.world_height
        ]
