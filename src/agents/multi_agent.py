from src.agents.single_agent import LogicalSingleAgent
from src.environment.models import Action, Direction, Percept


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
        allow_arrow_resupply: bool = False,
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
        self.allow_arrow_resupply = allow_arrow_resupply
        self.shot_observations: list[tuple[tuple[int, int], Direction, bool, bool]] = []
        self._wounded_candidates: set[tuple[int, int]] = set()
        self._returning_for_arrow = False
        self._resupply_blocked = False
        self._unavailable_resupply = None

    def perceive(self, percept: Percept) -> None:
        previous_pos = self.pos
        previous_action = self.last_action
        if previous_action == Action.SHOOT:
            self._resupply_blocked = False
            self._unavailable_resupply = None
            self.shot_observations.append(
                (self.pos, self.direction, percept.hit_wumpus, percept.scream)
            )
            self._wounded_candidates = (
                self._shot_target_candidates()
                if percept.hit_wumpus and not percept.scream
                else set()
            )

        # A scream does not identify which unknown cell on the ray was hit.
        # Retain the inherited miss handling, which safely clears the whole ray.
        saved_path = self.shot_path
        if previous_action == Action.SHOOT and percept.hit_wumpus:
            self.shot_path = []
        try:
            super().perceive(percept)
        finally:
            self.shot_path = saved_path

        # A shot only proves that some cell on its ray contained the target.
        # Negative observations can eliminate candidates, but one clear cell
        # cannot rule out the rest of the ray.
        self._wounded_candidates.difference_update(self.no_wumpus)
        if self._returning_for_arrow and not self._has_attack_evidence():
            self.action_queue.clear()
            self._returning_for_arrow = False

        if previous_action == Action.SHOOT and percept.hit_wumpus and percept.scream:
            # Re-observe an old stench from a safe cell instead of guessing
            # which cell the arrow hit. A fresh percept can clear the area.
            goals = {
                pos
                for pos in self.stench_positions
                if pos != self.pos and set(self._get_neighbors(pos)) & set(saved_path)
            }
            if goals and not self.action_queue:
                path = self._find_path(self.pos, goals)
                if path:
                    self.action_queue.extend(self._path_to_actions(path))

        if previous_action == Action.MOVE_FORWARD:
            if percept.bump and self._returning_for_arrow:
                self.action_queue.clear()
                self._returning_for_arrow = False
                self._resupply_blocked = True
            elif (
                self.allow_arrow_resupply
                and not percept.bump
                and previous_pos != (0, 0)
                and self.pos == (0, 0)
            ):
                self.has_arrow = True
                self._returning_for_arrow = False
                self._resupply_blocked = False

    def _shot_target_candidates(self) -> set[tuple[int, int]]:
        """Use only the last, pre-shot local percept to bound the ray."""
        confirmed = set()
        if self.last_percept.stench:
            neighbors = set(self._get_neighbors(self.pos)) - self.no_wumpus
            if len(neighbors) == 1:
                confirmed = neighbors

        candidates = set()
        for cell in self.shot_path:
            if cell not in self.no_wumpus:
                candidates.add(cell)
            if cell in confirmed:
                # The arrow cannot pass a Wumpus known to be on this ray.
                break
        return candidates

    def _has_attack_evidence(self) -> bool:
        return bool(self._wounded_candidates) or any(
            len(set(self._get_neighbors(pos)) - self.no_wumpus) == 1
            for pos in self.stench_positions
        )

    def choose_action(self) -> Action:
        # Gold and already queued actions keep their existing priority.
        if self.last_percept.glitter:
            self._returning_for_arrow = False
            return super().choose_action()
        if self.action_queue:
            return super().choose_action()

        if (
            self.allow_arrow_resupply
            and not self.has_arrow
            and self.gold_count < self.target_gold
            and self._has_attack_evidence()
        ):
            path = None
            plan_state = (self.pos, frozenset(self.safe))
            if not self._resupply_blocked and plan_state != self._unavailable_resupply:
                if self.pos == (0, 0):
                    # Resupply requires actually leaving and re-entering home.
                    neighbor = next(
                        (
                            cell
                            for cell in self._get_neighbors(self.pos)
                            if cell in self.safe
                        ),
                        None,
                    )
                    if neighbor is not None:
                        path = [self.pos, neighbor, self.pos]
                else:
                    path = self._find_path(self.pos, {(0, 0)})
            if path:
                self.action_queue.extend(self._path_to_actions(path))
                self._returning_for_arrow = True
                action = self.action_queue.popleft()
                self.last_action = action
                return action
            self._unavailable_resupply = plan_state
            # Continue with useful safe exploration, then retreat if possible.
            # Do not enter the inherited controlled-risk fallback just to reload.
            path = self._find_path(self.pos, self.safe - self.visited - {self.pos})
            if path and len(path) > 1:
                self.action_queue.extend(self._path_to_actions(path))
                action = self.action_queue.popleft()
                self.last_action = action
                return action
            if self.pos == (0, 0):
                self.last_action = Action.CLIMB
                return Action.CLIMB
            self.last_action = Action.NO_OP
            return Action.NO_OP

        return super().choose_action()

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
