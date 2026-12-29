from collections.abc import Iterable

from src.agents.single_agent import LogicalSingleAgent
from src.communication.message_bus import Message, MessageType
from src.environment.models import Action, Direction, Percept


class LogicalMultiAgent(LogicalSingleAgent):
    """
    Homogeneous multi-agent extension of LogicalSingleAgent with deterministic
    neighbor ordering and Variant B factual knowledge sharing.
    """

    _CCW = (Direction.EAST, Direction.NORTH, Direction.WEST, Direction.SOUTH)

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

        self._outbox: list[tuple[MessageType, dict]] = []
        self._reported_percepts: dict[tuple[int, int], tuple[bool, bool]] = {}
        self._stench_cleared_cells: set[tuple[int, int]] = set()
        self.team_visited: set[tuple[int, int]] = set()
        self.hazards: set[tuple[int, int]] = set()
        self.team_gold_positions: set[tuple[int, int]] = set()
        self._own_gold_positions: set[tuple[int, int]] = set()
        self.team_shot_observations: list[tuple[tuple[int, int], Direction, str]] = []

    @property
    def team_gold_count(self) -> int:
        untracked_own = max(0, self.gold_count - len(self._own_gold_positions))
        return len(self.team_gold_positions) + untracked_own

    def drain_outbox(self, step: int) -> list[Message]:
        """Emit queued delta updates as Messages and clear the outbox."""
        messages = [
            Message(
                sender_id=self.agent_id,
                msg_type=msg_type,
                payload=payload,
                step=step,
            )
            for msg_type, payload in self._outbox
        ]
        self._outbox.clear()
        return messages

    def _apply_killed_cell(self, cell: tuple[int, int]) -> None:
        self.no_wumpus.add(cell)
        for neighbor in self._get_neighbors(cell):
            self.stench_positions.discard(neighbor)

    def _queue_reobserve_path(self, ray_cells: Iterable[tuple[int, int]]) -> None:
        if (
            self.team_gold_count >= self.target_gold
            or self.action_queue
            or self._returning_for_arrow
        ):
            return
        ray_set = set(ray_cells)
        goals = {
            pos
            for pos in self.stench_positions
            if pos != self.pos and set(self._get_neighbors(pos)) & ray_set
        }
        if goals:
            path = self._find_path(self.pos, goals)
            if path and len(path) > 1:
                self.action_queue.extend(self._path_to_actions(path))

    def receive_messages(self, messages: Iterable[Message]) -> None:
        """Integrate factual messages received from teammates."""
        incoming = [msg for msg in messages if msg.sender_id != self.agent_id]
        if not incoming:
            return

        was_gold_complete = self.team_gold_count >= self.target_gold
        hazard_added = False
        reobserve_ray_cells: set[tuple[int, int]] = set()

        # Process chronologically; apply SHOT_RESULT before CELL_PERCEPT per step.
        messages_by_step: dict[int, list[Message]] = {}
        for msg in incoming:
            messages_by_step.setdefault(msg.step, []).append(msg)

        for step in sorted(messages_by_step):
            batch = messages_by_step[step]

            for msg in batch:
                if msg.msg_type == MessageType.AGENT_DEAD:
                    pos = msg.payload["pos"]
                    if pos not in self.hazards:
                        self.hazards.add(pos)
                        self.safe.discard(pos)
                        self.team_visited.discard(pos)
                        hazard_added = True

            for msg in batch:
                if msg.msg_type == MessageType.GOLD_PICKED:
                    self.team_gold_positions.add(msg.payload["pos"])

            for msg in batch:
                if msg.msg_type == MessageType.SHOT_RESULT:
                    shooter_pos = msg.payload["shooter_pos"]
                    direction = msg.payload["direction"]
                    result = msg.payload["result"]
                    killed_cell = msg.payload.get("killed_cell")
                    self.team_shot_observations.append((shooter_pos, direction, result))
                    ray = self._ray_from(shooter_pos, direction)
                    if result == "miss":
                        self.no_wumpus.update(ray)
                    elif result == "kill":
                        if killed_cell is not None:
                            self._apply_killed_cell(killed_cell)
                        else:
                            reobserve_ray_cells.update(ray)

            for msg in batch:
                if msg.msg_type == MessageType.CELL_PERCEPT:
                    self._integrate_cell_percept(
                        pos=msg.payload["pos"],
                        breeze=msg.payload["breeze"],
                        stench=msg.payload["stench"],
                    )

        self._recompute_beliefs()
        if (
            hazard_added
            or (not was_gold_complete and self.team_gold_count >= self.target_gold)
            or (self._returning_for_arrow and not self._has_attack_evidence())
        ):
            self.action_queue.clear()
            self._returning_for_arrow = False

        if reobserve_ray_cells:
            self._queue_reobserve_path(reobserve_ray_cells)

    def _integrate_cell_percept(
        self, pos: tuple[int, int], breeze: bool, stench: bool
    ) -> None:
        if pos not in self.hazards:
            self.team_visited.add(pos)
            self.no_pit.add(pos)
            self.no_wumpus.add(pos)

        neighbors = self._get_neighbors(pos)
        if breeze:
            self.breeze_positions.add(pos)
        else:
            self.breeze_positions.discard(pos)
            self.no_pit.update(neighbors)

        if stench:
            if pos not in self._stench_cleared_cells:
                self.stench_positions.add(pos)
        else:
            self._stench_cleared_cells.add(pos)
            self.stench_positions.discard(pos)
            self.no_wumpus.update(neighbors)

    def _recompute_beliefs(self) -> None:
        self.possible_pits = set()
        self.confirmed_pits = set()
        for pos in self.breeze_positions:
            unknown = set(self._get_neighbors(pos)) - self.no_pit
            self.possible_pits.update(unknown)
            if len(unknown) == 1:
                self.confirmed_pits.update(unknown)

        self.possible_wumpus = set()
        for pos in self.stench_positions:
            unknown = set(self._get_neighbors(pos)) - self.no_wumpus
            self.possible_wumpus.update(unknown)

        # Keep manually seeded safe cells and permanently exclude AGENT_DEAD hazards.
        self.safe = (self.safe | (self.no_pit & self.no_wumpus)) - self.hazards
        self._wounded_candidates.difference_update(self.no_wumpus)

    def perceive(self, percept: Percept) -> None:
        previous_pos = self.pos
        previous_action = self.last_action
        had_arrow = self.has_arrow
        shot_direction = self.direction
        saved_path = self.shot_path
        killed_cell: tuple[int, int] | None = None

        if previous_action == Action.SHOOT:
            self._resupply_blocked = False
            self._unavailable_resupply = None
            if had_arrow:
                candidates = self._shot_target_candidates()
                if percept.hit_wumpus and percept.scream:
                    result = "kill"
                    self._wounded_candidates = set()
                    if len(candidates) == 1:
                        killed_cell = next(iter(candidates))
                elif percept.hit_wumpus:
                    result = "hit"
                    self._wounded_candidates = candidates
                else:
                    result = "miss"
                    self._wounded_candidates = set()
                self.shot_observations.append(
                    (self.pos, shot_direction, percept.hit_wumpus, percept.scream)
                )
                self._outbox.append(
                    (
                        MessageType.SHOT_RESULT,
                        {
                            "shooter_pos": self.pos,
                            "direction": shot_direction,
                            "result": result,
                            "killed_cell": killed_cell,
                        },
                    )
                )

        # Skip inherited hit guessing; retain inherited miss handling.
        if previous_action == Action.SHOOT and (percept.hit_wumpus or not had_arrow):
            self.shot_path = []
        try:
            super().perceive(percept)
        finally:
            self.shot_path = saved_path

        if not percept.stench:
            self._stench_cleared_cells.add(self.pos)
        if killed_cell is not None:
            self._apply_killed_cell(killed_cell)
            if percept.stench:
                self.stench_positions.add(self.pos)
        self._recompute_beliefs()

        if previous_action == Action.GRAB and percept.grabbed_gold:
            self._own_gold_positions.add(self.pos)
            if self.pos not in self.team_gold_positions:
                self.team_gold_positions.add(self.pos)
                self._outbox.append((MessageType.GOLD_PICKED, {"pos": self.pos}))

        prev_reported = self._reported_percepts.get(self.pos)
        if prev_reported is None or prev_reported[1] != percept.stench:
            self._reported_percepts[self.pos] = (percept.breeze, percept.stench)
            self._outbox.append(
                (
                    MessageType.CELL_PERCEPT,
                    {
                        "pos": self.pos,
                        "breeze": percept.breeze,
                        "stench": percept.stench,
                    },
                )
            )

        if self._returning_for_arrow and not self._has_attack_evidence():
            self.action_queue.clear()
            self._returning_for_arrow = False

        if (
            previous_action == Action.SHOOT
            and had_arrow
            and percept.hit_wumpus
            and percept.scream
            and killed_cell is None
        ):
            self._queue_reobserve_path(saved_path)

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

    def _ray_from(
        self, start_pos: tuple[int, int], direction: Direction
    ) -> list[tuple[int, int]]:
        dx, dy = direction.value
        cx, cy = start_pos[0] + dx, start_pos[1] + dy
        cells = []
        while 0 <= cx < self.world_width and 0 <= cy < self.world_height:
            cells.append((cx, cy))
            cx += dx
            cy += dy
        return cells

    def _confirmed_wumpus_cells(self) -> set[tuple[int, int]]:
        confirmed: set[tuple[int, int]] = set()
        for pos in sorted(self.stench_positions):
            unknown = set(self._get_neighbors(pos)) - self.no_wumpus
            if len(unknown) == 1:
                confirmed.update(unknown)
        return confirmed

    def _shot_target_candidates(self) -> set[tuple[int, int]]:
        confirmed = self._confirmed_wumpus_cells()
        candidates = set()
        for cell in self.shot_path:
            if cell not in self.no_wumpus:
                candidates.add(cell)
            if cell in confirmed:
                break
        return candidates

    def _has_attack_evidence(self) -> bool:
        return bool(self._wounded_candidates) or bool(self._confirmed_wumpus_cells())

    def _find_path(
        self, start: tuple[int, int], goals: set[tuple[int, int]]
    ) -> list[tuple[int, int]] | None:
        safe_goals = goals - self.hazards
        if not safe_goals:
            return None
        saved_safe = self.safe
        self.safe = self.safe - self.hazards
        try:
            return super()._find_path(start, safe_goals)
        finally:
            self.safe = saved_safe

    def _direction_towards(
        self, src: tuple[int, int], dst: tuple[int, int]
    ) -> Direction:
        dx, dy = dst[0] - src[0], dst[1] - src[1]
        if dx > 0:
            return Direction.EAST
        if dx < 0:
            return Direction.WEST
        if dy > 0:
            return Direction.NORTH
        return Direction.SOUTH

    def _turn_actions(self, target_dir: Direction) -> list[Action]:
        diff = (self._CCW.index(target_dir) - self._CCW.index(self.direction)) % 4
        if diff == 1:
            return [Action.TURN_LEFT]
        if diff == 3:
            return [Action.TURN_RIGHT]
        if diff == 2:
            return [Action.TURN_LEFT, Action.TURN_LEFT]
        return []

    def _queue_and_pop(self, actions: list[Action]) -> Action:
        self.action_queue.extend(actions)
        action = self.action_queue.popleft()
        self.last_action = action
        return action

    def _explore_targets(self) -> set[tuple[int, int]]:
        return self.safe - self.visited - self.team_visited - self.hazards - {self.pos}

    def _choose_shooting_action(self) -> Action | None:
        if not self.has_arrow:
            return None
        targets = sorted(self._confirmed_wumpus_cells())
        if not targets:
            return None

        safe_cells = self.safe - self.hazards
        best_plan: tuple[int, tuple[int, int], list[tuple[int, int]]] | None = None
        for target in targets:
            tx, ty = target
            firing_positions = {
                cell for cell in safe_cells if cell[0] == tx or cell[1] == ty
            }
            path = self._find_path(self.pos, firing_positions)
            if path is None:
                continue
            plan = (len(path), target, path)
            if best_plan is None or plan[0] < best_plan[0]:
                best_plan = plan

        if best_plan is None:
            return None
        _, target, path = best_plan
        if len(path) > 1:
            return self._queue_and_pop(self._path_to_actions(path))

        turns = self._turn_actions(self._direction_towards(self.pos, target))
        if turns:
            return self._queue_and_pop(turns)

        self.shot_path = self._ray_from(self.pos, self.direction)
        self.last_action = Action.SHOOT
        return Action.SHOOT

    def _estimate_danger(self, cell: tuple[int, int]) -> float:
        if cell not in self.no_wumpus or cell in self.confirmed_pits:
            return 1.0
        if cell in self.no_pit:
            return 0.0

        seen_sets: set[frozenset[tuple[int, int]]] = set()
        risk = 0.0
        had_breeze = False
        for pos in self.breeze_positions:
            unknown = frozenset(set(self._get_neighbors(pos)) - self.no_pit)
            if cell not in unknown:
                continue
            had_breeze = True
            if unknown & self.confirmed_pits or unknown in seen_sets:
                continue
            seen_sets.add(unknown)
            risk += 1.0 / len(unknown)

        if not had_breeze:
            return 1.0
        return min(1.0, risk)

    def _risk_move_path(self) -> list[tuple[int, int]] | None:
        if self.gold_count > 0:
            return None

        confirmed_wumpus = self._confirmed_wumpus_cells()
        frontier_sources = self.visited | self.team_visited
        safe_launch_cells = (frontier_sources & self.safe) - self.hazards
        if not safe_launch_cells:
            return None

        excluded = (
            self.safe
            | frontier_sources
            | self.confirmed_pits
            | confirmed_wumpus
            | self.hazards
        )
        candidates: list[tuple[float, int, int, list[tuple[int, int]]]] = []
        seen_targets: set[tuple[int, int]] = set()
        order_idx = 0

        for src in sorted(safe_launch_cells):
            for cand in self._get_neighbors(src):
                if (
                    cand in excluded
                    or cand not in self.no_wumpus
                    or cand in seen_targets
                ):
                    continue
                seen_targets.add(cand)
                danger = self._estimate_danger(cand)
                if danger > 0.5:
                    continue
                adj_launches = set(self._get_neighbors(cand)) & safe_launch_cells
                path = self._find_path(self.pos, adj_launches)
                if path is None:
                    continue
                candidates.append((danger, len(path), order_idx, path + [cand]))
                order_idx += 1

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        return candidates[0][3]

    def _retreat_or_wait(self) -> Action:
        if self.pos == (0, 0):
            self.last_action = Action.CLIMB
            return Action.CLIMB
        path = self._find_path(self.pos, {(0, 0)})
        if path and len(path) > 1:
            return self._queue_and_pop(self._path_to_actions(path))
        self.last_action = Action.NO_OP
        return Action.NO_OP

    def choose_action(self) -> Action:
        if self.last_percept.glitter and self.team_gold_count < self.target_gold:
            self.action_queue.clear()
            self._returning_for_arrow = False
            self.last_action = Action.GRAB
            return Action.GRAB

        if self.action_queue:
            action = self.action_queue.popleft()
            self.last_action = action
            return action

        if self.team_gold_count >= self.target_gold:
            self._returning_for_arrow = False
            return self._retreat_or_wait()

        if (
            self.allow_arrow_resupply
            and not self.has_arrow
            and self._has_attack_evidence()
        ):
            path = None
            plan_state = (self.pos, frozenset(self.safe - self.hazards))
            if not self._resupply_blocked and plan_state != self._unavailable_resupply:
                if self.pos == (0, 0):
                    # Resupply requires leaving and re-entering (0, 0).
                    neighbor = next(
                        (
                            cell
                            for cell in self._get_neighbors(self.pos)
                            if cell in (self.safe - self.hazards)
                        ),
                        None,
                    )
                    if neighbor is not None:
                        path = [self.pos, neighbor, self.pos]
                else:
                    path = self._find_path(self.pos, {(0, 0)})
            if path:
                self._returning_for_arrow = True
                return self._queue_and_pop(self._path_to_actions(path))
            self._unavailable_resupply = plan_state
            # Do not enter risk moves just to reload.
            explore_path = self._find_path(self.pos, self._explore_targets())
            if explore_path and len(explore_path) > 1:
                return self._queue_and_pop(self._path_to_actions(explore_path))
            if self.pos == (0, 0):
                self.last_action = Action.CLIMB
                return Action.CLIMB
            self.last_action = Action.NO_OP
            return Action.NO_OP

        explore_path = self._find_path(self.pos, self._explore_targets())
        if explore_path and len(explore_path) > 1:
            return self._queue_and_pop(self._path_to_actions(explore_path))

        shoot_action = self._choose_shooting_action()
        if shoot_action is not None:
            return shoot_action

        risk_path = self._risk_move_path()
        if risk_path and len(risk_path) > 1:
            return self._queue_and_pop(self._path_to_actions(risk_path))

        return self._retreat_or_wait()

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
