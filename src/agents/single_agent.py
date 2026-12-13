from collections import deque
from typing import Set, Tuple, List, Optional
from src.agents.base_agent import BaseAgent
from src.environment.models import Action, Percept, Direction


class LogicalSingleAgent(BaseAgent):
    """
    Baseline single agent using propositional belief-state inference
    and BFS pathfinding over verified safe cells.
    """

    def __init__(
        self, agent_id: str, world_width: int, world_height: int, target_gold: int
    ):
        super().__init__(agent_id, world_width, world_height)
        self.pos: Tuple[int, int] = (0, 0)
        self.direction: Direction = Direction.EAST
        self.has_gold: bool = False
        self.gold_count = 0
        self.target_gold = target_gold
        self.has_arrow: bool = True

        self.visited: Set[Tuple[int, int]] = {(0, 0)}
        self.safe: Set[Tuple[int, int]] = {(0, 0)}
        self.possible_pits: Set[Tuple[int, int]] = set()
        self.breeze_positions: Set[Tuple[int, int]] = set()
        self.confirmed_pits: Set[Tuple[int, int]] = set()
        self.possible_wumpus: Set[Tuple[int, int]] = set()
        self.stench_positions: Set[Tuple[int, int]] = set()
        self.shot_path: List[Tuple[int, int]] = []
        self.no_pit: Set[Tuple[int, int]] = {(0, 0)}
        self.no_wumpus: Set[Tuple[int, int]] = {(0, 0)}

        self.last_percept: Percept = Percept()
        self.last_action: Optional[Action] = None
        self.action_queue: deque[Action] = deque()

    def _get_neighbors(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        x, y = pos
        return [
            (nx, ny)
            for nx, ny in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
            if 0 <= nx < self.world_width and 0 <= ny < self.world_height
        ]

    def _update_internal_state_from_last_action(self, percept: Percept) -> None:
        if self.last_action == Action.TURN_LEFT:
            self.direction = self.direction.turn_left()
        elif self.last_action == Action.TURN_RIGHT:
            self.direction = self.direction.turn_right()
        elif self.last_action == Action.MOVE_FORWARD and not percept.bump:
            dx, dy = self.direction.value
            self.pos = (self.pos[0] + dx, self.pos[1] + dy)
        elif self.last_action == Action.GRAB and percept.grabbed_gold:
            self.has_gold = True
            self.gold_count += 1
        elif self.last_action == Action.SHOOT:
            self.has_arrow = False

    def perceive(self, percept: Percept) -> None:
        self._update_internal_state_from_last_action(percept)
        self.last_percept = percept

        self.visited.add(self.pos)
        self.safe.add(self.pos)
        self.no_pit.add(self.pos)
        self.possible_pits.discard(self.pos)
        self.no_wumpus.add(self.pos)

        neighbors = self._get_neighbors(self.pos)

        # Breeze inference
        if not percept.breeze:
            for n in neighbors:
                self.no_pit.add(n)
                self.possible_pits.discard(n)
        else:
            self.breeze_positions.add(self.pos)
            for n in neighbors:
                if n not in self.no_pit:
                    self.possible_pits.add(n)
        for pos in self.breeze_positions:
            candidates = set(self._get_neighbors(pos)) - self.no_pit
            if len(candidates) == 1:
                self.confirmed_pits.update(candidates)

        # Evaluate arrow hit or miss along the ordered shot_path
        killed_cell: Optional[Tuple[int, int]] = None
        if self.last_action == Action.SHOOT:
            if percept.hit_wumpus:
                if percept.scream:
                    all_stench_neighbors = {
                        n for s in self.stench_positions for n in self._get_neighbors(s)
                    }
                    for cell in self.shot_path:
                        if cell not in self.no_wumpus and cell in all_stench_neighbors:
                            self.no_wumpus.add(cell)
                            self.possible_wumpus.discard(cell)
                            killed_cell = cell
                            break
                # If hit_wumpus is True without scream, the Wumpus survived (>1 HP):
                # keep shot_path out of no_wumpus and retain stench_positions.
            else:
                for cell in self.shot_path:  # Miss (this agent's arrow did not hit)
                    self.no_wumpus.add(cell)
                    self.possible_wumpus.discard(cell)

        # After a lethal hit, clear old stench records around the killed Wumpus
        if percept.hit_wumpus and percept.scream and killed_cell is not None:
            for adj in self._get_neighbors(killed_cell):
                self.stench_positions.discard(adj)

        # Stench inference
        if not percept.stench:
            self.stench_positions.discard(self.pos)
            for n in neighbors:
                self.no_wumpus.add(n)
                self.possible_wumpus.discard(n)
        else:
            self.stench_positions.add(self.pos)
            for n in neighbors:
                if n not in self.no_wumpus:
                    self.possible_wumpus.add(n)

        # Update confirmed safe cells
        for cell in list(self.no_pit):
            if cell in self.no_wumpus:
                self.safe.add(cell)

    def _find_path(
        self, start: Tuple[int, int], goals: Set[Tuple[int, int]]
    ) -> Optional[List[Tuple[int, int]]]:
        if start in goals:
            return [start]
        queue = deque([[start]])
        seen = {start}
        while queue:
            path = queue.popleft()
            curr = path[-1]
            for n in self._get_neighbors(curr):
                if n in seen or n not in self.safe:
                    continue
                new_path = path + [n]
                if n in goals:
                    return new_path
                seen.add(n)
                queue.append(new_path)
        return None

    def _path_to_actions(self, path: List[Tuple[int, int]]) -> List[Action]:
        actions: List[Action] = []
        curr_pos = self.pos
        curr_dir = self.direction

        for next_pos in path[1:]:
            dx = next_pos[0] - curr_pos[0]
            dy = next_pos[1] - curr_pos[1]
            target_dir = Direction((dx, dy))

            while curr_dir != target_dir:
                if curr_dir.turn_left() == target_dir:
                    actions.append(Action.TURN_LEFT)
                    curr_dir = curr_dir.turn_left()
                else:
                    actions.append(Action.TURN_RIGHT)
                    curr_dir = curr_dir.turn_right()

            actions.append(Action.MOVE_FORWARD)
            curr_pos = next_pos

        return actions

    def choose_action(self) -> Action:
        # 1. Grab gold immediately if perceived
        if self.last_percept.glitter:
            self.action_queue.clear()
            self.last_action = Action.GRAB
            return Action.GRAB

        # 2. Return after collecting the target amount of gold
        if self.gold_count >= self.target_gold:
            if self.pos == (0, 0):
                self.last_action = Action.CLIMB
                return Action.CLIMB
            if not self.action_queue:
                path = self._find_path(self.pos, {(0, 0)})
                if path:
                    self.action_queue.extend(self._path_to_actions(path))

        # 3. Execute planned moves
        if self.action_queue:
            action = self.action_queue.popleft()
            self.last_action = action
            return action

        # 4. Explore unvisited safe cells
        unvisited_safe = self.safe - self.visited
        if unvisited_safe:
            path = self._find_path(self.pos, unvisited_safe)
            if path:
                self.action_queue.extend(self._path_to_actions(path))
                action = self.action_queue.popleft()
                self.last_action = action
                return action

        # 5. If stuck and wumpus location is narrowed down, move to a firing position before shooting.
        if self.has_arrow:
            best_choice: Optional[
                Tuple[int, Tuple[int, int], List[Tuple[int, int]]]
            ] = None
            for pos in sorted(self.stench_positions):
                candidates = set(self._get_neighbors(pos)) - self.no_wumpus
                if len(candidates) != 1:
                    continue
                candidate_target = next(iter(candidates))
                firing_positions = {
                    cell
                    for cell in self.safe
                    if cell != candidate_target
                    and (
                        cell[0] == candidate_target[0] or cell[1] == candidate_target[1]
                    )
                }
                path = self._find_path(self.pos, firing_positions)
                if path is not None:
                    choice = (len(path), candidate_target, path)
                    if best_choice is None or choice[0] < best_choice[0]:
                        best_choice = choice

            if best_choice is not None:
                _, target, firing_path = best_choice
                if len(firing_path) > 1:
                    self.action_queue.extend(self._path_to_actions(firing_path))
                    action = self.action_queue.popleft()
                    self.last_action = action
                    return action

                dx = (
                    0
                    if target[0] == self.pos[0]
                    else (1 if target[0] > self.pos[0] else -1)
                )
                dy = (
                    0
                    if target[1] == self.pos[1]
                    else (1 if target[1] > self.pos[1] else -1)
                )
                target_dir = Direction((dx, dy))
                if self.direction == target_dir:  # Record the arrow's path
                    self.shot_path.clear()
                    x = self.pos[0] + dx
                    y = self.pos[1] + dy
                    while 0 <= x < self.world_width and 0 <= y < self.world_height:
                        self.shot_path.append((x, y))
                        x += dx
                        y += dy
                    self.last_action = Action.SHOOT
                    return Action.SHOOT

                action = (
                    Action.TURN_LEFT
                    if self.direction.turn_left() == target_dir
                    else Action.TURN_RIGHT
                )
                self.last_action = action
                return action

        # 6. Controlled risk fallback before retreating to (0, 0)
        if self.gold_count == 0:  # No risky moves after collecting any gold
            risk_candidates = {}
            for pos in sorted(self.visited):
                if pos not in self.safe:
                    continue

                # Find a safe path to the visited cell
                path = self._find_path(self.pos, {pos})
                if path:
                    for cell in self._get_neighbors(pos):
                        if (
                            cell not in self.visited
                            and cell not in self.confirmed_pits
                            and cell in self.no_wumpus
                        ):

                            candidate_path = path + [cell]

                            if cell not in risk_candidates:
                                risk_candidates[cell] = candidate_path
                            elif len(candidate_path) < len(
                                risk_candidates[cell]
                            ):  # Keep the shorter path (optional)
                                risk_candidates[cell] = candidate_path

            if risk_candidates:  # Calculate pit risk scores for each candidate
                danger = {}
                for cell in risk_candidates:
                    danger[cell] = 0.0
                    counted_candidates = []

                    for pos in self.breeze_positions:
                        candidates = set(self._get_neighbors(pos)) - self.no_pit

                        if cell in candidates and not candidates & self.confirmed_pits:
                            if (
                                candidates not in counted_candidates
                            ):  # Avoid counting the same candidate set twice
                                counted_candidates.append(candidates)
                                danger[cell] += 1.0 / len(candidates)

                best_cell = None
                for cell in risk_candidates:
                    if danger[cell] > 0.5:
                        continue

                    if best_cell is None or danger[cell] < danger[best_cell]:
                        best_cell = cell
                    elif (
                        danger[cell] == danger[best_cell]
                    ):  # prefer the shorter path if danger scores are equal(optional)
                        if len(risk_candidates[cell]) < len(risk_candidates[best_cell]):
                            best_cell = cell

                if best_cell is not None:
                    actions = self._path_to_actions(risk_candidates[best_cell])
                    self.action_queue.extend(actions)
                    action = self.action_queue.popleft()
                    self.last_action = action
                    return action

        if self.pos == (0, 0):
            self.last_action = Action.CLIMB
            return Action.CLIMB

        path_home = self._find_path(self.pos, {(0, 0)})
        if path_home:
            self.action_queue.extend(self._path_to_actions(path_home))
            action = self.action_queue.popleft()
            self.last_action = action
            return action

        self.last_action = Action.NO_OP
        return Action.NO_OP
