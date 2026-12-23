import random
from typing import Dict, List, Tuple, Set, Optional
from src.environment.models import Direction, Action, Percept, AgentState


class WumpusWorld:
    """
    Environment managing the objective state of the Wumpus World.
    Supports multiple agents natively from the start.
    Coordinate system: (x, y) where (0, 0) is bottom-left.
    """

    def __init__(
        self,
        width: int = 4,
        height: int = 4,
        pit_prob: float = 0.2,
        num_wumpuses: int = 1,
        num_gold: int = 1,
        seed: Optional[int] = None,
        wumpus_hp: int = 1,
        allow_arrow_resupply: bool = False,
    ):
        if width <= 0:
            raise ValueError(f"width must be greater than 0, got {width}")
        if height <= 0:
            raise ValueError(f"height must be greater than 0, got {height}")
        if not (0 <= pit_prob <= 1):
            raise ValueError(f"pit_prob must be between 0 and 1, got {pit_prob}")
        if num_wumpuses < 0:
            raise ValueError(f"num_wumpuses must be non-negative, got {num_wumpuses}")
        if num_gold < 0:
            raise ValueError(f"num_gold must be non-negative, got {num_gold}")
        if wumpus_hp < 1:
            raise ValueError(f"wumpus_hp must be at least 1, got {wumpus_hp}")

        self.width = width
        self.height = height
        self.num_gold = num_gold
        self.wumpus_hp = wumpus_hp
        self.allow_arrow_resupply = allow_arrow_resupply
        self.rng = random.Random(seed)

        self.pits: Set[Tuple[int, int]] = set()
        self.wumpuses: Set[Tuple[int, int]] = set()
        self.gold: Set[Tuple[int, int]] = set()
        self.agents: Dict[str, AgentState] = {}

        self.step_count = 0
        self.max_steps = width * height * 10
        self._generate_world(pit_prob, num_wumpuses, num_gold)
        self._wumpus_health = {pos: self.wumpus_hp for pos in self.wumpuses}

    def _generate_world(
        self, pit_prob: float, num_wumpuses: int, num_gold: int
    ) -> None:
        all_cells = [
            (x, y)
            for x in range(self.width)
            for y in range(self.height)
            if (x, y) != (0, 0)
        ]

        # Place pits
        for cell in all_cells:
            if self.rng.random() < pit_prob:
                self.pits.add(cell)

        # Place wumpuses on non-pit cells
        available_for_wumpus = [c for c in all_cells if c not in self.pits]
        for cell in self.rng.sample(
            available_for_wumpus, min(num_wumpuses, len(available_for_wumpus))
        ):
            self.wumpuses.add(cell)

        # Place gold on non-pit cells and non-wumpus cells
        available_for_gold = [
            c for c in all_cells if c not in self.pits and c not in self.wumpuses
        ]
        for cell in self.rng.sample(
            available_for_gold, min(num_gold, len(available_for_gold))
        ):
            self.gold.add(cell)

    def register_agent(
        self,
        agent_id: str,
        start_pos: Tuple[int, int] = (0, 0),
        direction: Direction = Direction.EAST,
    ) -> None:
        if agent_id in self.agents:
            raise ValueError(f"Agent ID '{agent_id}' is already registered.")
        if start_pos != (0, 0):
            raise ValueError(f"Agents must start at (0, 0), got {start_pos}.")

        self.agents[agent_id] = AgentState(
            agent_id=agent_id, position=start_pos, direction=direction
        )

    def get_neighbors(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        x, y = pos
        candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return [
            (nx, ny)
            for nx, ny in candidates
            if 0 <= nx < self.width and 0 <= ny < self.height
        ]

    def get_percept(
        self,
        agent_id: str,
        bump: bool = False,
        grabbed_gold: bool = False,
        hit_wumpus: bool = False,
        scream: bool = False,
    ) -> Percept:
        state = self.agents[agent_id]
        if not state.alive or state.escaped:
            return Percept()

        neighbors = self.get_neighbors(state.position)
        stench = any(n in self.wumpuses for n in neighbors) or (
            state.position in self.wumpuses
        )
        breeze = any(n in self.pits for n in neighbors)
        glitter = state.position in self.gold

        return Percept(
            stench=stench,
            breeze=breeze,
            glitter=glitter,
            bump=bump,
            scream=scream,
            grabbed_gold=grabbed_gold,
            hit_wumpus=hit_wumpus,
        )

    def step(self, actions: Dict[str, Action]) -> Dict[str, Percept]:
        """Executes one synchronous step in 4 deterministic phases."""
        self.step_count += 1
        bumps: Dict[str, bool] = {aid: False for aid in self.agents}
        grabbed: Dict[str, bool] = {aid: False for aid in self.agents}
        hits: Dict[str, bool] = {aid: False for aid in self.agents}
        screams: Dict[str, bool] = {aid: False for aid in self.agents}

        active_actions: List[Tuple[str, AgentState, Action]] = []
        for agent_id, action in sorted(actions.items()):
            state = self.agents.get(agent_id)
            if not state or not state.alive or state.escaped or action == Action.NO_OP:
                continue
            state.score -= 1  # Standard action cost
            active_actions.append((agent_id, state, action))

        # Phase 1: Turns
        for _, state, action in active_actions:
            if action == Action.TURN_LEFT:
                state.direction = state.direction.turn_left()
            elif action == Action.TURN_RIGHT:
                state.direction = state.direction.turn_right()

        # Phase 2: Shots
        shot_targets: Dict[Tuple[int, int], List[str]] = {}
        for agent_id, state, action in active_actions:
            if action == Action.SHOOT and state.has_arrow:
                state.has_arrow = False
                state.score -= 10
                target = self._resolve_arrow(state.position, state.direction)
                if target is not None:
                    hits[agent_id] = True
                    shot_targets.setdefault(target, []).append(agent_id)

        for target, shooters in shot_targets.items():
            health = self._wumpus_health.get(target, self.wumpus_hp) - len(shooters)
            if health <= 0:
                self.wumpuses.remove(target)
                self._wumpus_health.pop(target, None)
                for agent_id in shooters:
                    screams[agent_id] = True
            else:
                self._wumpus_health[target] = health

        # Phase 3: Movements
        for agent_id, state, action in active_actions:
            if action == Action.MOVE_FORWARD:
                dx, dy = state.direction.value
                nx, ny = state.position[0] + dx, state.position[1] + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    state.position = (nx, ny)
                    if state.position == (0, 0) and self.allow_arrow_resupply:
                        state.has_arrow = True
                    if state.position in self.pits or state.position in self.wumpuses:
                        state.alive = False
                        state.score -= 1000
                else:
                    bumps[agent_id] = True

        # Phase 4: Interactions (GRAB & CLIMB)
        gold_claimants: Dict[Tuple[int, int], List[str]] = {}
        for agent_id, state, action in active_actions:
            if action == Action.GRAB and state.position in self.gold:
                gold_claimants.setdefault(state.position, []).append(agent_id)
            elif action == Action.CLIMB and state.position == (0, 0):
                state.escaped = True
                if state.has_gold:
                    state.score += 1000 * state.gold_count

        for gold_pos, claimants in gold_claimants.items():
            winner_id = self.rng.choice(sorted(claimants))
            self.gold.remove(gold_pos)
            winner_state = self.agents[winner_id]
            winner_state.has_gold = True
            winner_state.gold_count += 1
            grabbed[winner_id] = True

        return {
            agent_id: self.get_percept(
                agent_id,
                bump=bumps[agent_id],
                grabbed_gold=grabbed[agent_id],
                hit_wumpus=hits[agent_id],
                scream=screams[agent_id],
            )
            for agent_id in self.agents
        }

    def _resolve_arrow(
        self, start_pos: Tuple[int, int], direction: Direction
    ) -> Optional[Tuple[int, int]]:
        """Find the first living Wumpus on the ray without changing the world."""
        dx, dy = direction.value
        cx, cy = start_pos[0] + dx, start_pos[1] + dy
        while 0 <= cx < self.width and 0 <= cy < self.height:
            if (cx, cy) in self.wumpuses:
                return (cx, cy)
            cx += dx
            cy += dy
        return None

    def is_done(self) -> bool:
        if self.step_count >= self.max_steps:
            return True
        return all(not a.alive or a.escaped for a in self.agents.values())

    def render_ascii(self) -> str:
        lines = []
        for y in range(self.height - 1, -1, -1):
            row = []
            for x in range(self.width):
                cell_items = []
                for a in self.agents.values():
                    if a.alive and not a.escaped and a.position == (x, y):
                        dir_char = {
                            Direction.NORTH: "^",
                            Direction.EAST: ">",
                            Direction.SOUTH: "v",
                            Direction.WEST: "<",
                        }[a.direction]
                        cell_items.append(f"A{dir_char}")
                if (x, y) in self.wumpuses:
                    cell_items.append("W")
                if (x, y) in self.pits:
                    cell_items.append("P")
                if (x, y) in self.gold:
                    cell_items.append("G")
                content = "".join(cell_items) if cell_items else "."
                row.append(f"{content:^5}")
            lines.append("|" + "|".join(row) + "|")
        return "\n".join(lines)
