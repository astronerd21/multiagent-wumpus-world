from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Optional

from src.communication.cnp import Cell, TaskType
from src.communication.message_bus import Message, MessageType
from src.environment.models import Action, Direction

START_CELL: Cell = (0, 0)
MAX_HUNT_SLOTS = 2
DEFAULT_HEARTBEAT_TTL = 3
DEFAULT_ABORT_COOLDOWN = 5

BlockedTask = tuple[str, TaskType, Cell]


@dataclass(frozen=True)
class AgentReport:
    pos: Cell
    direction: Direction
    has_arrow: bool = True
    gold_count: int = 0


@dataclass(frozen=True)
class SharedBeliefs:
    """wumpus_targets maps deduced Wumpus cells to remaining hits needed."""

    safe: frozenset[Cell]
    explored: frozenset[Cell] = frozenset()
    hazards: frozenset[Cell] = frozenset()
    wumpus_targets: Mapping[Cell, int] = field(default_factory=dict)
    team_gold_count: int = 0
    target_gold: Optional[int] = None

    def __post_init__(self) -> None:
        for name in ("safe", "explored", "hazards"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        object.__setattr__(self, "wumpus_targets", dict(self.wumpus_targets))


@dataclass(frozen=True)
class AgentPlan:
    agent_id: str
    task_type: TaskType
    target_cell: Cell
    cost: int
    route: tuple[Cell, ...]
    actions: tuple[Action, ...]


@dataclass(frozen=True)
class TeamPlan:
    step: int
    assignments: Mapping[str, AgentPlan]
    unassigned: tuple[str, ...]

    @property
    def total_cost(self) -> int:
        return sum(plan.cost for plan in self.assignments.values())


@dataclass(frozen=True)
class _Path:
    cost: int
    route: tuple[Cell, ...]
    actions: tuple[Action, ...]


def _on_board(cell: Cell, width: int, height: int) -> bool:
    return 0 <= cell[0] < width and 0 <= cell[1] < height


def _firing_states(
    target: Cell,
    safe: frozenset[Cell],
    other_targets: set[Cell],
    width: int,
    height: int,
) -> set[tuple[Cell, Direction]]:
    states = set()
    for direction in Direction:
        dx, dy = direction.value
        cell = (target[0] - dx, target[1] - dy)
        while _on_board(cell, width, height) and cell not in other_targets:
            if cell in safe:
                states.add((cell, direction))
            cell = (cell[0] - dx, cell[1] - dy)
    return states


def _search(
    report: AgentReport,
    safe: frozenset[Cell],
    frontiers: set[Cell],
    firing: dict[Cell, set[tuple[Cell, Direction]]],
    width: int,
    height: int,
    allow_arrow_resupply: bool,
) -> dict[tuple[TaskType, Cell], _Path]:
    start = (report.pos, report.direction, report.has_arrow)
    queue = deque([start])
    parents = {start: None}
    found: dict[tuple[TaskType, Cell], _Path] = {}
    wanted = len(frontiers) + len(firing)

    def build_path(end_state, extra_actions: tuple[Action, ...] = ()) -> _Path:
        actions: list[Action] = []
        route: list[Cell] = [end_state[0]]
        state = end_state
        while parents[state] is not None:
            prev, action = parents[state]
            actions.append(action)
            if prev[0] != state[0]:
                route.append(prev[0])
            state = prev
        ordered = tuple(reversed(actions)) + extra_actions
        return _Path(len(ordered), tuple(reversed(route)), ordered)

    while queue and len(found) < wanted:
        state = queue.popleft()
        pos, direction, armed = state

        if pos in frontiers and (TaskType.EXPLORE, pos) not in found:
            found[(TaskType.EXPLORE, pos)] = build_path(state)
        if armed:
            for target, firing_states in firing.items():
                key = (TaskType.HUNT_WUMPUS, target)
                if key not in found and (pos, direction) in firing_states:
                    found[key] = build_path(state, (Action.SHOOT,))
        succ = []
        ahead = (pos[0] + direction.value[0], pos[1] + direction.value[1])
        if _on_board(ahead, width, height) and ahead in safe:
            resupply = allow_arrow_resupply and ahead == START_CELL
            succ.append((Action.MOVE_FORWARD, (ahead, direction, armed or resupply)))

        succ.append((Action.TURN_LEFT, (pos, direction.turn_left(), armed)))
        succ.append((Action.TURN_RIGHT, (pos, direction.turn_right(), armed)))

        for action, suc in succ:
            if suc not in parents:
                parents[suc] = (state, action)
                queue.append(suc)
    return found


def _assign(
    agent_ids: list[str],
    paths: dict[str, dict[tuple[TaskType, Cell], _Path]],
    capacities: dict[tuple[TaskType, Cell], int],
) -> dict[str, tuple[TaskType, Cell]]:
    best_score: Optional[tuple[int, int, tuple]] = None
    best_chosen: dict[str, tuple[TaskType, Cell]] = {}

    chosen: dict[str, tuple[TaskType, Cell]] = {}
    used_counts: dict[tuple[TaskType, Cell], int] = {}

    def backtrack(idx: int, total_cost: int) -> None:
        nonlocal best_score, best_chosen
        if idx == len(agent_ids):
            tie_break = tuple(
                (aid, chosen[aid][1], chosen[aid][0].value)
                for aid in agent_ids
                if aid in chosen
            )
            score = (-len(chosen), total_cost, tie_break)
            if best_score is None or score < best_score:
                best_score = score
                best_chosen = dict(chosen)
            return

        agent_id = agent_ids[idx]

        for task, path in paths[agent_id].items():
            if used_counts.get(task, 0) < capacities[task]:
                chosen[agent_id] = task
                used_counts[task] = used_counts.get(task, 0) + 1
                backtrack(idx + 1, total_cost + path.cost)
                del chosen[agent_id]
                used_counts[task] -= 1
        backtrack(idx + 1, total_cost)

    backtrack(0, 0)
    return best_chosen


def plan_assignments(
    beliefs: SharedBeliefs,
    agents: Mapping[str, AgentReport],
    width: int,
    height: int,
    allow_arrow_resupply: bool = False,
    blocked: Iterable[BlockedTask] = (),
    step: int = 0,
) -> TeamPlan:
    agent_ids = sorted(agents)

    team_gold_count = max(
        beliefs.team_gold_count, sum(r.gold_count for r in agents.values())
    )
    if beliefs.target_gold is not None and team_gold_count >= beliefs.target_gold:
        return TeamPlan(step, {}, tuple(agent_ids))

    safe = beliefs.safe - beliefs.hazards
    occupied = {r.pos for r in agents.values()}
    frontiers = set(safe - beliefs.explored - occupied)
    targets = {cell: hp for cell, hp in beliefs.wumpus_targets.items() if hp > 0}
    firing = {
        cell: _firing_states(cell, safe, set(targets) - {cell}, width, height)
        for cell in sorted(targets)
    }

    capacities = {(TaskType.EXPLORE, cell): 1 for cell in frontiers}
    for cell, hp in targets.items():
        capacities[(TaskType.HUNT_WUMPUS, cell)] = min(MAX_HUNT_SLOTS, hp)

    blocked_set = set(blocked)
    paths = {}
    for agent_id in agent_ids:
        found = _search(
            agents[agent_id],
            safe,
            frontiers,
            firing,
            width,
            height,
            allow_arrow_resupply,
        )
        filtered = {
            task: path
            for task, path in found.items()
            if (agent_id, task[0], task[1]) not in blocked_set
        }
        # Other agents can occupy at most len(agent_ids) - 1 tasks, so keeping
        # the best len(agent_ids) non-blocked tasks preserves the exact optimum.
        top_tasks = sorted(
            filtered.items(),
            key=lambda item: (item[1].cost, item[0][1], item[0][0].value),
        )[: len(agent_ids)]
        paths[agent_id] = dict(top_tasks)

    assignments = {}
    for agent_id, task in sorted(_assign(agent_ids, paths, capacities).items()):
        path = paths[agent_id][task]
        assignments[agent_id] = AgentPlan(
            agent_id=agent_id,
            task_type=task[0],
            target_cell=task[1],
            cost=path.cost,
            route=path.route,
            actions=path.actions,
        )
    unassigned = tuple(a for a in agent_ids if a not in assignments)
    return TeamPlan(step, assignments, unassigned)


class TeamPlanner:
    """Tracks teammates and replans on events. Pass own PLAN messages to observe() too."""

    def __init__(
        self,
        width: int,
        height: int,
        allow_arrow_resupply: bool = False,
        heartbeat_ttl: int = DEFAULT_HEARTBEAT_TTL,
        abort_cooldown: int = DEFAULT_ABORT_COOLDOWN,
    ):
        if heartbeat_ttl < 1 or abort_cooldown < 1:
            raise ValueError("heartbeat_ttl and abort_cooldown must be >= 1")
        self.width = width
        self.height = height
        self.allow_arrow_resupply = allow_arrow_resupply
        self.heartbeat_ttl = heartbeat_ttl
        self.abort_cooldown = abort_cooldown
        self.agents: dict[str, AgentReport] = {}
        self._last_seen: dict[str, int] = {}
        self._dead: set[str] = set()
        self._hazards: set[Cell] = set()
        self._explored: set[Cell] = set()
        self._blocked: dict[BlockedTask, int] = {}
        self._beliefs: Optional[SharedBeliefs] = None
        self._plan: Optional[TeamPlan] = None
        self._dirty = True

    def observe(self, messages: Iterable[Message]) -> None:
        ordered = sorted(
            messages,
            key=lambda m: (m.step, m.msg_type != MessageType.AGENT_DEAD, m.sender_id),
        )
        for message in ordered:
            self._observe_one(message)

    def _observe_one(self, message: Message) -> None:
        if message.sender_id in self._dead:
            return

        if message.msg_type == MessageType.AGENT_DEAD:
            self._dead.add(message.sender_id)
            self._hazards.add(message.payload["pos"])
            self._drop(message.sender_id)
            self._dirty = True
            return

        if message.msg_type == MessageType.PLAN:
            if message.step < self._last_seen.get(message.sender_id, message.step):
                return
            report = AgentReport(
                pos=message.payload["pos"],
                direction=message.payload["direction"],
                has_arrow=message.payload["has_arrow"],
                gold_count=message.payload["gold_count"],
            )
            if self._is_event(message.sender_id, report):
                self._dirty = True
            self.agents[message.sender_id] = report
        elif message.msg_type == MessageType.REPLAN_REQUEST:
            self._dirty = True
        elif message.msg_type == MessageType.PLAN_DONE:
            if message.payload["task_type"] == TaskType.EXPLORE:
                self._explored.add(message.payload["target_cell"])
            self._dirty = True
        elif message.msg_type == MessageType.PLAN_ABORT:
            key = (
                message.sender_id,
                message.payload["task_type"],
                message.payload["target_cell"],
            )
            self._blocked[key] = message.step + self.abort_cooldown
            self._dirty = True

        if message.sender_id in self.agents:
            self._last_seen[message.sender_id] = max(
                message.step, self._last_seen.get(message.sender_id, message.step)
            )

    def _is_event(self, agent_id: str, report: AgentReport) -> bool:
        if self.agents.get(agent_id) is None:
            return True
        if (
            self.agents[agent_id].has_arrow != report.has_arrow
            or self.agents[agent_id].gold_count != report.gold_count
        ):
            return True
        assigned = self._plan.assignments.get(agent_id) if self._plan else None
        return assigned is not None and report.pos not in assigned.route

    def _drop(self, agent_id: str) -> None:
        self.agents.pop(agent_id, None)
        self._last_seen.pop(agent_id, None)

    def expire(self, current_step: int) -> list[str]:
        expired = sorted(
            agent_id
            for agent_id, last_seen in self._last_seen.items()
            if current_step - last_seen > self.heartbeat_ttl
        )
        for agent_id in expired:
            self._drop(agent_id)
        if expired:
            self._dirty = True
        return expired

    def plan(self, beliefs: SharedBeliefs, step: int) -> TeamPlan:
        self.expire(step)
        for key, until in list(self._blocked.items()):
            if until <= step:
                del self._blocked[key]
                self._dirty = True

        if self._plan is None or self._dirty or beliefs != self._beliefs:
            merged_beliefs = SharedBeliefs(
                safe=beliefs.safe,
                explored=beliefs.explored | self._explored,
                hazards=beliefs.hazards | self._hazards,
                wumpus_targets=beliefs.wumpus_targets,
                team_gold_count=beliefs.team_gold_count,
                target_gold=beliefs.target_gold,
            )
            self._plan = plan_assignments(
                merged_beliefs,
                self.agents,
                self.width,
                self.height,
                allow_arrow_resupply=self.allow_arrow_resupply,
                blocked=self._blocked,
                step=step,
            )
            self._beliefs = beliefs
            self._dirty = False
        return self._plan


def make_plan_message(
    agent_id: str,
    report: AgentReport,
    step: int,
    assignment: Optional[AgentPlan] = None,
) -> Message:
    route: tuple[Cell, ...] = ()
    if assignment is not None:
        route = assignment.route
        if report.pos in route:
            idx = (
                len(route) - 1 - route[::-1].index(report.pos)
                if report.has_arrow
                else route.index(report.pos)
            )
            route = route[idx:]
    return Message(
        sender_id=agent_id,
        msg_type=MessageType.PLAN,
        payload={
            "pos": report.pos,
            "direction": report.direction,
            "has_arrow": report.has_arrow,
            "gold_count": report.gold_count,
            "task_type": assignment.task_type if assignment else None,
            "target_cell": assignment.target_cell if assignment else None,
            "route": route,
        },
        step=step,
    )


def make_replan_request_message(agent_id: str, reason: str, step: int) -> Message:
    return Message(
        sender_id=agent_id,
        msg_type=MessageType.REPLAN_REQUEST,
        payload={"reason": reason},
        step=step,
    )


def make_plan_done_message(
    agent_id: str, task_type: TaskType, target_cell: Cell, step: int
) -> Message:
    return Message(
        sender_id=agent_id,
        msg_type=MessageType.PLAN_DONE,
        payload={"task_type": task_type, "target_cell": target_cell},
        step=step,
    )


def make_plan_abort_message(
    agent_id: str, task_type: TaskType, target_cell: Cell, reason: str, step: int
) -> Message:
    return Message(
        sender_id=agent_id,
        msg_type=MessageType.PLAN_ABORT,
        payload={
            "task_type": task_type,
            "target_cell": target_cell,
            "reason": reason,
        },
        step=step,
    )
