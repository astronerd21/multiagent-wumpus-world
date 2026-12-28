from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Iterable, Union

from src.communication.message_bus import MessageType, Message

Cell = tuple[int, int]
TaskKey = tuple["TaskType", Cell]

DEFAULT_BID_WINDOW = 2
DEFAULT_TASK_TTL = 15


class TaskType(str, Enum):
    EXPLORE = "explore"
    HUNT_WUMPUS = "hunt_wumpus"


class TaskStatus(str, Enum):
    OPEN = "open"
    ACTIVE = "active"
    CLOSED = "closed"


class TaskOutcome(str, Enum):
    EXPLORED = "explored"
    HIT_NONLETHAL = "hit_nonlethal"
    KILLED = "killed"
    STALE_CLEARED = "stale_cleared"


@dataclass(frozen=True)
class Bid:
    task_id: str
    bidder_id: str
    cost: float

    def __post_init__(self) -> None:
        if self.cost < 0:
            raise ValueError("Bid cost must be non-negative")


@dataclass
class CNPTask:
    task_id: str
    manager_id: str
    task_type: TaskType
    target_cell: Cell
    slots_needed: int
    created_step: int
    bid_deadline_step: int
    status: TaskStatus = TaskStatus.OPEN
    bids: dict[str, Bid] = field(default_factory=dict)
    assigned_slots: dict[str, int] = field(default_factory=dict)

    @property
    def key(self) -> TaskKey:
        return (self.task_type, self.target_cell)

    @property
    def open_slots(self) -> int:
        if self.status == TaskStatus.CLOSED:
            return 0
        return max(0, self.slots_needed - len(self.assigned_slots))

    def sync_status(self) -> None:
        if self.status == TaskStatus.CLOSED or self.slots_needed <= 0:
            self.status = TaskStatus.CLOSED
        elif len(self.assigned_slots) >= self.slots_needed:
            self.status = TaskStatus.ACTIVE
        else:
            self.status = TaskStatus.OPEN


@dataclass(frozen=True)
class AwardResult:
    accepted: list[Bid]
    rejected: list[Bid]


def make_task_id(
    manager_id: str,
    task_type: TaskType,
    target_cell: Cell,
    created_step: int,
) -> str:
    return (
        f"{task_type.value}:{target_cell[0]},{target_cell[1]}"
        f":{manager_id}:{created_step}"
    )


def create_task(
    manager_id: str,
    task_type: TaskType,
    target_cell: Cell,
    created_step: int,
    wumpus_hp: int = 2,
    bid_window: int = DEFAULT_BID_WINDOW,
    task_id: Optional[str] = None,
) -> CNPTask:
    """Create a CNP task from agent belief data."""
    if wumpus_hp < 1:
        raise ValueError("wumpus_hp must be at least 1")
    if bid_window < 1:
        raise ValueError("bid_window must be at least 1")

    slots_needed = 1 if task_type == TaskType.EXPLORE else wumpus_hp
    resolved_id = task_id or make_task_id(
        manager_id, task_type, target_cell, created_step
    )
    return CNPTask(
        task_id=resolved_id,
        manager_id=manager_id,
        task_type=task_type,
        target_cell=target_cell,
        slots_needed=slots_needed,
        created_step=created_step,
        bid_deadline_step=created_step + bid_window,
    )


def deduplicate_cfps(tasks: Iterable[CNPTask]) -> dict[TaskKey, CNPTask]:
    """Deduplicate CFPs by task key, keeping the "best" task for each key."""
    winners: dict[TaskKey, CNPTask] = {}
    for task in tasks:
        if task.status == TaskStatus.CLOSED:
            continue
        candidate_rank = (
            0 if task.status == TaskStatus.ACTIVE else 1,
            task.manager_id,
            task.task_id,
        )
        existing = winners.get(task.key)
        if existing is None:
            winners[task.key] = task
            continue
        existing_rank = (
            0 if existing.status == TaskStatus.ACTIVE else 1,
            existing.manager_id,
            existing.task_id,
        )
        if candidate_rank < existing_rank:
            winners[task.key] = task

    return dict(
        sorted(winners.items(), key=lambda item: (item[0][0].value, item[0][1]))
    )


def record_bid(
    task: CNPTask,
    bid: Bid,
    current_step: Optional[int] = None,
) -> bool:
    """Record a bid for an open task. Keeps the lowest cost per bidder."""
    if task.status != TaskStatus.OPEN:
        return False
    if bid.task_id != task.task_id:
        return False
    if bid.bidder_id in task.assigned_slots:
        return False
    if current_step is not None and current_step > task.bid_deadline_step:
        return False

    existing = task.bids.get(bid.bidder_id)
    if existing is None or bid.cost < existing.cost:
        task.bids[bid.bidder_id] = bid
    return True


def select_winners(
    task: CNPTask,
    current_step: int,
    task_ttl: int = DEFAULT_TASK_TTL,
) -> AwardResult:
    """Deterministically award open slots sorted by (cost, bidder_id)."""
    if task_ttl < 1:
        raise ValueError("task_ttl must be at least 1")

    if task.status == TaskStatus.CLOSED:
        task.bids.clear()
        return AwardResult(accepted=[], rejected=[])

    sorted_bids = sorted(
        (bid for bid in task.bids.values() if bid.bidder_id not in task.assigned_slots),
        key=lambda bid: (bid.cost, bid.bidder_id),
    )

    slots_available = task.open_slots
    accepted = sorted_bids[:slots_available]
    rejected = sorted_bids[slots_available:]

    expires_at = current_step + task_ttl
    for bid in accepted:
        task.assigned_slots[bid.bidder_id] = expires_at

    task.bids.clear()
    task.sync_status()
    return AwardResult(accepted=accepted, rejected=rejected)


def reopen_bidding(
    task: CNPTask,
    current_step: int,
    bid_window: int = DEFAULT_BID_WINDOW,
) -> bool:
    """Open a fresh bidding window for a non-closed task with open slots."""
    if bid_window < 1:
        raise ValueError("bid_window must be at least 1")
    if task.status == TaskStatus.CLOSED or task.open_slots == 0:
        return False

    task.bid_deadline_step = current_step + bid_window
    task.bids.clear()
    task.status = TaskStatus.OPEN
    return True


def apply_done(
    task: CNPTask,
    contractor_id: str,
    outcome: Union[TaskOutcome, str],
) -> bool:
    """Apply a DONE report. Returns True if the task state changed."""
    resolved = TaskOutcome(outcome)
    if task.status == TaskStatus.CLOSED:
        return False

    if resolved == TaskOutcome.HIT_NONLETHAL:
        if contractor_id not in task.assigned_slots:
            return False
        task.assigned_slots.pop(contractor_id)
        task.slots_needed = max(0, task.slots_needed - 1)
        if task.slots_needed == 0:
            task.assigned_slots.clear()
            task.bids.clear()
            task.status = TaskStatus.CLOSED
        else:
            task.sync_status()
        return True

    task.slots_needed = 0
    task.assigned_slots.clear()
    task.bids.clear()
    task.status = TaskStatus.CLOSED
    return True


def apply_cancel(task: CNPTask, contractor_id: str) -> bool:
    """Release a contractor's slot on CANCEL. Returns True if removed."""
    if task.status == TaskStatus.CLOSED:
        return False
    if contractor_id not in task.assigned_slots:
        return False

    task.assigned_slots.pop(contractor_id)
    task.sync_status()
    return True


def expire_assigned_slots(task: CNPTask, current_step: int) -> list[str]:
    """Release slots whose TTL expired (e.g. silent or dead contractors)."""
    if task.status == TaskStatus.CLOSED:
        return []

    expired = sorted(
        contractor_id
        for contractor_id, expires_at in task.assigned_slots.items()
        if expires_at <= current_step
    )
    for contractor_id in expired:
        task.assigned_slots.pop(contractor_id)

    if expired:
        task.sync_status()
    return expired


def make_cfp_message(task: CNPTask, step: int) -> Message:
    return Message(
        sender_id=task.manager_id,
        msg_type=MessageType.CFP,
        payload={
            "task_id": task.task_id,
            "manager_id": task.manager_id,
            "task_type": task.task_type,
            "target_cell": task.target_cell,
            "slots_needed": task.slots_needed,
            "created_step": task.created_step,
            "bid_deadline_step": task.bid_deadline_step,
        },
        step=step,
        recipient_id=None,
    )


def make_bid_message(
    task_id: str,
    bidder_id: str,
    manager_id: str,
    cost: float,
    step: int,
) -> Message:
    return Message(
        sender_id=bidder_id,
        msg_type=MessageType.BID,
        payload={
            "task_id": task_id,
            "bidder_id": bidder_id,
            "cost": cost,
        },
        step=step,
        recipient_id=manager_id,
    )


def make_accept_message(
    task_id: str,
    manager_id: str,
    contractor_id: str,
    expires_at_step: int,
    step: int,
) -> Message:
    return Message(
        sender_id=manager_id,
        msg_type=MessageType.ACCEPT,
        payload={
            "task_id": task_id,
            "manager_id": manager_id,
            "contractor_id": contractor_id,
            "expires_at_step": expires_at_step,
        },
        step=step,
        recipient_id=contractor_id,
    )


def make_reject_message(
    task_id: str,
    manager_id: str,
    bidder_id: str,
    step: int,
) -> Message:
    return Message(
        sender_id=manager_id,
        msg_type=MessageType.REJECT,
        payload={
            "task_id": task_id,
            "manager_id": manager_id,
            "bidder_id": bidder_id,
        },
        step=step,
        recipient_id=bidder_id,
    )


def make_done_message(
    task_id: str,
    contractor_id: str,
    manager_id: str,
    outcome: Union[TaskOutcome, str],
    step: int,
) -> Message:
    return Message(
        sender_id=contractor_id,
        msg_type=MessageType.DONE,
        payload={
            "task_id": task_id,
            "contractor_id": contractor_id,
            "outcome": TaskOutcome(outcome),
        },
        step=step,
        recipient_id=manager_id,
    )


def make_cancel_message(
    task_id: str,
    contractor_id: str,
    manager_id: str,
    reason: str,
    step: int,
) -> Message:
    return Message(
        sender_id=contractor_id,
        msg_type=MessageType.CANCEL,
        payload={
            "task_id": task_id,
            "contractor_id": contractor_id,
            "reason": reason,
        },
        step=step,
        recipient_id=manager_id,
    )
