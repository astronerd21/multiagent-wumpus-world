from collections import Counter
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from src.environment.models import AgentState


class MessageType(Enum):
    CELL_PERCEPT = auto()
    SHOT_RESULT = auto()
    GOLD_PICKED = auto()
    AGENT_DEAD = auto()
    CFP = auto()
    BID = auto()
    ACCEPT = auto()
    REJECT = auto()
    DONE = auto()
    CANCEL = auto()
    PLAN = auto()
    REPLAN_REQUEST = auto()
    PLAN_DONE = auto()
    PLAN_ABORT = auto()


@dataclass(frozen=True)
class Message:
    sender_id: str
    msg_type: MessageType
    payload: dict
    step: int
    recipient_id: Optional[str] = None


class MessageBus:
    def __init__(self):
        self.messages: list[Message] = []
        self.message_count = 0
        self.message_type_counts: Counter[MessageType] = Counter()

    def send(self, message: Message) -> None:
        self.messages.append(message)
        self.message_count += 1
        self.message_type_counts[message.msg_type] += 1

    def deliver(
        self, agents: dict[str, AgentState], step: int
    ) -> dict[str, list[Message]]:
        inboxes = {}

        # Create inboxes for active agents
        for agent_id, state in sorted(agents.items()):
            if state.alive and not state.escaped:
                inboxes[agent_id] = []

        remaining_messages = []

        for message in self.messages:
            if message.step >= step:
                remaining_messages.append(message)
                continue

            for agent_id in inboxes:
                if agent_id == message.sender_id:
                    continue

                # Broadcast
                if message.recipient_id is None:
                    inboxes[agent_id].append(message)

                # Unicast
                elif message.recipient_id == agent_id:
                    inboxes[agent_id].append(message)

        self.messages = remaining_messages
        return inboxes
