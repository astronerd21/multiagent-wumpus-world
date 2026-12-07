from abc import ABC, abstractmethod
from typing import Tuple
from src.environment.models import Action, Percept


class BaseAgent(ABC):
    """Abstract base class for all single and multi-agent implementations."""

    def __init__(self, agent_id: str, world_width: int, world_height: int):
        self.agent_id = agent_id
        self.world_width = world_width
        self.world_height = world_height

    @abstractmethod
    def perceive(self, percept: Percept) -> None:
        """Update internal belief state based on current local percepts."""
        pass

    @abstractmethod
    def choose_action(self) -> Action:
        """Select the next action based on current beliefs and goals."""
        pass
