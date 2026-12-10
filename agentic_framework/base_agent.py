from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from llm_provider import LLMFactory
from workspace_manager import WorkspaceManager


@dataclass
class AgentMessage:
    """Structured message exchanged between OrchestratorAgent and Stage Agents."""

    sender: str
    recipient: str
    stage: int
    status: str = "pending"  # "pending" | "success" | "partial_failure" | "error"
    summary: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    artifacts: List[str] = field(default_factory=list)
    human_feedback: Optional[str] = None


class BaseAgent(ABC):
    """Abstract base class for sequential framework stage agents."""

    name: str = "BaseAgent"
    stage_number: int = 0

    def __init__(
        self,
        workspace: WorkspaceManager,
        llm_factory: Optional[LLMFactory] = None,
    ):
        self.workspace = workspace
        self.llm_factory = llm_factory

    @abstractmethod
    def run(self, message: AgentMessage) -> AgentMessage:
        """Execute this agent's assigned stage and return a structured result message."""
        raise NotImplementedError