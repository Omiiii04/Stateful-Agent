"""Fail-closed controls for state-changing agent tools."""
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class ApprovalDecision(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class ActionProposal(BaseModel):
    tool_name: str = Field(min_length=1, max_length=128)
    arguments: dict
    rationale: str = Field(min_length=1, max_length=2000)
    idempotency_key: str = Field(
        min_length=16,
        max_length=128,
        pattern=r"^[A-Za-z0-9._:-]+$",
    )
    requires_approval: Literal[True] = True


def may_execute(proposal: ActionProposal, decision: ApprovalDecision) -> bool:
    return not proposal.requires_approval or decision is ApprovalDecision.APPROVED
