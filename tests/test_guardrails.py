import pytest

from stateful_agent.guardrails import ActionProposal, ApprovalDecision, may_execute


@pytest.mark.parametrize(
    "decision,expected",
    [
        (ApprovalDecision.PENDING, False),
        (ApprovalDecision.REJECTED, False),
        (ApprovalDecision.APPROVED, True),
    ],
)
def test_mutating_tool_requires_explicit_approval(decision, expected):
    proposal = ActionProposal(
        tool_name="restart_service",
        arguments={"service": "api"},
        rationale="Recovery",
        idempotency_key="incident-restart-0001",
    )
    assert may_execute(proposal, decision) is expected


def test_client_cannot_disable_approval_requirement():
    with pytest.raises(ValueError):
        ActionProposal(
            tool_name="search_logs",
            arguments={},
            rationale="Investigation",
            idempotency_key="incident-search-0001",
            requires_approval=False,
        )
