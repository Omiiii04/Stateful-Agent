from types import SimpleNamespace

import pytest

from stateful_agent.agent import build_graph
from stateful_agent.guardrails import ActionProposal


class FakeRetriever:
    def search(self, query: str, *, tenant_id: str):
        assert tenant_id == "tenant_a"
        return [
            SimpleNamespace(
                id="doc-1",
                text="Restart the API service after approval.",
                source="runbook.md",
                score=1.0,
            )
        ]


class FakeToolRegistry:
    def __init__(self):
        self.calls = []

    async def ainvoke(
        self,
        tool_name: str,
        arguments: dict,
        *,
        tenant_id: str,
        idempotency_key: str,
    ):
        self.calls.append(
            (tool_name, arguments, tenant_id, idempotency_key)
        )
        return {"structured_content": {"status": "accepted"}}


@pytest.mark.asyncio
async def test_approved_action_reaches_registry_with_tenant_and_idempotency_key():
    registry = FakeToolRegistry()
    graph = build_graph(
        FakeRetriever(),
        lambda query, evidence: "The runbook supports the proposed action.",
        registry,
        None,
    )
    proposal = ActionProposal(
        tool_name="restart_service",
        arguments={"service": "api"},
        rationale="The runbook identifies the restart step.",
        idempotency_key="incident-restart-0001",
    )
    result = await graph.ainvoke(
        {
            "query": "How do I recover the API?",
            "tenant_id": "tenant_a",
            "proposal": proposal.model_dump(mode="json"),
            "approval": "approved",
        }
    )

    assert result["status"] == "action_executed"
    assert result["action_result"] == {"structured_content": {"status": "accepted"}}
    assert registry.calls == [
        (
            "restart_service",
            {"service": "api"},
            "tenant_a",
            "incident-restart-0001",
        )
    ]
