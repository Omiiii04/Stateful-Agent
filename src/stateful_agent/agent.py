"""LangGraph orchestration with tenant-scoped retrieval."""
from typing import TypedDict

from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from .guardrails import ActionProposal, ApprovalDecision, may_execute
from .telemetry import get_tracer


class AgentState(TypedDict, total=False):
    query: str
    tenant_id: str
    evidence: list[dict]
    answer: str
    proposal: dict
    approval: str
    action_result: dict
    status: str


def build_graph(retriever, answerer, tool_registry, checkpointer):
    def retrieve(state):
        tenant_id = state.get("tenant_id")
        if not tenant_id:
            raise ValueError("Authenticated tenant_id is required")
        with get_tracer().start_as_current_span("retrieval.search") as span:
            hits = retriever.search(state["query"], tenant_id=tenant_id)
            span.set_attribute("retrieval.result_count", len(hits))
        return {"evidence": [hit.__dict__ for hit in hits]}

    def respond(state):
        if not state.get("evidence"):
            return {
                "answer": "Insufficient evidence; provide relevant logs or documentation.",
                "status": "insufficient_evidence",
            }
        return {"answer": answerer(state["query"], state["evidence"]), "status": "answered"}

    async def gate(state):
        proposal = ActionProposal.model_validate(state["proposal"])
        decision = ApprovalDecision(state.get("approval", "pending"))
        if proposal.requires_approval and decision is ApprovalDecision.PENDING:
            decision = ApprovalDecision(
                interrupt(
                    {
                        "type": "human_approval",
                        "tool": proposal.tool_name,
                        "arguments": proposal.arguments,
                        "rationale": proposal.rationale,
                        "idempotency_key": proposal.idempotency_key,
                    }
                )
            )
        if not may_execute(proposal, decision):
            return {
                "status": "rejected",
                "proposal": None,
                "approval": "pending",
                "action_result": None,
            }
        tenant_id = state.get("tenant_id")
        if not tenant_id:
            raise ValueError("Authenticated tenant_id is required for MCP tool execution")
        action_result = await tool_registry.ainvoke(
            proposal.tool_name,
            proposal.arguments,
            tenant_id=tenant_id,
            idempotency_key=proposal.idempotency_key,
        )
        return {
            "action_result": action_result,
            "status": "action_executed",
            "proposal": None,
            "approval": "pending",
        }

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("respond", respond)
    graph.add_node("approval_gate", gate)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "respond")
    graph.add_conditional_edges(
        "respond",
        lambda state: "approval_gate" if state.get("proposal") else END,
        {"approval_gate": "approval_gate", END: END},
    )
    graph.add_edge("approval_gate", END)
    return graph.compile(checkpointer=checkpointer)
