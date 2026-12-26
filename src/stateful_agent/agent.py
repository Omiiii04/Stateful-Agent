"""LangGraph orchestration with tenant-scoped retrieval."""
from typing import TypedDict

from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from .guardrails import ActionProposal, ApprovalDecision, may_execute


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
        hits = retriever.search(state["query"], tenant_id=tenant_id)
        return {"evidence": [hit.__dict__ for hit in hits]}

    def respond(state):
        if not state.get("evidence"):
            return {
                "answer": "Insufficient evidence; provide relevant logs or documentation.",
                "status": "insufficient_evidence",
            }
        return {"answer": answerer(state["query"], state["evidence"]), "status": "answered"}

    def gate(state):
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
        action_result = tool_registry.invoke(proposal.tool_name, proposal.arguments)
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
