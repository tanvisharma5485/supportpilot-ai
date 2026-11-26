import re
from typing import TypedDict, NotRequired, Literal

from langgraph.graph import StateGraph, START, END

from langgraph.types import interrupt
from langgraph.checkpoint.memory import InMemorySaver


from app.rag.search import semantic_search
from app.llm.bedrock_client import generate_answer
from app.agents.ticket_tools import (
    get_ticket_status,
    create_support_ticket,
)


# -----------------------------------
# 1. Shared state
# -----------------------------------

class AgentState(TypedDict):
    question: str
    action: NotRequired[str | None]
    ticket_data: NotRequired[dict | None]
    confirm_create: NotRequired[bool]

    intent: NotRequired[str]
    answer: NotRequired[str]
    needs_human_review: NotRequired[bool]
    sources: NotRequired[list[dict]]
    ticket_id: NotRequired[int | None]
    created_ticket_id: NotRequired[int | None]
    approval_mode: NotRequired[bool]
    review_decision: NotRequired[str]

# -----------------------------------
# 2. Classify intent
# -----------------------------------

def classify_intent(state: AgentState) -> dict:
    question = state["question"].lower().strip()

    # Explicitly requested ticket creation
    if state.get("action") == "create_ticket":
        return {
            "intent": "ticket_create",
            "needs_human_review": False,
        }

    refund_action_phrases = (
        "refund me",
        "refund my",
        "please refund",
        "issue a refund",
        "give me a refund",
        "process my refund",
    )

    if any(
        phrase in question
        for phrase in refund_action_phrases
    ):
        return {
            "intent": "refund_action",
            "needs_human_review": True,
        }

    lookup_phrases = (
        "status",
        "check",
        "track",
        "find",
        "show",
        "look up",
        "lookup",
    )

    if (
        "ticket" in question
        and any(
            phrase in question
            for phrase in lookup_phrases
        )
    ):
        match = re.search(
            r"\bticket\s*#?\s*(\d+)\b",
            question
        )

        return {
            "intent": "ticket_lookup",
            "ticket_id": (
                int(match.group(1))
                if match
                else None
            ),
            "needs_human_review": False,
        }

    return {
        "intent": "knowledge_question",
        "needs_human_review": False,
    }


# -----------------------------------
# 3. Route request
# -----------------------------------

def route_request(state: AgentState) -> Literal[
    "knowledge",
    "handoff",
    "ticket_lookup",
    "ticket_create",
]:
    intent = state["intent"]

    if intent == "ticket_create":
        return "ticket_create"

    if intent == "refund_action":
        return "handoff"

    if intent == "ticket_lookup":
        return "ticket_lookup"

    return "knowledge"


# -----------------------------------
# 4. RAG + Bedrock node
# -----------------------------------

def knowledge_node(state: AgentState) -> dict:
    question = state["question"]

    results = semantic_search(
        query=question,
        top_k=2
    )

    if not results:
        return {
            "answer": (
                "I couldn't find any company policy "
                "documents to answer this question."
            ),
            "sources": [],
        }

    context_parts = []

    for index, result in enumerate(results, start=1):
        context_parts.append(
            f"[S{index}] Document: {result['filename']}\n"
            f"Content: {result['content']}"
        )

    context = "\n\n".join(context_parts)

    answer = generate_answer(
        question=question,
        context=context
    )

    return {
        "answer": answer,
        "sources": results,
    }


# -----------------------------------
# 5. Refund human-review route
# -----------------------------------

def handoff_node(state: AgentState) -> dict:

    # Existing FastAPI behavior stays unchanged
    if not state.get("approval_mode", False):
        return {
            "answer": (
                "Your refund request requires human review. "
                "No refund has been issued."
            ),
            "sources": []
        }

    # Pause the workflow for a human decision
    decision = interrupt({
        "question": state["question"],
        "message": "Refund request requires human approval.",
        "options": ["approve", "reject"]
    })

    if decision == "approve":
        return {
            "answer": (
                "The reviewer approved this request "
                "for manual follow-up. "
                "No refund has been issued."
            ),
            "review_decision": "approved",
            "needs_human_review": False,
            "sources": []
        }

    if decision == "reject":
        return {
            "answer": (
                "The reviewer rejected the refund request. "
                "No refund has been issued."
            ),
            "review_decision": "rejected",
            "needs_human_review": False,
            "sources": []
        }

    return {
        "answer": "Invalid review decision. No action taken.",
        "review_decision": "invalid",
        "needs_human_review": True,
        "sources": []
    }


# -----------------------------------
# 6. Ticket lookup
# -----------------------------------

def ticket_lookup_node(state: AgentState) -> dict:
    ticket_id = state.get("ticket_id")

    if ticket_id is None:
        return {
            "answer": (
                "Please provide your ticket ID "
                "so I can check its status."
            ),
            "sources": [],
        }

    ticket = get_ticket_status(ticket_id)

    if ticket is None:
        return {
            "answer": f"Ticket #{ticket_id} was not found.",
            "sources": [],
        }

    return {
        "answer": (
            f"Ticket #{ticket['ticket_id']} "
            f"is currently {ticket['status']}. "
            f"Its priority is {ticket['priority']}."
        ),
        "sources": [],
    }


# -----------------------------------
# 7. NEW: Ticket creation
# -----------------------------------

def ticket_create_node(state: AgentState) -> dict:
    ticket_data = state.get("ticket_data")

    # Do not create a ticket without its details
    if not ticket_data:
        return {
            "answer": (
                "Please provide your customer reference, "
                "subject, description and priority."
            ),
            "sources": [],
        }

    # Do not write to the database before confirmation
    if not state.get("confirm_create", False):
        return {
            "answer": (
                "Please confirm that you want to create "
                "this support ticket:\n"
                f"Subject: {ticket_data['subject']}\n"
                f"Priority: {ticket_data['priority']}\n"
                f"Description: {ticket_data['description']}\n"
                "No ticket has been created yet."
            ),
            "sources": [],
        }

    # Confirmation received: call the database tool
    ticket = create_support_ticket(
        customer_reference=ticket_data["customer_reference"],
        subject=ticket_data["subject"],
        description=ticket_data["description"],
        priority=ticket_data["priority"],
    )

    return {
        "answer": (
            f"Support ticket #{ticket['ticket_id']} "
            "has been created successfully. "
            f"Current status: {ticket['status']}. "
            f"Priority: {ticket['priority']}."
        ),
        "created_ticket_id": ticket["ticket_id"],
        "sources": [],
    }


# -----------------------------------
# 8. Build LangGraph
# -----------------------------------

workflow = StateGraph(AgentState)

workflow.add_node("classify", classify_intent)
workflow.add_node("knowledge", knowledge_node)
workflow.add_node("handoff", handoff_node)
workflow.add_node("ticket_lookup", ticket_lookup_node)
workflow.add_node("ticket_create", ticket_create_node)

workflow.add_edge(START, "classify")

workflow.add_conditional_edges(
    "classify",
    route_request,
)

workflow.add_edge("knowledge", END)
workflow.add_edge("handoff", END)
workflow.add_edge("ticket_lookup", END)
workflow.add_edge("ticket_create", END)

# Main agent used by FastAPI
agent = workflow.compile()

# Approval-enabled agent for local development
approval_agent = workflow.compile(
    checkpointer=InMemorySaver()
)

# -----------------------------------
# 9. Safe standalone tests
# -----------------------------------

if __name__ == "__main__":
    questions = [
        "Can I get a refund after five days?",
        "Please refund my subscription.",
        "What is the status of ticket 4?",
    ]

    for question in questions:
        result = agent.invoke({"question": question})

        print("\nQuestion:", question)
        print("Intent:", result["intent"])
        print("Human review:", result["needs_human_review"])
        print("Answer:", result["answer"])
