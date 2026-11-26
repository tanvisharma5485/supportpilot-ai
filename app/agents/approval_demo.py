from uuid import uuid4
from typing import TypedDict, NotRequired

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver


class ReviewState(TypedDict):
    request_id: str
    decision: NotRequired[str]
    message: NotRequired[str]


def human_review_node(state: ReviewState) -> dict:

    # Pause the workflow and request a human decision
    decision = interrupt({
        "request_id": state["request_id"],
        "message": "Human review required.",
        "options": ["approve", "reject"]
    })

    if decision == "approve":
        return {
            "decision": "approved",
            "message": (
                "Approved for manual follow-up. "
                "No refund has been issued."
            )
        }

    if decision == "reject":
        return {
            "decision": "rejected",
            "message": (
                "Request rejected by reviewer. "
                "No refund has been issued."
            )
        }

    return {
        "decision": "invalid",
        "message": "Invalid decision. No action taken."
    }


workflow = StateGraph(ReviewState)

workflow.add_node("human_review", human_review_node)
workflow.add_edge(START, "human_review")
workflow.add_edge("human_review", END)

checkpointer = InMemorySaver()

approval_graph = workflow.compile(
    checkpointer=checkpointer
)


if __name__ == "__main__":

    config = {
        "configurable": {
            "thread_id": str(uuid4())
        }
    }

    # Start the review
    result = approval_graph.invoke(
        {"request_id": "REFUND-DEMO-001"},
        config=config
    )

    print("Workflow paused:")
    print(result["__interrupt__"][0].value)

    # A person enters the decision in the terminal
    decision = input(
        "\nReviewer decision (approve/reject): "
    ).strip().lower()

    # Resume the same workflow
    result = approval_graph.invoke(
        Command(resume=decision),
        config=config
    )

    print("\nDecision:", result["decision"])
    print("Message:", result["message"])