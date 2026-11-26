from uuid import uuid4

from langgraph.types import Command
from app.agents.graph import approval_agent


def main():

    # Each approval request needs a unique thread ID
    thread_id = str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Start the actual SupportPilot refund route
    result = approval_agent.invoke(
        {
            "question": "Please refund my subscription.",
            "approval_mode": True
        },
        config=config
    )

    # The workflow should pause for review
    if "__interrupt__" not in result:
        print("Expected an approval interrupt, but none occurred.")
        return

    print("\nWorkflow paused for human review:")
    print(result["__interrupt__"][0].value)

    decision = input(
        "\nReviewer decision (approve/reject): "
    ).strip().lower()

    # Resume the SAME workflow using the SAME thread ID
    result = approval_agent.invoke(
        Command(resume=decision),
        config=config
    )

    print("\nIntent:", result["intent"])
    print("Review decision:", result["review_decision"])
    print("Answer:", result["answer"])


if __name__ == "__main__":
    main()