import argparse
from uuid import uuid4

from langgraph.types import Command
from langgraph.checkpoint.postgres import PostgresSaver

from app.database import get_db
from app.agents.graph import workflow


# Get the existing database connection settings
# without hardcoding PostgreSQL credentials.
def get_checkpoint_database_url() -> str:
    db_generator = get_db()
    db = next(db_generator)

    try:
        sqlalchemy_url = db.get_bind().url

        return sqlalchemy_url.set(
            drivername="postgresql"
        ).render_as_string(hide_password=False)

    finally:
        db_generator.close()


def start_approval(graph):

    thread_id = str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    result = graph.invoke(
        {
            "question": "Please refund my subscription.",
            "approval_mode": True
        },
        config=config
    )

    # Make sure the workflow actually paused
    if "__interrupt__" not in result:
        raise RuntimeError(
            "No interrupt occurred. Check approval_mode "
            "and handoff_node() in graph.py."
        )

    print("\nApproval request saved in PostgreSQL.")
    print("THREAD_ID:", thread_id)
    print("Pending review:")
    print(result["__interrupt__"][0].value)


def resume_approval(graph, thread_id: str, decision: str):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Verify that the checkpoint exists and is pending
    state = graph.get_state(config)

    if not state.tasks or not any(
        task.interrupts for task in state.tasks
    ):
        raise ValueError(
            "No pending approval found for this thread ID."
        )

    if state.values.get("intent") != "refund_action":
        raise ValueError("This is not a refund approval.")

    result = graph.invoke(
        Command(resume=decision),
        config=config
    )

    print("\nWorkflow resumed successfully.")
    print("Intent:", result["intent"])
    print("Review decision:", result["review_decision"])
    print("Answer:", result["answer"])


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "operation",
        choices=["start", "resume"]
    )

    parser.add_argument("thread_id", nargs="?")

    parser.add_argument(
        "decision",
        nargs="?",
        choices=["approve", "reject"]
    )

    args = parser.parse_args()

    if args.operation == "resume":
        if not args.thread_id or not args.decision:
            parser.error(
                "resume requires thread_id and approve/reject"
            )

    db_url = get_checkpoint_database_url()

    with PostgresSaver.from_conn_string(db_url) as saver:

        # Create or migrate LangGraph checkpoint tables
        saver.setup()

        # Reuse the EXISTING SupportPilot workflow
        graph = workflow.compile(checkpointer=saver)

        if args.operation == "start":
            start_approval(graph)

        else:
            resume_approval(
                graph,
                args.thread_id,
                args.decision
            )


if __name__ == "__main__":
    main()