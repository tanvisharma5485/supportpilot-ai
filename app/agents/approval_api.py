import hmac
import os

from typing import Any, Literal
from uuid import uuid4, UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from sqlalchemy import text

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command

from app.database import get_db
from app.agents.graph import workflow, classify_intent
from app.agents.persistent_approval import (
    get_checkpoint_database_url
)


# ---------------------------------------------------
# 1. Router configuration
# ---------------------------------------------------

router = APIRouter(
    prefix="/approvals",
    tags=["Human Approval - Development"]
)

reviewer_key_header = APIKeyHeader(
    name="X-Reviewer-Key",
    auto_error=False
)


# ---------------------------------------------------
# 2. Development reviewer authentication
# ---------------------------------------------------

def require_reviewer_key(
    provided_key: str | None = Depends(reviewer_key_header)
):
    expected_key = os.getenv("SUPPORTPILOT_REVIEWER_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="Reviewer API is not configured"
        )

    if not provided_key or not hmac.compare_digest(
        provided_key,
        expected_key
    ):
        raise HTTPException(
            status_code=403,
            detail="Invalid reviewer key"
        )


# ---------------------------------------------------
# 3. NEW: Save approval decision in PostgreSQL
# ---------------------------------------------------

def save_approval_audit(
    thread_id: UUID,
    decision: str
):
    """
    Store a completed human approval decision
    in the approval_audit PostgreSQL table.
    """

    db_generator = get_db()
    db = next(db_generator)

    try:
        query = text("""
            INSERT INTO approval_audit (
                thread_id,
                decision,
                reviewer_source
            )
            VALUES (
                CAST(:thread_id AS UUID),
                :decision,
                'development_api_key'
            )
            ON CONFLICT (thread_id) DO NOTHING
        """)

        db.execute(
            query,
            {
                "thread_id": str(thread_id),
                "decision": decision
            }
        )

        # Verify the stored decision matches LangGraph
        stored_decision = db.execute(
            text("""
                SELECT decision
                FROM approval_audit
                WHERE thread_id = CAST(:thread_id AS UUID)
            """),
            {"thread_id": str(thread_id)}
        ).scalar_one()

        if stored_decision != decision:
            raise HTTPException(
                status_code=409,
                detail="Approval audit conflicts with workflow decision"
            )

        db.commit()

    except Exception:
        db.rollback()
        raise

    finally:
        db_generator.close()


# ---------------------------------------------------
# 4. Start refund review schemas
# ---------------------------------------------------

class StartRefundReviewRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000
    )


class StartRefundReviewResponse(BaseModel):
    thread_id: str
    status: Literal["pending"]
    review_request: dict[str, Any]


# ---------------------------------------------------
# 5. Start a human approval workflow
# ---------------------------------------------------

@router.post(
    "/refunds",
    response_model=StartRefundReviewResponse,
    dependencies=[Depends(require_reviewer_key)]
)
def start_refund_review(
    request: StartRefundReviewRequest
):

    # Step 1: Verify this is a refund action
    classification = classify_intent({
        "question": request.question
    })

    if classification["intent"] != "refund_action":
        raise HTTPException(
            status_code=422,
            detail="An explicit refund action request is required"
        )

    # Step 2: Generate a unique workflow ID
    thread_id = str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Step 3: Connect to PostgreSQL checkpoint storage
    database_url = get_checkpoint_database_url()

    with PostgresSaver.from_conn_string(
        database_url
    ) as saver:

        saver.setup()

        graph = workflow.compile(
            checkpointer=saver
        )

        # Step 4: Start the workflow
        result = graph.invoke(
            {
                "question": request.question,
                "approval_mode": True
            },
            config=config
        )

        # Step 5: Ensure workflow paused
        if "__interrupt__" not in result:
            raise HTTPException(
                status_code=500,
                detail="Approval workflow did not pause"
            )

        review_request = result["__interrupt__"][0].value

    # Step 6: Return pending approval details
    return StartRefundReviewResponse(
        thread_id=thread_id,
        status="pending",
        review_request=review_request
    )


# ---------------------------------------------------
# 6. Reviewer decision schemas
# ---------------------------------------------------

class RefundReviewDecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]


class RefundReviewDecisionResponse(BaseModel):
    thread_id: str
    status: Literal["approved", "rejected"]
    answer: str


# ---------------------------------------------------
# 7. Approve or reject a refund request
# ---------------------------------------------------

@router.post(
    "/refunds/{thread_id}/decision",
    response_model=RefundReviewDecisionResponse,
    dependencies=[Depends(require_reviewer_key)]
)
def decide_refund_review(
    thread_id: UUID,
    request: RefundReviewDecisionRequest
):

    # Step 1: Identify the existing workflow
    config = {
        "configurable": {
            "thread_id": str(thread_id)
        }
    }

    database_url = get_checkpoint_database_url()

    with PostgresSaver.from_conn_string(
        database_url
    ) as saver:

        graph = workflow.compile(
            checkpointer=saver
        )

        # Step 2: Read saved workflow state
        state = graph.get_state(config)

        if not state.values:
            raise HTTPException(
                status_code=404,
                detail="Approval request not found"
            )

        # Step 3: Verify the workflow type
        if state.values.get("intent") != "refund_action":
            raise HTTPException(
                status_code=422,
                detail="Not a refund approval request"
            )

        # Step 4: Verify the workflow is still pending
        is_pending = any(
            task.interrupts
            for task in state.tasks
        )

        if not is_pending:

            saved_decision = state.values.get(
                "review_decision"
            )

            expected_decision = {
                "approve": "approved",
                "reject": "rejected"
            }[request.decision]

            # Reject attempts to change a completed decision
            if saved_decision != expected_decision:
                raise HTTPException(
                    status_code=409,
                    detail="Approval is not pending"
                )

            # Retry audit persistence without resuming LangGraph
            save_approval_audit(
                thread_id=thread_id,
                decision=saved_decision
            )

            return RefundReviewDecisionResponse(
                thread_id=str(thread_id),
                status=saved_decision,
                answer=state.values.get("answer", "")
            )

        # Step 5: Resume LangGraph using reviewer decision
        result = graph.invoke(
            Command(resume=request.decision),
            config=config
        )

        # Step 6: Check for any remaining interrupts
        if "__interrupt__" in result:
            raise HTTPException(
                status_code=409,
                detail="Workflow is still waiting for review"
            )

        # Step 7: Validate the completed decision
        review_decision = result.get("review_decision")

        if review_decision not in ("approved", "rejected"):
            raise HTTPException(
                status_code=409,
                detail="Approval did not complete successfully"
            )

        # ------------------------------------------------
        # Step 8: NEW - Store decision in approval_audit
        # ------------------------------------------------

        save_approval_audit(
            thread_id=thread_id,
            decision=review_decision
        )

        # Step 9: Return successful decision
        return RefundReviewDecisionResponse(
            thread_id=str(thread_id),
            status=review_decision,
            answer=result["answer"]
        )
