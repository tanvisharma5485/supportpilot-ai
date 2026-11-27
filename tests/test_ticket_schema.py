import pytest
from pydantic import ValidationError

from app.schemas import TicketCreate, TicketStatusUpdate


def test_create_valid_ticket():
    ticket = TicketCreate(
        customer_reference="CUST001",
        subject="Payment failed",
        description="My payment is not working"
    )

    assert ticket.priority == "medium"
    assert ticket.subject == "Payment failed"


def test_reject_invalid_priority():
    with pytest.raises(ValidationError):
        TicketCreate(
            customer_reference="CUST001",
            subject="Payment failed",
            description="Payment error",
            priority="urgent"
        )


def test_reject_empty_subject():
    with pytest.raises(ValidationError):
        TicketCreate(
            customer_reference="CUST001",
            subject="",
            description="Payment error"
        )


def test_valid_ticket_status():
    update = TicketStatusUpdate(status="resolved")
    assert update.status == "resolved"