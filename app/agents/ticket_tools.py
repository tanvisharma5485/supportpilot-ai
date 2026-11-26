from sqlalchemy import text
from app.database import get_db

from app.schemas import TicketCreate

def get_ticket_status(ticket_id: int) -> dict | None:
    """
    Retrieve a ticket's status and priority
    from the existing PostgreSQL tickets table.
    """

    db_generator = get_db()
    db = next(db_generator)

    try:
        query = text("""
            SELECT
                ticket_id,
                status,
                priority
            FROM tickets
            WHERE ticket_id = :ticket_id
        """)

        row = db.execute(
            query,
            {"ticket_id": ticket_id}
        ).mappings().one_or_none()

        if row is None:
            return None

        return dict(row)

    finally:
        db_generator.close()


def create_support_ticket(
    customer_reference: str,
    subject: str,
    description: str,
    priority: str = "medium"
) -> dict:
    """
    Validate ticket details and create a support ticket
    in PostgreSQL.
    """

    # Validate input using our existing Pydantic schema
    ticket = TicketCreate(
        customer_reference=customer_reference,
        subject=subject,
        description=description,
        priority=priority
    )

    db_generator = get_db()
    db = next(db_generator)

    try:
        query = text("""
            INSERT INTO tickets (
                customer_reference,
                subject,
                description,
                priority
            )
            VALUES (
                :customer_reference,
                :subject,
                :description,
                :priority
            )
            RETURNING
                ticket_id,
                customer_reference,
                subject,
                priority,
                status
        """)

        result = db.execute(
            query,
            ticket.model_dump()
        )

        new_ticket = dict(
            result.mappings().one()
        )

        db.commit()

        return new_ticket

    except Exception:
        db.rollback()
        raise

    finally:
        db_generator.close()
