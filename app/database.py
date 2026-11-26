import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing")

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False
)


def get_db():
    with SessionLocal() as db:
        yield db


def init_db():
    query = text("""
        CREATE TABLE IF NOT EXISTS tickets (
            ticket_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            customer_reference VARCHAR(50) NOT NULL,
            subject VARCHAR(200) NOT NULL,
            description TEXT NOT NULL,

            priority VARCHAR(10) NOT NULL DEFAULT 'medium'
                CHECK (priority IN ('low', 'medium', 'high')),

            status VARCHAR(20) NOT NULL DEFAULT 'open'
                CHECK (status IN ('open', 'in_progress', 'resolved')),

            created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)

    with engine.begin() as connection:
        connection.execute(query)


if __name__ == "__main__":
    init_db()

    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT COUNT(*) FROM tickets")
        )
        print("Database connected successfully!")
        print("Total tickets:", result.scalar_one())