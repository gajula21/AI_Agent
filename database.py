import os
from datetime import datetime
from sqlalchemy import create_engine, Column, String, JSON, DateTime, Boolean, Integer, Text
from sqlalchemy.orm import declarative_base, sessionmaker


DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./medicare_agent_v2.db")

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


class Conversation(Base):
    """
    NEW SCHEMA - One row per conversation
    This single table holds all conversation data.
    """
    __tablename__ = "conversations"

    session_id = Column(String, primary_key=True)
    phone_number = Column(String, index=True, nullable=True)
    started_at = Column(DateTime, default=datetime.utcnow)
    ended_at = Column(DateTime, nullable=True)
    status = Column(String, default="active") # e.g., active, completed, transferred, error

    # Patient Data (in same row)
    customer_name = Column(String, nullable=True)
    ethnicity = Column(String, nullable=True)
    height = Column(String, nullable=True)
    weight = Column(String, nullable=True)
    immune_conditions = Column(JSON, nullable=True)
    neuro_conditions = Column(JSON, nullable=True)
    cancer_history = Column(JSON, nullable=True)
    last_visit_date = Column(String, nullable=True)
    can_make_decisions = Column(Boolean, nullable=True)
    interested = Column(Boolean, nullable=True)

    # Conversation (stored as structured JSON)
    conversation_json = Column(JSON, nullable=True)  # All Q&A pairs
    total_turns = Column(Integer, default=0)

    # Quick access to first exchange
    greeting = Column(Text, nullable=True)
    first_user_response = Column(Text, nullable=True)

def create_db_and_tables():
    """Initializes the database and creates tables."""
    try:
        Base.metadata.create_all(bind=engine)
        print("✓ Database tables created successfully (or already exist).")
    except Exception as e:
        print(f"✗ Error creating database tables: {e}")
        print("  Please check your DATABASE_URL environment variable or file permissions.")