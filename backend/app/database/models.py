from datetime import datetime, timezone
from sqlalchemy import Column, Integer, Float, String, Text, DateTime
from app.database.database import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)

    customer_input = Column(Text, nullable=False)

    churn_probability = Column(Float, nullable=False)

    churn_prediction = Column(String(10), nullable=False)

    model_version = Column(String(100), nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
