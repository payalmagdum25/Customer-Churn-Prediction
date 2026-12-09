import json

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.database.models import Prediction

router = APIRouter()

@router.get("/predictions")
def get_prediction_history(
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db)
):
    predictions = (
        db.query(Prediction)
        .order_by(
            Prediction.created_at.desc(),
            Prediction.id.desc()
        )
        .limit(limit)
        .all()
    )

    return [
        {
            "id": prediction.id,
            "customer_input": json.loads(prediction.customer_input),
            "churn_probability": prediction.churn_probability,
            "churn_prediction": prediction.churn_prediction,
            "model_version": prediction.model_version,
            "created_at": prediction.created_at.isoformat()
        }
        for prediction in predictions
    ]
