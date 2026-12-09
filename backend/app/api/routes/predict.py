import json
import logging

from fastapi import APIRouter, HTTPException, Request, Depends
from sqlalchemy.orm import Session

from app.schemas.customer import CustomerInput
from app.services.prediction_service import predict_churn
from app.database.database import get_db
from app.database.models import Prediction

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/predict")
def predict_customer(
    customer: CustomerInput, request: Request, db: Session = Depends(get_db)
):
    model = request.app.state.model
    metadata = request.app.state.model_metadata

    if model is None or metadata is None:
        raise HTTPException(
            status_code=503, detail="Machine learning model is not available."
        )

    try:
        # Generate prediction
        result = predict_churn(customer, model, metadata)

        # Store prediction in SQLite
        prediction_record = Prediction(
            customer_input=json.dumps(customer.model_dump(), ensure_ascii=False),
            churn_probability=result["churn_probability"],
            churn_prediction=result["churn_prediction"],
            model_version=result["model_version"],
        )

        db.add(prediction_record)
        db.commit()

        logger.info("Prediction saved to database.")

        return result

    except Exception:
        db.rollback()
        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500, detail="Unable to generate or store churn prediction."
        )
