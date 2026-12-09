import logging
from fastapi import APIRouter, HTTPException, Request
from app.ml.training import train_and_save_model
from app.services.model_service import load_model_artifacts

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/train")
def train_model(request: Request):

    try:
        # Retrain and save the model
        metadata = train_and_save_model()

        # Load the newly trained model
        model, updated_metadata = load_model_artifacts()

        # Replace the active model
        request.app.state.model = model
        request.app.state.model_metadata = updated_metadata

        logger.info("Model retrained and replaced successfully.")

        return {
            "message": "Model trained successfully.",
            "model_version": updated_metadata["model_version"],
            "model_type": updated_metadata["model_type"],
            "training_records": updated_metadata["training_records"],
            "validation_metrics": updated_metadata["validation_metrics"]
        }

    except Exception:
        logger.exception("Model training failed.")

        raise HTTPException(
            status_code=500,
            detail="Model training failed."
        )
