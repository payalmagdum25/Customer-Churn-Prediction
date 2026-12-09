from fastapi import APIRouter, Request, HTTPException

router = APIRouter()

@router.get("/model/info")
def get_model_info(request: Request):

    metadata = request.app.state.model_metadata

    if metadata is None:
        raise HTTPException(
            status_code=503, detail="Model information is not available."
        )

    return {
        "model_type": metadata["model_type"],
        "training_date": metadata["training_date"],
        "features_used": metadata["features_used"],
        "validation_metrics": metadata["validation_metrics"],
    }
