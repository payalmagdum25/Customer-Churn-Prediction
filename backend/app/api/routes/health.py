from fastapi import APIRouter, Request

router = APIRouter()

@router.get("/health")
def health_check(request: Request):

    model_loaded = (
        request.app.state.model is not None
    )

    return {
        "status": "ok",
        "model_loaded": model_loaded
    }
