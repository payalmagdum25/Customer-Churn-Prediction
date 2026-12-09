import json
from pathlib import Path
import joblib
from app.core.config import settings


def load_model_artifacts():

    model_path = Path(settings.MODEL_PATH)
    metadata_path = Path(settings.METADATA_PATH)

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")

    # Load trained ML model
    model = joblib.load(model_path)

    # Load model metadata
    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata
