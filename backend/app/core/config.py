
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):

    APP_NAME: str = "Customer Churn Prediction API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    DATABASE_PATH: str = str(
        BASE_DIR / "data" / "churn_predictions.db"
    )

    MODEL_PATH: str = str(
        BASE_DIR / "artifacts" / "churn_model.joblib"
    )

    METADATA_PATH: str = str(
        BASE_DIR / "artifacts" / "model_metadata.json"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
