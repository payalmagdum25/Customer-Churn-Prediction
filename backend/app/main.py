import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.services.model_service import load_model_artifacts

from app.database.database import Base, engine
from app.database import models

from app.api.routes import health, predict, history, model_info, train

from fastapi.middleware.cors import CORSMiddleware

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize the database and load the ML model
    when the application starts.
    """

    app.state.model = None
    app.state.model_metadata = None

    # Create database tables
    Base.metadata.create_all(bind=engine)

    try:
        model, metadata = load_model_artifacts()

        app.state.model = model
        app.state.model_metadata = metadata

        logger.info("Application started with ML model.")

    except Exception:
        logger.exception(
            "Model could not be loaded. Prediction endpoints will be unavailable."
        )

    yield

    logger.info("Application shutting down.")


# Initialize FastAPI application
app = FastAPI(
    title=settings.APP_NAME,
    description="API for predicting customer churn risk.",
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Register API routes
app.include_router(health.router)
app.include_router(predict.router)
app.include_router(history.router)
app.include_router(model_info.router)
app.include_router(train.router)


@app.get("/")
def root():
    return {"message": f"{settings.APP_NAME} is running", "docs": "/docs"}
