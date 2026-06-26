from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routes import router
from app.web import router as web_router
from src.utils.logger import configure_logging
from pathlib import Path


def create_app() -> FastAPI:
    configure_logging()
    app = FastAPI(
        title="Stress Detection System",
        version="1.0.0",
        description="Web-based stress detection using biosignal data and machine learning.",
    )
    app.mount("/static", StaticFiles(directory=str(Path(__file__).resolve().parents[1] / "app" / "static")), name="static")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    app.include_router(web_router)
    return app
