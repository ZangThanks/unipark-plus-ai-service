from fastapi import APIRouter

from app.api.v1.endpoints import face, health, parking, plate

api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(plate.router, prefix="/api/v1", tags=["plate"])
api_router.include_router(face.router, prefix="/api/v1", tags=["face"])
api_router.include_router(parking.router, prefix="/api/v1", tags=["parking"])
