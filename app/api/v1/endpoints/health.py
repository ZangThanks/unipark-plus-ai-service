from fastapi import APIRouter, Depends

from app.api.v1.deps import is_face_model_loaded, is_model_loaded, is_parking_model_available
from app.schemas.plate import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check(
    model_loaded: bool = Depends(is_model_loaded),
    face_model_loaded: bool = Depends(is_face_model_loaded),
    parking_model_available: bool = Depends(is_parking_model_available),
) -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=model_loaded,
        face_model_loaded=face_model_loaded,
        parking_model_available=parking_model_available,
    )
