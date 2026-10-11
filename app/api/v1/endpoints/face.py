from fastapi import APIRouter, Depends, HTTPException, UploadFile

from app.api.v1.deps import get_face_service
from app.schemas.face import FaceAnalysisResponse, FaceVerifyRequest, FaceVerifyResponse
from app.services.face import FaceService

router = APIRouter()


@router.post("/face/analyze", response_model=FaceAnalysisResponse)
async def analyze_face(
    image: UploadFile,
    service: FaceService = Depends(get_face_service),
) -> FaceAnalysisResponse:
    raw_bytes = await image.read()
    try:
        result = service.analyze(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return FaceAnalysisResponse(
        ok=result.ok,
        face_count=result.face_count,
        reason=result.reason,
        score=result.score,
        bbox=result.bbox,
        sharpness=result.sharpness,
        brightness=result.brightness,
        embedding=result.embedding,
        face_image=result.face_image,
        annotated_image=result.annotated_image,
        processing_time_ms=result.processing_time_ms,
    )


@router.post("/face/verify", response_model=FaceVerifyResponse)
def verify_face(
    payload: FaceVerifyRequest,
    service: FaceService = Depends(get_face_service),
) -> FaceVerifyResponse:
    try:
        result = service.verify(payload.embedding_a, payload.embedding_b)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return FaceVerifyResponse(score=result.score, threshold=result.threshold, matched=result.matched)
