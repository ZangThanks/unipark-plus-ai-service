from fastapi import APIRouter, Depends, HTTPException, UploadFile

from app.api.v1.deps import get_recognition_service
from app.schemas.plate import PlateRecognitionResponse
from app.services.detector import DetectorUnavailableError
from app.services.recognition_service import PlateRecognitionService

router = APIRouter()


@router.post("/plate/recognize", response_model=PlateRecognitionResponse)
async def recognize_plate(
    image: UploadFile,
    service: PlateRecognitionService = Depends(get_recognition_service),
) -> PlateRecognitionResponse:
    raw_bytes = await image.read()

    try:
        result = service.recognize(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DetectorUnavailableError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return PlateRecognitionResponse.from_result(result)
