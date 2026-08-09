from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", protected_namespaces=())

    detector_backend: str = "roboflow"  # "roboflow" | "local"

    model_path: str = "models/plate_detector.pt"

    roboflow_api_key: str = ""
    roboflow_model_id: str = ""  # "workspace/project/version"
    roboflow_api_url: str = "https://serverless.roboflow.com"

    detection_confidence_threshold: float = 0.5
    ocr_lang: str = "en"
    allowed_origins: str = "http://localhost:3000"
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def allowed_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
