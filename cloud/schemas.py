
from pydantic import BaseModel, Field
from typing import Optional


class MeasurementUpload(BaseModel):
    source_measurement_id: int = Field(gt=0)
    sample_id: Optional[str] = None
    classroom_id: str
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    light: Optional[float] = None
    potentiometer: Optional[float] = None

    quality_status: str
    issues: list[str] = Field(default_factory=list)
    timestamp_ms: Optional[int] = None
    received_at: Optional[str] = None
    processed_at: Optional[str] = None
