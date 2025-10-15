from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional

class PredictRequest(BaseModel):
    abtest: Optional[Literal['control', 'test']] = None
    gearbox: Optional[Literal['automatik', 'manuell']] = None
    notRepairedDamage: Optional[Literal['andere', 'ja', 'nein']] = None
    age: Optional[float] = Field(None, ge=6, le=50)
    powerPS: Optional[int] = Field(None, ge=60, le=630)
    kilometer: Optional[int] = Field(None, ge=5_000, le=150_000)
    monthOfRegistration: Optional[int] = Field(None, ge=1, le=12)
    vehicleType: Optional[str] = None
    model: Optional[str] = None
    fuelType: Optional[str] = None
    brand: Optional[str] = None
    

class PredictResponse(BaseModel):
    price: int
    warnings: list[str] = Field(default_factory=list)