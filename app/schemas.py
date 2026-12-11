from typing import Literal, Optional
from pydantic import BaseModel, Field, ConfigDict

class EmployeeIn(BaseModel):
    external_id: str = Field(min_length=1, max_length=64)
    gender: Literal["F", "M"]
    department: Literal["Sales", "Engineering", "HR", "Support"]
    age: int = Field(ge=18, le=70)
    job_level: int = Field(ge=1, le=5)
    tenure_years: float = Field(ge=0, le=50)
    monthly_income: float = Field(gt=0)
    overtime: int = Field(ge=0, le=1)
    satisfaction: int = Field(ge=1, le=5)
    performance: int = Field(ge=1, le=5)
    years_since_promotion: float = Field(ge=0, le=40)
    distance_km: float = Field(ge=0, le=500)
    num_prev_companies: int = Field(ge=0, le=30)
    training_hours: float = Field(ge=0, le=500)
    remote_days: int = Field(ge=0, le=5)

class EmployeeOut(EmployeeIn):
    model_config = ConfigDict(from_attributes=True)
    id: int

class Driver(BaseModel):
    feature: str; value: float | str; impact: float; direction: str

class Recommendation(BaseModel):
    action: str; risk_reduction: float

class PredictionOut(BaseModel):
    risk: float; band: str; flagged: bool; model_version: str
    drivers: list[Driver]; recommendations: list[Recommendation]

class InterventionIn(BaseModel):
    employee_id: int
    action: str = Field(min_length=1, max_length=128)
    owner: Optional[str] = None; notes: Optional[str] = None; expected_reduction: Optional[float] = None

class InterventionPatch(BaseModel):
    status: Optional[Literal["proposed", "in_progress", "done", "dismissed"]] = None
    owner: Optional[str] = None; notes: Optional[str] = None

class InterventionOut(InterventionIn):
    model_config = ConfigDict(from_attributes=True)
    id: int; status: str
