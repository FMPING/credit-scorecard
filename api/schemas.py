"""
schemas.py
----------
Pydantic models for request validation and response serialisation.

Input validation ensures the API rejects impossible values before
they reach the model — the same domain rules we applied in preprocessing.
"""

from pydantic import BaseModel, Field, field_validator
from typing import Literal


class ScoringRequest(BaseModel):
    """
    Raw applicant features — mirrors the GMSC dataset schema.
    All validation rules reflect domain knowledge from the EDA.
    """
    revolving_utilization: float = Field(
        ..., ge=0.0, le=1.0,
        description="Revolving credit utilisation rate (0–1)"
    )
    age: int = Field(
        ..., ge=18, le=100,
        description="Applicant age in years"
    )
    number_of_time_30_59_days_past_due: int = Field(
        ..., ge=0, le=10,
        description="Number of 30-59 day late payments (capped at 10)"
    )
    debt_ratio: float = Field(
        ..., ge=0.0,
        description="Monthly debt payments / monthly income"
    )
    monthly_income: float = Field(
        ..., ge=0.0,
        description="Gross monthly income in USD"
    )
    number_of_open_credit_lines: int = Field(
        ..., ge=0,
        description="Number of open credit lines and loans"
    )
    number_of_times_90_days_late: int = Field(
        ..., ge=0, le=10,
        description="Number of 90+ day late payments (capped at 10)"
    )
    number_real_estate_loans: int = Field(
        ..., ge=0,
        description="Number of real estate loans or lines"
    )
    number_of_time_60_89_days_past_due: int = Field(
        ..., ge=0, le=10,
        description="Number of 60-89 day late payments (capped at 10)"
    )
    number_of_dependents: int = Field(
        ..., ge=0,
        description="Number of dependents (excluding applicant)"
    )

    model_config = {"json_schema_extra": {
        "example": {
            "revolving_utilization": 0.35,
            "age": 42,
            "number_of_time_30_59_days_past_due": 0,
            "debt_ratio": 0.28,
            "monthly_income": 6500.0,
            "number_of_open_credit_lines": 8,
            "number_of_times_90_days_late": 0,
            "number_real_estate_loans": 1,
            "number_of_time_60_89_days_past_due": 0,
            "number_of_dependents": 2,
        }
    }}


class ScoringResponse(BaseModel):
    """Scorecard output returned to the caller."""
    score:    int   = Field(..., description="Credit score (300–850)")
    pd:       float = Field(..., description="Probability of default (0–1)")
    decision: Literal["APPROVE", "REVIEW", "DECLINE"] = Field(
        ..., description="Underwriting decision based on score bands"
    )
    score_band: str = Field(..., description="Human-readable score band")