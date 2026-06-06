from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Optional
from enum import Enum


class ScenarioName(str, Enum):
    OPTIMISTIC = "optimistic"
    BASELINE = "baseline"
    PESSIMISTIC = "pessimistic"


class Asset(BaseModel):
    name: str
    expected_returns: Dict[ScenarioName, float]
    risk_volatility: float = Field(ge=0.0, description="Standard deviation")

    @field_validator("expected_returns")
    @classmethod
    def validate_returns(cls, v: Dict) -> Dict:
        for scenario, ret in v.items():
            if ret < -1.0:
                raise ValueError(f"Return cannot be less than -100%, got {ret}")
        return v


class Scenario(BaseModel):
    name: ScenarioName
    probability: float = Field(ge=0.0, le=1.0)
    description: str = ""


class Constraints(BaseModel):
    min_weight: float = Field(ge=0.0, le=1.0)
    max_weight: float = Field(ge=0.0, le=1.0)
    sum_weights: float = 1.0
    target_return: float = Field(ge=-1.0, le=2.0)
    max_single_weight: float = Field(ge=0.0, le=1.0)

    @field_validator("max_weight")
    @classmethod
    def max_ge_min(cls, v: float, info) -> float:
        min_w = info.data.get("min_weight", 0)
        if v < min_w:
            raise ValueError(f"max_weight ({v}) must be >= min_weight ({min_w})")
        return v


class PortfolioResult(BaseModel):
    weights: List[float]
    expected_return: float
    risk: float
    sharpe_ratio: float
    scenario_returns: Dict[str, float]
    optimal_strategy_index: int
    criterion_used: str
    alpha: Optional[float] = None


class OptimizationResult(BaseModel):
    success: bool
    weights: List[float]
    expected_return: float
    risk: float
    sharpe_ratio: float
    message: str = ""