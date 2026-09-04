from pydantic import BaseModel, Field


class ResearchResult(BaseModel):

    framework: str
    description: str
    features: list[str]
    advantages: list[str]
    limitations: list[str]
    sources: list[str]


class AnalysisResult(BaseModel):

    recommendation: str
    reasoning: str
    comparison: dict[str, str]
    confidence: float = Field(ge=0.0, le=1.0)


class UserTask(BaseModel):
    query: str


class FinalResponse(BaseModel):
    answer: str