from pydantic import BaseModel
from typing import Optional, List, Dict, Any


class ConnectRequest(BaseModel):
    connection_string: str


class ConnectResponse(BaseModel):
    status: str
    session_id: str
    tables: List[str]


class SchemaResponse(BaseModel):
    tables: Dict[str, Dict[str, Any]]
    summary: str


class QueryRequest(BaseModel):
    session_id: str
    query: str


class QueryResponse(BaseModel):
    sql: str
    confidence: float
    requires_approval: bool


class ExecuteRequest(BaseModel):
    session_id: str
    sql: str
    approved: bool


class ExecuteResponse(BaseModel):
    status: str
    rows_affected: int
    data: Optional[List[Dict[str, Any]]] = None
    columns: Optional[List[str]] = None


class ErrorResponse(BaseModel):
    error: str
    message: str
    details: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class FeedbackRequest(BaseModel):
    original_query: str
    generated_sql: str
    corrected_sql: str
    feedback_type: str
    schema_summary: str = ""


class FeedbackResponse(BaseModel):
    status: str
    message: str

