import sys
import os
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import APIRouter, HTTPException
import json
from datetime import datetime
from app.schemas import (
    ConnectRequest, ConnectResponse,
    SchemaResponse,
    QueryRequest, QueryResponse,
    ExecuteRequest, ExecuteResponse,
    ErrorResponse, HealthResponse,
    FeedbackRequest, FeedbackResponse
)
from app.session_manager import session_manager
from core.nlp.normalizer import normalizer

router = APIRouter()

engine_instance = None


def get_engine():
    global engine_instance
    if engine_instance is None:
        try:
            from core.hybrid_engine import HybridNLP2SQL
            engine_instance = HybridNLP2SQL(model_path="trained_model")
        except Exception as e:
            print(f"Warning: Could not load engine: {e}")
            engine_instance = None
    return engine_instance


@router.get("/health", response_model=HealthResponse)
async def health_check():
    engine = get_engine()
    return HealthResponse(
        status="healthy",
        model_loaded=engine is not None and engine.model is not None
    )


@router.post("/connect", response_model=ConnectResponse)
async def connect_database(request: ConnectRequest):
    try:
        session_id, connector = session_manager.create_session(request.connection_string)
        tables = session_manager.get_tables(session_id)
        
        return ConnectResponse(
            status="connected",
            session_id=session_id,
            tables=tables
        )
    except Exception as e:
        print(f"Error in connect_database: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/schema/{session_id}", response_model=SchemaResponse)
async def get_schema(session_id: str):
    connector = session_manager.get_session(session_id)
    if not connector:
        raise HTTPException(status_code=404, detail="Session not found")
    
    schema = session_manager.get_cached_schema(session_id)
    summary = connector.get_schema_summary()
    
    return SchemaResponse(
        tables=schema,
        summary=summary
    )


@router.post("/query", response_model=QueryResponse)
async def generate_query(request: QueryRequest):
    connector = session_manager.get_session(request.session_id)
    if not connector:
        raise HTTPException(status_code=404, detail="Session not found")
    
    normalized_query = normalizer.normalize(request.query)
    
    engine = get_engine()
    if engine:
        engine.connector = connector
        engine.db_schema = session_manager.get_cached_schema(request.session_id)
        schema_summary = connector.get_schema_summary()
    else:
        schema_summary = "No Schema (Engine not loaded)"

    sql = None
    confidence = 0.0
    
    if engine and engine.model:
        sql = engine.generate_sql(normalized_query)
        confidence = 0.95
    
    if not sql:
        sql = generate_fallback_sql(normalized_query, session_manager.get_cached_schema(request.session_id))
        confidence = 0.7
    
    print("-" * 50)
    print(f"User Input:       {request.query}")
    print(f"Schema:           {schema_summary}")
    print(f"Normalized Input: {normalized_query}")
    print(f"Result (SQL):     {sql}")
    print("-" * 50)

    return QueryResponse(
        sql=sql,
        confidence=confidence,
        requires_approval=True
    )


def generate_fallback_sql(query: str, schema: dict) -> str:
    query_lower = query.lower()
    
    table_name = None
    for table in schema.keys():
        if table.lower() in query_lower or table.lower()[:-1] in query_lower:
            table_name = table
            break
    
    if not table_name and schema:
        table_name = list(schema.keys())[0]
    
    if 'insert' in query_lower or 'add' in query_lower or 'create' in query_lower:
        return f"INSERT INTO {table_name} () VALUES ()"
    
    where_clause = ""
    
    gt_match = re.search(r'>\s*(\d+)', query_lower)
    lt_match = re.search(r'<\s*(\d+)', query_lower)
    
    if gt_match:
        columns = schema.get(table_name, {}).get('columns', [])
        numeric_col = next((c for c in columns if c in ['age', 'price', 'salary', 'quantity', 'amount']), columns[0] if columns else 'id')
        where_clause = f" WHERE {numeric_col} > {gt_match.group(1)}"
    elif lt_match:
        columns = schema.get(table_name, {}).get('columns', [])
        numeric_col = next((c for c in columns if c in ['age', 'price', 'salary', 'quantity', 'amount']), columns[0] if columns else 'id')
        where_clause = f" WHERE {numeric_col} < {lt_match.group(1)}"
    
    return f"SELECT * FROM {table_name}{where_clause}"


@router.post("/execute", response_model=ExecuteResponse)
async def execute_query(request: ExecuteRequest):
    if not request.approved:
        raise HTTPException(status_code=400, detail="Query not approved")
    
    connector = session_manager.get_session(request.session_id)
    if not connector:
        raise HTTPException(status_code=404, detail="Session not found")
    
    try:
        result = connector.execute_query(request.sql)
        
        if isinstance(result, dict):
            if "error" in result:
                print(f"Database Execution Error: {result['error']}")
                raise HTTPException(status_code=400, detail=result["error"])
            
            return ExecuteResponse(
                status="success",
                rows_affected=result.get("rows_affected", 0),
                data=None,
                columns=None
            )
        
        if result:
            columns = list(result[0]._mapping.keys()) if hasattr(result[0], '_mapping') else [f"col_{i}" for i in range(len(result[0]))]
            data = [dict(row._mapping) if hasattr(row, '_mapping') else dict(zip(columns, row)) for row in result]
            
            return ExecuteResponse(
                status="success",
                rows_affected=len(data),
                data=data,
                columns=columns
            )
        
        return ExecuteResponse(
            status="success",
            rows_affected=0,
            data=[],
            columns=[]
        )
        
    except Exception as e:
        print(f"Error in execute_query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


FEEDBACK_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'user_feedback.json')


@router.post("/feedback", response_model=FeedbackResponse)
async def save_feedback(request: FeedbackRequest):
    try:
        os.makedirs(os.path.dirname(FEEDBACK_FILE), exist_ok=True)
        
        feedback_data = []
        if os.path.exists(FEEDBACK_FILE):
            with open(FEEDBACK_FILE, 'r', encoding='utf-8') as f:
                feedback_data = json.load(f)
        
        entry = {
            "question": request.original_query,
            "generated_sql": request.generated_sql,
            "sql": request.corrected_sql,
            "feedback_type": request.feedback_type,
            "schema": request.schema_summary,
            "timestamp": datetime.now().isoformat()
        }
        
        feedback_data.append(entry)
        
        with open(FEEDBACK_FILE, 'w', encoding='utf-8') as f:
            json.dump(feedback_data, f, indent=2, ensure_ascii=False)
        
        print(f"Feedback saved: {request.feedback_type} - {request.original_query}")
        
        return FeedbackResponse(
            status="success",
            message=f"Feedback saved ({len(feedback_data)} total entries)"
        )
        
    except Exception as e:
        print(f"Error saving feedback: {e}")
        raise HTTPException(status_code=500, detail=str(e))
