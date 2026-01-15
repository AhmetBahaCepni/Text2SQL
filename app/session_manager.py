import uuid
from typing import Dict, Optional
from core.db_connector import DatabaseConnector


class SessionManager:
    def __init__(self):
        self.sessions: Dict[str, DatabaseConnector] = {}
        self.schema_cache: Dict[str, Dict] = {}
    
    def create_session(self, connection_string: str) -> tuple[str, DatabaseConnector]:
        session_id = str(uuid.uuid4())
        connector = DatabaseConnector(connection_string)
        
        if connector.engine is None:
            raise ConnectionError("Failed to connect to database")
        
        self.sessions[session_id] = connector
        self.schema_cache[session_id] = connector.get_schema_dict()
        
        return session_id, connector
    
    def get_session(self, session_id: str) -> Optional[DatabaseConnector]:
        return self.sessions.get(session_id)
    
    def get_cached_schema(self, session_id: str) -> Optional[Dict]:
        return self.schema_cache.get(session_id)
    
    def remove_session(self, session_id: str) -> bool:
        if session_id in self.sessions:
            del self.sessions[session_id]
            if session_id in self.schema_cache:
                del self.schema_cache[session_id]
            return True
        return False
    
    def get_tables(self, session_id: str) -> list:
        schema = self.schema_cache.get(session_id, {})
        return list(schema.keys())


session_manager = SessionManager()
