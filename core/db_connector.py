from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from typing import Dict, List, Optional
import os
import re

class DatabaseConnector:
    def __init__(self, uri: str):
        self.uri = uri
        self.engine: Optional[Engine] = None
        self.inspector = None
        self.connect()

    def connect(self):
        try:
            if self.uri.startswith('sqlite:///'):
                db_path = self.uri.replace('sqlite:///', '')
                if db_path != ':memory:' and not os.path.exists(db_path):
                    raise FileNotFoundError(f"Database file not found: {db_path}")
            
            self.engine = create_engine(self.uri)
            self.inspector = inspect(self.engine)
            
            tables = self.inspector.get_table_names()
            if len(tables) == 0:
                raise ValueError("Database has no tables")
                
        except Exception as e:
            print(f"Connection failed: {e}")
            self.engine = None
            raise

    def get_schema_summary(self) -> str:
        if not self.engine:
            return ""

        tables = self.inspector.get_table_names()
        schema_parts = []
        
        for table in tables:
            columns = self.inspector.get_columns(table)
            col_names = [col['name'] for col in columns]
            schema_parts.append(f"{table}({', '.join(col_names)})")
            
        return " | ".join(schema_parts)

    def get_schema_dict(self) -> Dict[str, Dict]:
        if not self.engine:
            return {}

        schema = {}
        tables = self.inspector.get_table_names()
        
        for table in tables:
            columns = self.inspector.get_columns(table)
            pk = self.inspector.get_pk_constraint(table)
            
            col_defs = []
            for col in columns:
                col_type = str(col['type']).upper()
                if 'INT' in col_type:
                    simple_type = 'INT'
                elif 'CHAR' in col_type or 'TEXT' in col_type or 'STRING' in col_type:
                    simple_type = 'TEXT'
                elif 'BOOL' in col_type:
                    simple_type = 'BOOLEAN'
                elif 'REAL' in col_type or 'FLOAT' in col_type or 'NUMERIC' in col_type:
                    simple_type = 'REAL'
                else:
                    simple_type = 'TEXT'
                
                col_defs.append({'name': col['name'], 'type': simple_type})

            schema[table] = {
                'columns': [col['name'] for col in columns],
                'column_types': col_defs,
                'primary_key': pk['constrained_columns'][0] if pk['constrained_columns'] else None
            }
            
        return schema

    def execute_query(self, sql: str):
        if not self.engine:
            return None
        
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(sql))
                conn.commit()
                
                if result.returns_rows:
                    return result.fetchall()
                else:
                    return {"rows_affected": result.rowcount, "message": "Executed successfully"}
        except Exception as e:
            return {"error": str(e)}
