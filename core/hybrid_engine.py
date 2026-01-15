import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration, logging
logging.set_verbosity_error()
import re
import os
import sys
import difflib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from core.db_connector import DatabaseConnector
    from core.nlp.sql_postprocessor import SQLPostProcessor
    from core.nlp.normalizer import SemanticNormalizer
except ImportError:
    from db_connector import DatabaseConnector
    from nlp.sql_postprocessor import SQLPostProcessor
    from nlp.normalizer import SemanticNormalizer


class HybridNLP2SQL:
    def __init__(self, model_path="trained_model", schema=None, db_uri=None):
        self.db_uri = db_uri
        self.connector = None
        self.db_schema = schema or {}
        
        if db_uri:
            self.connector = DatabaseConnector(db_uri)
            self.db_schema = self.connector.get_schema_dict()
        
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None
        self.postprocessor = SQLPostProcessor()
        self.normalizer = SemanticNormalizer()
        
        self.load_model()

    def load_model(self):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = T5ForConditionalGeneration.from_pretrained(self.model_path)
            self.model.to(self.device)
        except Exception as e:
            print(f"Could not load model from {self.model_path}: {e}")
            self.model = None

    def generate_sql(self, question):
        if not self.model:
            return None

        normalized_question = self.normalizer.normalize(question, schema=None)
        schema_str = self._get_schema_string(normalized_question)
        input_text = f"Question: {normalized_question} Schema: {schema_str}"

        input_ids = self.tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True).input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids, 
                max_length=128, 
                num_beams=5, 
                early_stopping=True
            )
        
        generated_sql = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        generated_sql = self._repair_generated_values(generated_sql, question)
        generated_sql = self.postprocessor.process(generated_sql, original_question=question)
        return generated_sql

    def _repair_generated_values(self, sql, original_question):
        sql_literals = re.findall(r"'([^']*)'", sql)
        
        for literal in sql_literals:
            words = [w.strip("',.?!") for w in original_question.split()]
            words_lower = [w.lower() for w in words]

            if literal.lower() in words_lower:
                continue
                
            best_match = difflib.get_close_matches(literal, words, n=1, cutoff=0.6)
            
            if best_match:
                match = best_match[0]
                sql = sql.replace(f"'{literal}'", f"'{match}'")
                
        return sql

    def _get_schema_string(self, question=None):
        if self.connector:
            full_schema = self.connector.get_schema_dict()
        else:
            full_schema = self.db_schema
            
        relevant_tables = []
        if question:
            q_lower = question.lower()
            for table in full_schema:
                is_match = False
                if table.lower() in q_lower:
                    is_match = True
                elif table.lower().endswith('s') and table.lower()[:-1] in q_lower:
                    is_match = True
                
                if is_match:
                    relevant_tables.append(table)
        
        target_tables = relevant_tables if relevant_tables else list(full_schema.keys())
        
        parts = []
        for table in target_tables:
            info = full_schema.get(table, {})
            
            if 'column_types' in info:
                cols = [f"{c['name']} {c['type']}" for c in info['column_types']]
                col_str = ", ".join(cols)
                parts.append(f"{table}: ({col_str})")
            else:
                cols = info.get('columns', [])
                col_str = ", ".join(cols)
                parts.append(f"{table}: ({col_str})")
            
        return " | ".join(parts)

    def parse_command(self, text):
        sql = self.generate_sql(text)
        if sql:
            return {
                'sql': sql,
                'intent': 'neural_gen',
                'confidence': 0.95
            }
        return {'sql': None, 'intent': 'unknown', 'confidence': 0.0}
