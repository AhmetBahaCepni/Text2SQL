import json
import os
import re
import random
from typing import List, Dict, Tuple
from datasets import load_dataset

class DatasetLoader:
    def __init__(self):
        self.data = []
        self.hf_dataset = None
    
    def convert_schema_to_compact(self, schema_str: str) -> str:
        """
        Convert CREATE TABLE format to compact format.
        Input:  CREATE TABLE users (id INT, name TEXT, age INT); INSERT INTO...
        Output: users: (id INT, name TEXT, age INT)
        """
        if not schema_str:
            return ""
        
        tables = []
        # Find all CREATE TABLE statements
        pattern = r'CREATE TABLE (\w+)\s*\(([^)]+)\)'
        matches = re.findall(pattern, schema_str, re.IGNORECASE)
        
        for table_name, columns_str in matches:
            # Clean up column definitions
            columns = []
            for col in columns_str.split(','):
                col = col.strip()
                if col:
                    columns.append(col)
            
            tables.append(f"{table_name}: ({', '.join(columns)})")
        
        return '\n'.join(tables) if tables else schema_str


    def load_spider_format(self, filepath: str):
        """
        Load dataset in Spider format (or compatible JSON list).
        Expected format:
        [
            {
                "question": "Show all users...",
                "query": "SELECT * FROM users...",
                "db_id": "some_db",
                ...
            },
            ...
        ]
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset not found at {filepath}")

        with open(filepath, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)

        print(f"Loaded {len(raw_data)} examples from {filepath}")
        
        # Normalize to our internal format
        for entry in raw_data:
            self.data.append({
                'question': entry.get('que   tion', '').strip(),
                'sql': entry.get('query', entry.get('sql', '')).strip(),
                # Ideally we need schema context here. 
                # For now, we might rely on the fact that we need to inject schema later 
                # or the dataset already has it.
                'schema': entry.get('schema_str', '') # Support pre-formatted schema strings
            })
            
    def load_custom_json(self, filepath: str):
        """
        Load a custom user dataset.
        Expected format: List of {"question": "...", "sql": "...", "schema": "..."}
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset not found at {filepath}")
            
        with open(filepath, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
            
        for entry in raw_data:
            if 'question' in entry and 'sql' in entry:
                self.data.append(entry)
                
        print(f"Added {len(raw_data)} custom examples.")

    def bootstrap_from_legacy(self, legacy_path: str, nlp_engine):
        """
        Load legacy categorization data (questions only) and use the 
        current rule-based engine to generate the 'Ground Truth' SQL.
        Useful for self-training/initial bootstrapping.
        """
        if not os.path.exists(legacy_path):
            raise FileNotFoundError(f"Legacy data not found at {legacy_path}")

        with open(legacy_path, 'r', encoding='utf-8') as f:
            legacy_data = json.load(f) # {"select": [...], "insert": [...]}

        print(f"Bootstrapping from {legacy_path}...")
        count = 0
        
        # Flatten dictionary
        all_questions = []
        for intent, questions in legacy_data.items():
            all_questions.extend(questions)
            
        for q in all_questions:
            # Generate SQL using existing engine
            result = nlp_engine.parse_command(q)
            if result and result.get('sql'):
                self.data.append({
                    'question': q,
                    'sql': result['sql'],
                    'schema': '' # Implicit in the rule engine
                })
                count += 1
                
        print(f"Generated {count} training pairs from legacy questions.")

    def load_from_hub(self, dataset_name: str, split: str = "train"):
        """
        Load directly from Hugging Face Hub (Streamed/Mapped).
        """
        print(f"🌍 Loading {dataset_name} ({split}) from Hugging Face Hub...")
        try:
            # Load dataset but keep it as an Arrow dataset (efficient)
            self.hf_dataset = load_dataset(dataset_name, split=split)
            print(f"✅ Loaded {len(self.hf_dataset)} examples from Hub (Lazy/Arrow).")
            
        except Exception as e:
            print(f"❌ Failed to load from Hub: {e}")
            raise e

    def load_text2sql_v3(self, split: str = "train", complexity_filter: str = "basic SQL", max_samples: int = None):
        """
        Load the ikuldeep1/text2Sql_v3 dataset from Hugging Face Hub.
        
        Dataset columns:
        - sql_complexity: complexity level (e.g., "basic SQL", "single join", etc.)
        - sql_prompt: The natural language question
        - sql_context: Description/context of the database
        - sql: The target SQL query
        - schema_context: Schema information
        - final_tables: Table information
        
        Args:
            split: Dataset split to load ("train" by default)
            complexity_filter: Filter by sql_complexity value (default: "basic SQL")
            max_samples: Maximum number of samples to use (None = use all)
        """
        dataset_name = "ikuldeep1/text2Sql_v3"
        print(f"🌍 Loading {dataset_name} ({split}) from Hugging Face Hub...")
        print(f"🔍 Filtering by sql_complexity = '{complexity_filter}'")
        
        try:
            # Load the full dataset
            full_dataset = load_dataset(dataset_name, split=split)
            print(f"📊 Total examples before filtering: {len(full_dataset)}")
            
            # Filter by sql_complexity
            filtered_dataset = full_dataset.filter(
                lambda x: x['sql_complexity'] == complexity_filter
            )
            
            print(f"📊 Examples after complexity filter: {len(filtered_dataset)}")
            
            # Limit samples if max_samples is specified
            if max_samples and len(filtered_dataset) > max_samples:
                self.hf_dataset = filtered_dataset.shuffle(seed=42).select(range(max_samples))
                print(f"✂️  Limited to {max_samples} samples for faster training")
            else:
                self.hf_dataset = filtered_dataset
            
            print(f"✅ Final dataset size: {len(self.hf_dataset)} examples")
            
            # Show sample
            if len(self.hf_dataset) > 0:
                sample = self.hf_dataset[0]
                print(f"\n📋 Sample entry:")
                print(f"   Prompt: {sample.get('sql_prompt', '')[:100]}...")
                print(f"   SQL: {sample.get('sql', '')[:80]}...")
            
        except Exception as e:
            print(f"❌ Failed to load from Hub: {e}")
            raise e


    def format_for_t5(self, add_schema_context=True, apply_normalization=True):
        """
        Convert loaded data into T5 training pairs.
        Uses ONLY: sql_prompt, sql, schema_context
        Input format: "Question: [normalized_question] Schema: [schema]"
        
        Args:
            add_schema_context: Include schema in input
            apply_normalization: Apply semantic normalization to questions (recommended for train/inference consistency)
        """
        # Import normalizer for preprocessing
        normalizer = None
        if apply_normalization:
            try:
                from nlp.normalizer import SemanticNormalizer
                normalizer = SemanticNormalizer()
                print("🔄 Semantic normalization enabled for training data")
            except ImportError:
                print("⚠️ Could not import normalizer, using raw questions")
        
        # Case 1: HF Dataset (Optimization for Large Data)
        if self.hf_dataset:
            print("🚀 Formatting data for T5 training...")
            print("📋 Using columns: sql_prompt, sql, schema_context only")
            
            def map_function(entry):
                # Use ONLY the columns we need
                question = entry.get('sql_prompt', '').strip()
                sql = entry.get('sql', '').strip()
                schema = entry.get('schema_context', '').strip()
                
                # Apply semantic normalization (without schema-aware matching for speed)
                if normalizer:
                    question = normalizer.normalize(question, schema=None)
                
                # Use consistent format: Question: ... Schema: ...
                if add_schema_context and schema:
                    input_text = f"Question: {question} Schema: {schema}"
                else:
                    input_text = f"Question: {question}"
                
                return {
                    'source': input_text,
                    'target': sql
                }

            t5_dataset = self.hf_dataset.map(
                map_function, 
                remove_columns=self.hf_dataset.column_names,
            )

            return t5_dataset

        # Case 2: Legacy List
        t5_data = []
        for entry in self.data:
            question = entry['question']
            sql = entry['sql']
            schema = entry.get('schema', '')
            
            # Apply normalization if enabled
            if normalizer:
                question = normalizer.normalize(question, schema=None)
            
            if add_schema_context and schema:
                input_text = f"Question: {question} Schema: {schema}"
            else:
                input_text = f"Question: {question}"

            t5_data.append({
                'source': input_text,
                'target': sql
            })
            
        return t5_data


    def save_to_json(self, output_path: str):
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=2)

if __name__ == "__main__":
    # Test stub
    loader = DatasetLoader()
    # Loader test would go here
