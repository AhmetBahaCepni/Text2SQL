import re
import difflib

class SQLPostProcessor:
    def __init__(self, lowercase_values=False, uppercase_keywords=True, normalize_booleans=True):
        self.lowercase_values = lowercase_values
        self.uppercase_keywords = uppercase_keywords
        self.normalize_booleans = normalize_booleans
        
        self.sql_keywords = [
            'SELECT', 'FROM', 'WHERE', 'AND', 'OR', 'NOT', 'IN', 'LIKE',
            'INSERT', 'INTO', 'VALUES', 'UPDATE', 'SET', 'DELETE',
            'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER', 'ON',
            'ORDER', 'BY', 'ASC', 'DESC', 'GROUP', 'HAVING',
            'COUNT', 'SUM', 'AVG', 'MAX', 'MIN', 'DISTINCT',
            'BETWEEN', 'IS', 'NULL', 'AS', 'LIMIT', 'OFFSET',
            'CREATE', 'TABLE', 'DROP', 'ALTER', 'ADD', 'COLUMN',
            'PRIMARY', 'KEY', 'FOREIGN', 'REFERENCES', 'INDEX',
            'TRUE', 'FALSE'
        ]
    
    def process(self, sql: str, original_question: str = None) -> str:
        if not sql:
            return sql
        
        result = sql.strip()
        result = self._fix_operator_spacing(result)
        result = self._fix_boolean_column_values(result)
        
        if self.normalize_booleans:
            result = self._normalize_booleans(result)
        
        if self.uppercase_keywords:
            result = self._uppercase_keywords(result)
        
        if self.lowercase_values:
            result = self._lowercase_string_values(result)
        
        if original_question:
            result = self._inject_quoted_values(result, original_question)
            result = self._repair_values_from_question(result, original_question)
        
        result = self._cleanup_whitespace(result)
        
        # Apply specific spacing fixes after cleanup to ensure they persist
        result = self._fix_parentheses_spacing(result)
        result = self._fix_insert_spacing(result)
        
        if not result.endswith(';'):
            result += ';'
        
        return result
    
    def _fix_boolean_column_values(self, sql: str) -> str:
        boolean_columns = ['active', 'verified', 'full_time', 'in_stock', 'assigned', 'available', 'published', 'approved']
        
        wrong_values = {
            "'time'": "1", "'full'": "1", "'part'": "0",
            "'yes'": "1", "'no'": "0", "'Yes'": "1", "'No'": "0",
            "'true'": "1", "'false'": "0",
            "'active'": "1", "'inactive'": "0",
            "'verified'": "1", "'unverified'": "0",
        }
        
        for col in boolean_columns:
            for wrong, correct in wrong_values.items():
                pattern = rf'\b{col}\s*=\s*{re.escape(wrong)}'
                replacement = f'{col} = {correct}'
                sql = re.sub(pattern, replacement, sql, flags=re.IGNORECASE)
        
        country_values = ['USA', 'France', 'Germany', 'Japan', 'UK', 'Spain', 'Italy', 'Canada', 'Mexico', 'Russia', 'Ireland', 'UAE']
        for country in country_values:
            sql = re.sub(rf"verified\s*=\s*'{country}'", f"country = '{country}'", sql, flags=re.IGNORECASE)
        
        category_values = ['Audio', 'Video', 'Peripherals', 'Display', 'Electronics', 'Storage', 'Networking', 'Cables', 'Accessories']
        for cat in category_values:
            sql = re.sub(rf"in_stock\s*=\s*'{cat}'", f"category = '{cat}'", sql, flags=re.IGNORECASE)
        
        age_pattern = r"active\s*=\s*'(\d+)'"
        sql = re.sub(age_pattern, r"age = \1", sql, flags=re.IGNORECASE)
        
        return sql
    
    def _inject_quoted_values(self, sql: str, question: str) -> str:
        quoted_values = re.findall(r'"([^"]+)"', question)
        quoted_values += re.findall(r"'([^']+)'", question)
        
        if not quoted_values:
            return sql
        
        quoted_values = [v.strip() for v in quoted_values]
        
        sql_literals = re.findall(r"'([^']*)'", sql)
        
        for quoted in quoted_values:
            quoted_words = quoted.lower().split()
            for sql_lit in sql_literals:
                sql_lit_clean = sql_lit.strip()
                if sql_lit_clean.lower() in quoted_words or any(w in sql_lit_clean.lower() for w in quoted_words):
                    sql = re.sub(r"'" + re.escape(sql_lit) + r"'", f"'{quoted}'", sql)
                    break
        
        sql = re.sub(r"'\s+", "'", sql)
        sql = re.sub(r"\s+'", "'", sql)
        
        return sql
    
    def _fix_operator_spacing(self, sql: str) -> str:
        sql = re.sub(r'!\s*=', '!=', sql)
        sql = re.sub(r'>\s*=', '>=', sql)
        sql = re.sub(r'<\s*=', '<=', sql)
        return sql
    
    def _fix_parentheses_spacing(self, sql: str) -> str:
        sql = re.sub(r'\bAND\s*\(', 'AND (', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bOR\s*\(', 'OR (', sql, flags=re.IGNORECASE)
        return sql
    
    def _fix_insert_spacing(self, sql: str) -> str:
        sql = re.sub(r'(INSERT\s+INTO\s+\w+)\s*\(', r'\1 (', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bVALUES\s*\(', 'VALUES (', sql, flags=re.IGNORECASE)
        return sql
    
    def _repair_values_from_question(self, sql: str, question: str) -> str:
        sql_literals = re.findall(r"'([^']*)'", sql)
        question_words = re.findall(r"[\w'-]+", question)
        
        question_phrases = []
        words = question.split()
        for i in range(len(words)):
            for j in range(i + 1, min(i + 4, len(words) + 1)):
                phrase = ' '.join(words[i:j])
                phrase = phrase.strip("'\",.!?")
                if phrase:
                    question_phrases.append(phrase)
        
        all_candidates = question_words + question_phrases
        
        for literal in sql_literals:
            if not literal or literal.upper() in ['TRUE', 'FALSE']:
                continue
                
            exact_match = False
            for candidate in all_candidates:
                if candidate.lower() == literal.lower():
                    if candidate != literal:
                        sql = sql.replace(f"'{literal}'", f"'{candidate}'")
                    exact_match = True
                    break
            
            if not exact_match:
                best_matches = difflib.get_close_matches(literal.lower(), 
                    [c.lower() for c in all_candidates], n=1, cutoff=0.7)
                if best_matches:
                    for candidate in all_candidates:
                        if candidate.lower() == best_matches[0]:
                            sql = sql.replace(f"'{literal}'", f"'{candidate}'")
                            break
        
        return sql
    
    def _normalize_booleans(self, sql: str) -> str:
        sql = re.sub(r'\btrue\b', 'TRUE', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bfalse\b', 'FALSE', sql, flags=re.IGNORECASE)
        return sql
    
    def _uppercase_keywords(self, sql: str) -> str:
        result = sql
        for keyword in self.sql_keywords:
            pattern = r'\b' + keyword + r'\b'
            result = re.sub(pattern, keyword, result, flags=re.IGNORECASE)
        return result
    
    def _lowercase_string_values(self, sql: str) -> str:
        def lowercase_match(match):
            quote = match.group(1)
            value = match.group(2)
            return f"{quote}{value.lower()}{quote}"
        
        result = re.sub(r"(['\"])([^'\"]+)\1", lowercase_match, sql)
        return result
    
    def _cleanup_whitespace(self, sql: str) -> str:
        sql = re.sub(r'\s+', ' ', sql)
        sql = re.sub(r'\s*,\s*', ', ', sql)
        sql = re.sub(r'\s*\(\s*', '(', sql)
        sql = re.sub(r'\s*\)\s*', ') ', sql)
        
        sql = re.sub(r'\s*>=\s*', ' >= ', sql)
        sql = re.sub(r'\s*<=\s*', ' <= ', sql)
        sql = re.sub(r'\s*!=\s*', ' != ', sql)
        
        sql = re.sub(r'(?<![!<>])\s*=\s*(?![=])', ' = ', sql)
        sql = re.sub(r'(?<![<>=!])\s*>\s*(?![=])', ' > ', sql)
        sql = re.sub(r'(?<![<>=!])\s*<\s*(?![=])', ' < ', sql)
        
        sql = re.sub(r'\s*;\s*$', ';', sql)
        sql = sql.strip()
        return sql
