import re
import spacy
from difflib import SequenceMatcher

nlp = spacy.load("en_core_web_sm")


class SemanticNormalizer:
    def __init__(self):
        self.synonym_map = {
            'show': 'select',
            'display': 'select',
            'list': 'select',
            'get': 'select',
            'find': 'select',
            'fetch': 'select',
            'retrieve': 'select',
            'give': 'select',
            'return': 'select',
            'add': 'insert',
            'create': 'insert',
            'new': 'insert',
            'put': 'insert',
            'register': 'insert',
            'save': 'insert',
            'record': 'insert',
            'remove': 'delete',
            'change': 'update',
            'modify': 'update',
            'edit': 'update',
        }
        
        self.skip_words = {'under', 'until', 'unite', 'unit', 'unique', 'union', 'universe', 'university'}
    
    def normalize_with_spacy(self, text: str) -> str:
        doc = nlp(text)
        result_tokens = []
        i = 0
        
        while i < len(doc):
            token = doc[i]
            
            if self._handle_negation_prefix(token, result_tokens):
                i += 1
                continue
            
            if self._handle_contraction(token, result_tokens):
                i += 1
                continue
            
            if self._handle_numeric_comparison(token, doc, i, result_tokens):
                i += 2
                continue
            
            if self._handle_synonym(token, result_tokens):
                i += 1
                continue
            
            result_tokens.append(token.text)
            i += 1
        
        return ' '.join(result_tokens)
    
    def _handle_negation_prefix(self, token, result_tokens) -> bool:
        word = token.text.lower()
        
        if word in self.skip_words:
            return False
        
        if word.startswith('un') and len(word) > 3:
            base = word[2:]
            if self._is_valid_base_word(base):
                result_tokens.append('not')
                result_tokens.append(base)
                return True
        
        if word.startswith('non') and len(word) > 4:
            base = word[3:]
            if word[3] == '-':
                base = word[4:]
            if self._is_valid_base_word(base):
                result_tokens.append('not')
                result_tokens.append(base)
                return True
        
        if word.startswith('in') and len(word) > 4 and word not in {'in', 'into', 'info', 'input', 'index', 'industry', 'include', 'including'}:
            base = word[2:]
            if base in {'active', 'complete', 'valid', 'correct', 'accessible'}:
                result_tokens.append('not')
                result_tokens.append(base)
                return True
        
        return False
    
    def _is_valid_base_word(self, base: str) -> bool:
        common_bases = {
            'read', 'verified', 'paid', 'published', 'assigned', 'approved',
            'archived', 'resolved', 'confirmed', 'completed', 'checked',
            'processed', 'locked', 'damaged', 'classified', 'trained',
            'reviewed', 'registered', 'available', 'delivered', 'connected',
            'blocked', 'used', 'known', 'seen', 'filled', 'finished',
            'expected', 'covered', 'cancelled', 'deleted', 'suspended',
            'flagged', 'marked', 'tested', 'successful', 'able'
        }
        return base in common_bases or base.endswith('ed') or base.endswith('able')
    
    def _handle_contraction(self, token, result_tokens) -> bool:
        contractions = {
            "don't": "do not",
            "doesn't": "does not",
            "didn't": "did not",
            "isn't": "is not",
            "aren't": "are not",
            "wasn't": "was not",
            "weren't": "were not",
            "won't": "will not",
            "can't": "cannot",
            "couldn't": "could not",
            "shouldn't": "should not",
            "wouldn't": "would not",
            "haven't": "have not",
            "hasn't": "has not",
            "hadn't": "had not",
        }
        
        word = token.text.lower()
        if word in contractions:
            result_tokens.extend(contractions[word].split())
            return True
        return False
    
    def _handle_numeric_comparison(self, token, doc, i, result_tokens) -> bool:
        word = token.text.lower()
        
        if i + 1 >= len(doc):
            return False
        
        next_token = doc[i + 1]
        
        if not next_token.like_num and not re.match(r'\d+', next_token.text):
            return False
        
        number = next_token.text
        
        comparison_map = {
            'over': '>',
            'above': '>',
            'greater': '>',
            'more': '>',
            'exceeds': '>',
            'exceed': '>',
            'under': '<',
            'below': '<',
            'less': '<',
            'fewer': '<',
            'minimum': '>=',
            'least': '>=',
            'maximum': '<=',
            'most': '<=',
        }
        
        if word in comparison_map:
            result_tokens.append(comparison_map[word])
            result_tokens.append(number)
            return True
        
        return False
    
    def _handle_synonym(self, token, result_tokens) -> bool:
        word = token.text.lower()
        
        if word in self.synonym_map:
            result_tokens.append(self.synonym_map[word])
            return True
        return False
    
    def normalize_boolean_phrases(self, text: str) -> str:
        replacements = [
            (r'\b(as well as|along with|also|in addition to)\b', 'and'),
            (r'\b(either)\s+(\w+)\s+or\b', r'\2 or'),
            (r'\bbut not\b', 'and not'),
            (r'\bexcept\b', 'and not'),
            (r'\bbut\b', 'and'),
        ]
        
        for pattern, replacement in replacements:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text
    
    def normalize_between(self, text: str) -> str:
        pattern = r'\bbetween\s+(\d+)\s+and\s+(\d+)'
        text = re.sub(pattern, r'>= \1 and <= \2', text, flags=re.IGNORECASE)
        return text
    
    def expand_or_lists(self, text: str) -> str:
        pattern = r'(\w+(?:,\s*\w+)+),?\s+or\s+(\w+(?:\s+\w+)*)'
        
        def replacer(match):
            items_str = match.group(1)
            last_item = match.group(2)
            items = [item.strip() for item in items_str.split(',')]
            items.append(last_item)
            return ' or '.join(items)
        
        return re.sub(pattern, replacer, text, flags=re.IGNORECASE)
    
    def fuzzy_match(self, word: str, candidates: list, threshold: float = 0.75) -> str:
        best_match = None
        best_score = 0.0
        word_lower = word.lower()
        for candidate in candidates:
            score = SequenceMatcher(None, word_lower, candidate.lower()).ratio()
            if score > best_score and score >= threshold:
                best_score = score
                best_match = candidate
        return best_match if best_match else word
    
    def normalize_schema_entities(self, text: str, schema: dict) -> str:
        if not schema:
            return text
        
        all_tables = list(schema.keys())
        all_columns = []
        for table, info in schema.items():
            if isinstance(info, dict) and 'columns' in info:
                all_columns.extend(info['columns'])
            elif isinstance(info, list):
                all_columns.extend(info)
        
        all_columns = list(set(all_columns))
        
        doc = nlp(text)
        replacements = {}
        
        for token in doc:
            if token.pos_ in ['NOUN', 'PROPN'] or token.dep_ in ['nsubj', 'dobj', 'pobj']:
                word = token.text.lower()
                
                matched_table = self.fuzzy_match(word, all_tables, threshold=0.80)
                if matched_table != word:
                    replacements[token.text] = matched_table
                    continue
                
                matched_col = self.fuzzy_match(word, all_columns, threshold=0.80)
                if matched_col != word:
                    replacements[token.text] = matched_col
        
        for noun_chunk in doc.noun_chunks:
            chunk_text = noun_chunk.text.lower()
            
            matched_table = self.fuzzy_match(chunk_text, all_tables, threshold=0.75)
            if matched_table != chunk_text:
                replacements[noun_chunk.text] = matched_table
                continue
                
            matched_col = self.fuzzy_match(chunk_text, all_columns, threshold=0.75)
            if matched_col != chunk_text:
                replacements[noun_chunk.text] = matched_col
        
        for original, replacement in sorted(replacements.items(), key=lambda x: -len(x[0])):
            text = re.sub(r'\b' + re.escape(original) + r'\b', replacement, text, flags=re.IGNORECASE)
        
        return text
    
    def preprocess(self, text: str) -> str:
        text = text.strip()
        text = ' '.join(text.split())
        return text
    
    def normalize(self, text: str, schema: dict = None) -> str:
        text = self.preprocess(text)
        text = self.normalize_boolean_phrases(text)
        text = self.expand_or_lists(text)
        text = self.normalize_between(text)
        text = self.normalize_with_spacy(text)
        
        if schema:
            text = self.normalize_schema_entities(text, schema)
        
        return text


normalizer = SemanticNormalizer()
