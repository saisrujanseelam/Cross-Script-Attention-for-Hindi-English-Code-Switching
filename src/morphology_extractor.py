

import re
from typing import Dict, List, Optional
import spacy
import stanza
from tqdm import tqdm


class MorphologyExtractor:
    """
    Extract morphological features from Hindi-English code-switched text.
    
    Uses Stanza for Hindi morphology and spaCy for English morphology.
    """
    
    def __init__(self, use_cache: bool = True):
        """
        Initialize morphology extraction pipelines.
        
        Args:
            use_cache: Whether to cache previously extracted features
        """
        print("Initializing morphology extractors...")
        
        # Load Hindi pipeline (Stanza)
        try:
            self.hindi_nlp = stanza.Pipeline(
                'hi',
                processors='tokenize,pos,lemma',
                tokenize_pretokenized=True,
                verbose=False
            )
            print("✓ Hindi pipeline loaded (Stanza)")
        except Exception as e:
            print(f"Warning: Could not load Hindi pipeline: {e}")
            print("Run: python -m stanza.download('hi')")
            self.hindi_nlp = None
        
        # Load English pipeline (spaCy)
        try:
            self.english_nlp = spacy.load('en_core_web_sm')
            print("✓ English pipeline loaded (spaCy)")
        except Exception as e:
            print(f"Warning: Could not load English pipeline: {e}")
            print("Run: python -m spacy download en_core_web_sm")
            self.english_nlp = None
        
        self.use_cache = use_cache
        self.cache = {}
        
        # Morphological feature mappings
        self.feature_defaults = {
            'gender': 'UNK',
            'number': 'UNK',
            'case': 'UNK',
            'tense': 'UNK'
        }
    
    def is_hindi(self, text: str) -> bool:
        """
        Check if text is primarily Hindi (Devanagari script).
        
        Args:
            text: Input text
        
        Returns:
            True if text contains Devanagari characters
        """
        # Devanagari Unicode range: \u0900-\u097F
        return bool(re.search(r'[\u0900-\u097F]', text))
    
    def extract_hindi_morphology(self, word: str, pos: str) -> Dict[str, str]:
        """
        Extract morphological features for Hindi words.
        
        Args:
            word: Hindi word
            pos: Part-of-speech tag
        
        Returns:
            Dictionary with gender, number, case features
        """
        if not self.hindi_nlp:
            return self.feature_defaults.copy()
        
        # Check cache
        cache_key = f"hi_{word}_{pos}"
        if self.use_cache and cache_key in self.cache:
            return self.cache[cache_key]
        
        features = self.feature_defaults.copy()
        
        try:
            # Process with Stanza
            doc = self.hindi_nlp([word])
            
            if doc.sentences and doc.sentences[0].words:
                word_obj = doc.sentences[0].words[0]
                feats = word_obj.feats if word_obj.feats else ""
                
                # Parse features
                feat_dict = {}
                if feats:
                    for feat in feats.split('|'):
                        if '=' in feat:
                            key, value = feat.split('=')
                            feat_dict[key] = value
                
                # Extract gender
                if 'Gender' in feat_dict:
                    gender_map = {'Masc': 'MASC', 'Fem': 'FEM', 'Neut': 'NEUT'}
                    features['gender'] = gender_map.get(feat_dict['Gender'], 'UNK')
                
                # Extract number
                if 'Number' in feat_dict:
                    number_map = {'Sing': 'SG', 'Plur': 'PLU'}
                    features['number'] = number_map.get(feat_dict['Number'], 'UNK')
                
                # Extract case
                if 'Case' in feat_dict:
                    case_map = {
                        'Nom': 'NOM', 'Acc': 'ACC', 'Erg': 'ERG',
                        'Gen': 'GEN', 'Dat': 'DAT', 'Ins': 'INS',
                        'Loc': 'LOC', 'Abl': 'ABL', 'Voc': 'VOC',
                        'Obl': 'OBL', 'Dir': 'DIR'
                    }
                    features['case'] = case_map.get(feat_dict['Case'], 'UNK')
        
        except Exception as e:
            pass  # Return defaults on error
        
        # Cache result
        if self.use_cache:
            self.cache[cache_key] = features
        
        return features
    
    def extract_english_morphology(self, word: str, pos: str) -> Dict[str, str]:
        """
        Extract morphological features for English words.
        
        Args:
            word: English word
            pos: Part-of-speech tag
        
        Returns:
            Dictionary with number, tense features
        """
        if not self.english_nlp:
            return self.feature_defaults.copy()
        
        # Check cache
        cache_key = f"en_{word}_{pos}"
        if self.use_cache and cache_key in self.cache:
            return self.cache[cache_key]
        
        features = self.feature_defaults.copy()
        
        try:
            # Process with spaCy
            doc = self.english_nlp(word)
            
            if doc and len(doc) > 0:
                token = doc[0]
                
                # Extract number
                if token.morph.get("Number"):
                    number = token.morph.get("Number")[0]
                    number_map = {'Sing': 'SG', 'Plur': 'PLU'}
                    features['number'] = number_map.get(number, 'UNK')
                
                # Infer number from POS patterns
                elif pos == 'NOUN':
                    if word.endswith('s') and not word.endswith('ss'):
                        features['number'] = 'PLU'
                    else:
                        features['number'] = 'SG'
                
                # Extract tense (for verbs)
                if token.morph.get("Tense"):
                    tense = token.morph.get("Tense")[0]
                    tense_map = {'Past': 'PAST', 'Pres': 'PRES', 'Fut': 'FUT'}
                    features['tense'] = tense_map.get(tense, 'UNK')
                
                # Infer tense from verb forms
                elif pos == 'VERB':
                    if word.endswith('ed'):
                        features['tense'] = 'PAST'
                    elif word.endswith('ing'):
                        features['tense'] = 'PRES'
        
        except Exception as e:
            pass  # Return defaults on error
        
        # Cache result
        if self.use_cache:
            self.cache[cache_key] = features
        
        return features
    
    def get_morphological_features(self, word: str, pos: str) -> Dict[str, str]:
        """
        Extract morphological features for a word.
        
        Args:
            word: Input word
            pos: Part-of-speech tag
        
        Returns:
            Dictionary with morphological features
        """
        # Check if Hindi or English
        if self.is_hindi(word):
            return self.extract_hindi_morphology(word, pos)
        else:
            return self.extract_english_morphology(word, pos)
    
    def add_morphology_to_dataset(
        self,
        data: List[Dict],
        show_progress: bool = True
    ) -> List[Dict]:
        """
        Add morphological features to entire dataset.
        
        Args:
            data: List of data dictionaries with 'tokens' and 'pos_tags'
            show_progress: Whether to show progress bar
        
        Returns:
            Data with added 'morph_features' field
        """
        print(f"Extracting morphological features for {len(data)} samples...")
        
        iterator = tqdm(data, desc="Adding morphology") if show_progress else data
        
        for sample in iterator:
            morph_features = []
            
            for word, pos in zip(sample['tokens'], sample['pos_tags']):
                features = self.get_morphological_features(word, pos)
                morph_features.append(features)
            
            sample['morph_features'] = morph_features
        
        # Calculate coverage statistics
        total_words = sum(len(s['tokens']) for s in data)
        hindi_words = sum(
            sum(1 for w in s['tokens'] if self.is_hindi(w))
            for s in data
        )
        english_words = total_words - hindi_words
        
        # Count successfully extracted features
        hindi_extracted = sum(
            sum(
                1 for w, m in zip(s['tokens'], s['morph_features'])
                if self.is_hindi(w) and m['gender'] != 'UNK'
            )
            for s in data
        )
        
        english_extracted = sum(
            sum(
                1 for w, m in zip(s['tokens'], s['morph_features'])
                if not self.is_hindi(w) and m['number'] != 'UNK'
            )
            for s in data
        )
        
        print(f"\nMorphological Coverage:")
        print(f"  Hindi: {hindi_extracted}/{hindi_words} ({100*hindi_extracted/max(hindi_words,1):.1f}%)")
        print(f"  English: {english_extracted}/{english_words} ({100*english_extracted/max(english_words,1):.1f}%)")
        print(f"  Overall: {(hindi_extracted+english_extracted)/max(total_words,1):.1f}%")
        
        return data
    
    def print_sample_analysis(self, data: List[Dict], num_samples: int = 5):
        """
        Print sample morphological analysis.
        
        Args:
            data: Dataset with morphological features
            num_samples: Number of samples to show
        """
        print("\nSample Morphological Analysis:")
        print("=" * 80)
        
        for i, sample in enumerate(data[:num_samples]):
            print(f"\nSample {i+1}: {sample['sentence'][:60]}...")
            
            for word, pos, morph in zip(
                sample['tokens'][:10],
                sample['pos_tags'][:10],
                sample['morph_features'][:10]
            ):
                lang = "HI" if self.is_hindi(word) else "EN"
                print(f"  {word:15} [{lang}] {pos:8} -> {morph}")


# Example usage
if __name__ == "__main__":
    # Initialize extractor
    extractor = MorphologyExtractor(use_cache=True)
    
    # Test single word extraction
    print("\nTesting individual words:")
    test_words = [
        ("लड़का", "NOUN"),  # Hindi: boy (masculine, singular)
        ("लड़की", "NOUN"),  # Hindi: girl (feminine, singular)
        ("books", "NOUN"),  # English: plural
        ("running", "VERB")  # English: present tense
    ]
    
    for word, pos in test_words:
        features = extractor.get_morphological_features(word, pos)
        print(f"{word:15} ({pos:6}) -> {features}")
