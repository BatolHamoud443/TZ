import pickle
import json
import re
from typing import List, Dict, Any

# ----------------------------
# PREPROCESSING
# ----------------------------
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[_-]', ' ', text)
    text = re.sub(r'[^a-zа-яё0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_words(text: str) -> List[str]:
    text_clean = clean_text(text)
    return [w for w in text_clean.split() if len(w) > 2]

# ----------------------------
# PREDICTOR WITH CLASS_ID
# ----------------------------
class WordSimilarityPredictor:
    def __init__(
        self,
        model_path: str = 'word_similarity_classifier.pkl',
        mapping_path: str = 'class_mapping.json'
    ):
        # Load model
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
        self.class_vectors = data['class_vectors']
        
        # Load class_name → class_id mapping
        with open(mapping_path, 'r', encoding='utf-8') as f:
            self.class_id_map = json.load(f)

    def predict(self, text: str, top_k: int = 3) -> List[Dict[str, Any]]:
        bydoc_words = set(get_words(text))
        if not bydoc_words:
            return []

        results = []
        for class_name, class_data in self.class_vectors.items():
            class_words = class_data['unique_words']
            if not class_words:
                continue

            intersection = bydoc_words & class_words
            union = bydoc_words | class_words

            jaccard = len(intersection) / len(union) if union else 0.0
            min_size = min(len(bydoc_words), len(class_words))
            overlap = len(intersection) / min_size if min_size > 0 else 0.0

            final_score = 0.2 * jaccard + 0.8 * overlap

            if intersection:
                freq_sum = sum(class_data['norm_freq'].get(w, 0) for w in intersection)
                freq_boost = freq_sum / len(intersection)
                final_score += 0.2 * freq_boost

            # Get class_id (fallback to None if missing)
            class_id = self.class_id_map.get(class_name)

            results.append({
                'class_name': class_name,
                'class_id': class_id,
                'score': final_score,
                'matching_words': sorted(intersection),
                'jaccard': jaccard,
                'overlap': overlap
            })

        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]

# ----------------------------
# SINGLETON & CONVENIENCE FUNCTION
# ----------------------------
_predictor = None

def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = WordSimilarityPredictor()
    return _predictor

def predict_class(text: str, top_k: int = 3) -> List[Dict[str, Any]]:
    return get_predictor().predict(text, top_k=top_k)

# ----------------------------
# CLI FOR TESTING
# ----------------------------
if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        result = {"class_name": None, "class_id": None}
    else:
        input_text = " ".join(sys.argv[1:])
        results = predict_class(input_text, top_k=1)
        if results:
            top = results[0]
            result = {
                "class_name": top["class_name"],
                "class_id": top["class_id"]
            }
        else:
            result = {"class_name": None, "class_id": None}

    print(json.dumps(result, ensure_ascii=False))
