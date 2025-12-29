import pickle
import json
import re
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ----------------------------
# PREPROCESSING (unchanged)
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
# PREDICTOR (unchanged)
# ----------------------------
class WordSimilarityPredictor:
    def __init__(
        self,
        model_path: str = 'word_similarity_classifier.pkl',
        mapping_path: str = 'class_mapping.json'
    ):
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
        self.class_vectors = data['class_vectors']
        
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

            class_id = self.class_id_map.get(class_name)

            results.append({
                'class_name': class_name,
                'class_id': class_id,
                'score': final_score,
            })

        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]

# ----------------------------
# APP SETUP
# ----------------------------
app = FastAPI(title="Document Classifier", version="1.0")

_predictor = None

def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = WordSimilarityPredictor()
    return _predictor

class PredictionRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    class_name: str | None
    class_id: int | str | None  # adjust type if your IDs are strings

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    try:
        results = get_predictor().predict(request.text, top_k=1)
        if results:
            top = results[0]
            return PredictionResponse(
                class_name=top["class_name"],
                class_id=top["class_id"]
            )
        else:
            return PredictionResponse(class_name=None, class_id=None)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "ok"}
