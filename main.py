import os
import glob
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="AI Interview Service", version="1.0.0")

ALLOWED = os.getenv("ALLOWED_ORIGINS", "*")
origins = [o.strip() for o in ALLOWED.split(",")] if ALLOWED != "*" else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

def load_all_datasets() -> pd.DataFrame:
    frames = []
    for path in glob.glob(os.path.join(DATA_DIR, "*.csv")):
        try:
            df = pd.read_csv(path, on_bad_lines="skip")
            frames.append(df)
        except Exception:
            pass
    if not frames:
        raise RuntimeError("No CSV datasets found in data/")
    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined["question"].notna() & (combined["question"].str.strip() != "")]
    combined = combined[~combined["id"].astype(str).str.contains("_user_", na=False)]
    return combined

DF = load_all_datasets()

def load_model():
    for name in ["interview_model.pkl", "clf.joblib"]:
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(path):
            return joblib.load(path)
    return None

MODEL = load_model()

def keyword_score(answer: str, key_points: str) -> float:
    if not key_points or not isinstance(key_points, str):
        return 0.0
    answer = answer.lower()
    points = [kp.strip().lower() for kp in key_points.split("|") if kp.strip()]
    if not points:
        return 0.0
    matched = sum(1 for kp in points if any(w in answer for w in kp.split()))
    return round(100 * matched / len(points), 1)

def semantic_score(ans: str, ref: str) -> float:
    if not isinstance(ans, str) or not isinstance(ref, str) or not ans.strip() or not ref.strip():
        return 0.0
    try:
        vec = TfidfVectorizer()
        tfidf = vec.fit_transform([ans, ref])
        return round(100 * cosine_similarity(tfidf[0], tfidf[1])[0][0], 1)
    except Exception:
        return 0.0

def model_confidence(answer: str) -> float:
    if MODEL is None or not answer.strip():
        return 0.0
    try:
        return round(100 * MODEL.predict_proba([answer])[0][1], 1)
    except Exception:
        return 0.0

def eff_score(k, s, c):
    return round(0.4 * k + 0.4 * s + 0.2 * c, 1)

def result_label(eff: float) -> str:
    if eff >= 80:
        return "correct"
    elif eff >= 45:
        return "partial"
    return "wrong"

def build_feedback(eff, k, s, row) -> str:
    lines = []
    if k < 40:
        lines.append("Include more key terms in your answer.")
    if s < 40:
        lines.append("Align your answer more closely with the reference.")
    if eff >= 80:
        lines.append("Excellent answer!")
    elif eff >= 45:
        lines.append("Good attempt — room to improve.")
    else:
        lines.append("Study this topic more carefully.")
    if isinstance(row, pd.Series):
        kp = row.get("key_points", "")
        if kp and isinstance(kp, str):
            lines.append(f"Key points: {kp.replace('|', ', ')}")
    return " ".join(lines)

class GenerateRequest(BaseModel):
    num_questions: int = 10
    topic: Optional[str] = None

class EvaluateRequest(BaseModel):
    question_id: str
    question: str
    user_answer: str
    reference_answer: Optional[str] = ""
    key_points: Optional[str] = ""

class FinalAnalysisRequest(BaseModel):
    answers: List[dict]

@app.get("/health")
def health():
    return {"status": "ok", "questions_loaded": len(DF)}

@app.post("/generate-questions")
def generate_questions(req: GenerateRequest):
    df = DF.copy()
    if req.topic:
        filtered = df[df["category"].str.lower() == req.topic.lower()]
        if not filtered.empty:
            df = filtered
    n = min(req.num_questions, len(df))
    sample = df.sample(n=n).reset_index(drop=True)
    questions = []
    for _, row in sample.iterrows():
        questions.append({
            "id": str(row["id"]),
            "category": str(row.get("category", "General")),
            "question": str(row["question"]),
            "key_points": str(row.get("key_points", "")),
            "reference_answer": str(row.get("reference_answer", "")),
        })
    return {"questions": questions, "total": len(questions)}

@app.post("/evaluate-answer")
def evaluate_answer(req: EvaluateRequest):
    rows = DF[DF["id"].astype(str) == req.question_id]
    if rows.empty:
        ref = req.reference_answer or ""
        kp = req.key_points or ""
        category = "General"
        row = pd.Series()
    else:
        row = rows.iloc[0]
        ref = str(row.get("reference_answer", req.reference_answer or ""))
        kp = str(row.get("key_points", req.key_points or ""))
        category = str(row.get("category", "General"))

    ans = req.user_answer.strip()
    k = keyword_score(ans, kp)
    s = semantic_score(ans, ref)
    c = model_confidence(ans)
    eff = eff_score(k, s, c)

    return {
        "question_id": req.question_id,
        "score": round(eff / 10, 1),
        "eff_score": eff,
        "keyword_score": k,
        "semantic_score": s,
        "model_confidence": c,
        "result": result_label(eff),
        "correct_answer": ref,
        "explanation": f"Keyword: {k}% | Semantic: {s}% | Model: {c}%",
        "feedback": build_feedback(eff, k, s, row),
        "category": category,
    }

@app.post("/final-analysis")
def final_analysis(req: FinalAnalysisRequest):
    if not req.answers:
        raise HTTPException(status_code=400, detail="No answers provided")
    scores = [a.get("score", 0) for a in req.answers]
    results = [a.get("result", "wrong") for a in req.answers]
    avg = round(sum(scores) / len(scores), 2)
    by_cat: dict = {}
    for a in req.answers:
        cat = a.get("category", "General")
        by_cat.setdefault(cat, []).append(a.get("score", 0))
    cat_avg = {cat: round(sum(v) / len(v), 2) for cat, v in by_cat.items()}
    if avg >= 8:
        rating, summary = "Excellent", "Outstanding! You are well-prepared."
    elif avg >= 6:
        rating, summary = "Good", "Good performance. Focus on weak areas."
    elif avg >= 4:
        rating, summary = "Average", "Average performance. More practice needed."
    else:
        rating, summary = "Needs Improvement", "Keep studying. Review reference answers."
    return {
        "total_questions": len(req.answers),
        "average_score": avg,
        "correct": results.count("correct"),
        "partial": results.count("partial"),
        "wrong": results.count("wrong"),
        "overall_rating": rating,
        "summary": summary,
        "category_breakdown": cat_avg,
        "scores": scores,
    }
