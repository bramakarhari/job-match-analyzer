import os
import json
import uuid
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

from google import genai
from google.genai import types

# ==================================================
# ENVIRONMENT
# ==================================================
BASE_DIR = Path(__file__).resolve().parent
# Look for .env in root folder, fallback to backend folder
ENV_FILE = BASE_DIR.parent / ".env" if (BASE_DIR.parent / ".env").exists() else BASE_DIR / ".env"
load_dotenv(ENV_FILE)

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("api")
if not API_KEY:
    raise RuntimeError(f"Gemini API key missing. Add it to: {ENV_FILE}")

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(timeout=60000),
)

# ==================================================
# DATABASE SETUP (SQLite)
# ==================================================
DB_PATH = BASE_DIR / "history.db"

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                created_at TEXT,
                match_score REAL,
                analysis_json TEXT,
                job_description TEXT
            )
        ''')
        conn.commit()

init_db()

# ==================================================
# FASTAPI APP & MIDDLEWARE
# ==================================================
app = FastAPI(title="AI Job Match Analyzer", version="1.0.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================================================
# UTILS
# ==================================================
def make_json_safe(value: Any):
    if value is None: return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, datetime): return value.isoformat()
    if isinstance(value, dict):
        return {str(make_json_safe(k)): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(item) for item in value]
    if hasattr(value, "_mapping"): return make_json_safe(dict(value._mapping))
    if hasattr(value, "model_dump"): return make_json_safe(value.model_dump())
    if isinstance(value, (str, int, float, bool)): return value
    return str(value)

def json_response(data: Any, status_code: int = 200) -> JSONResponse:
    safe_data = make_json_safe(data)
    encoded_data = json.loads(json.dumps(safe_data, ensure_ascii=True, default=str))
    return JSONResponse(content=encoded_data, status_code=status_code)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": make_json_safe(exc.errors())})

def generate_json(prompt: str) -> dict:
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    
    if not response.text:
         raise ValueError("Gemini returned an empty response.")
         
    response_text = response.text.strip()
    
    # Remove Markdown code blocks if they exist
    if response_text.startswith("```"):
        response_text = response_text.replace("```json", "", 1).replace("```", "").strip()
        
    # Sanitize potential bad bytes
    try:
        response_text = response_text.encode('utf-8', errors='replace').decode('utf-8')
    except Exception:
        pass

    # Parse JSON
    try:
        result = json.loads(response_text)
    except json.JSONDecodeError as e:
        print("RAW GEMINI OUTPUT:", response_text) # Prints in terminal if it fails
        raise ValueError(f"Gemini did not return valid JSON: {e}")

    return make_json_safe(result)

def extract_resume_text(filename: str, file_bytes: bytes) -> str:
    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        from pypdf import PdfReader
        import io
        reader = PdfReader(io.BytesIO(file_bytes))
        text = "\n".join([page.extract_text() or "" for page in reader.pages]).strip()
        return text.encode('utf-8', errors='replace').decode('utf-8')
    if extension == ".docx":
        from docx import Document
        import io
        document = Document(io.BytesIO(file_bytes))
        text = "\n".join([p.text for p in document.paragraphs]).strip()
        return text.encode('utf-8', errors='replace').decode('utf-8')
    if extension == ".txt":
        return file_bytes.decode("utf-8", errors="replace").strip()
    raise ValueError("Unsupported file type.")

# ==================================================
# MODELS
# ==================================================
class AnalyzeRequest(BaseModel):
    resume_text: str = Field(min_length=20)
    job_description: str = Field(min_length=10)

class AskRequest(BaseModel):
    analysis_id: str
    question: str
    analysis: dict 
    resume_text: str = ""

# ==================================================
# ENDPOINTS
# ==================================================
@app.get("/")
def home():
    return {"message": "API is running"}

@app.post("/api/upload")
async def upload_resume(file: UploadFile = File(...)):
    file_bytes = await file.read()
    try:
        resume_text = extract_resume_text(file.filename, file_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return json_response({"resume_text": resume_text})

@app.post("/api/analyze")
async def analyze_resume(request: AnalyzeRequest):
    prompt = f"""
    Compare the resume with the job description.
    Return ONLY valid JSON with these fields:
    {{
      "match_score": 0, 
      "matching_skills": [], 
      "missing_skills": [], 
      "summary": "", 
      "strengths": [], 
      "improvement_suggestions": [], 
      "interview_questions": []
    }}
    Instructions:
    - match_score must be between 0 and 100.
    - interview_questions must contain EXACTLY 3 concrete questions.
    - Do not invent qualifications or experience.

    RESUME: {request.resume_text}
    JOB DESCRIPTION: {request.job_description}
    """
    try:
        print("--- 1. Calling Gemini API ---")
        result = generate_json(prompt)
        
        # Ensure exactly 3 interview questions
        questions = result.get("interview_questions", [])
        result["interview_questions"] = questions[:3] 

        analysis_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        score = float(result.get("match_score", 0))

        print("--- 2. Saving to Database ---")
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO analyses (id, created_at, match_score, analysis_json, job_description) VALUES (?, ?, ?, ?, ?)",
                (analysis_id, created_at, score, json.dumps(result), request.job_description)
            )
            conn.commit()
        print("--- 3. Success! ---")

        result["analysis_id"] = analysis_id
        return json_response(result)
        
    except Exception as exc:
        print("!!! ANALYZE ERROR !!!", repr(exc))
        raise HTTPException(status_code=500, detail=str(exc))

@app.get("/api/history")
def get_history():
    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT id, created_at, match_score, analysis_json, job_description FROM analyses ORDER BY created_at DESC LIMIT 10")
            rows = cursor.fetchall()
            
            history = []
            for row in rows:
                history.append({
                    "id": row["id"],
                    "created_at": row["created_at"],
                    "match_score": row["match_score"],
                    "analysis": json.loads(row["analysis_json"]),
                    "job_description": row["job_description"]
                })
        return json_response(history)
    except Exception as exc:
        print("!!! HISTORY ERROR !!!", repr(exc))
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/api/ask")
async def ask_question(request: AskRequest):
    prompt = f"""
    You are a helpful career assistant. 
    Answer the user's question grounded STRICTLY in the provided document and analysis.
    If the answer is not in the context, politely say you don't know based on the provided document.

    RESUME:
    {request.resume_text}

    ANALYSIS CONTEXT:
    {json.dumps(request.analysis, indent=2)}

    USER QUESTION:
    {request.question}

    Return ONLY JSON: {{ "answer": "Your answer here" }}
    """
    try:
        result = generate_json(prompt)
        return json_response({"answer": result.get("answer", "I could not generate an answer.")})
    except Exception as exc:
        print("!!! ASK ERROR !!!", repr(exc))
        raise HTTPException(status_code=500, detail=f"Failed to get answer: {str(exc)}")