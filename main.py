import io
import json
import os
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from google import genai

load_dotenv()

app = FastAPI(title="GAUMARTIVE AI Study Hub API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://gaumartive.vercel.app",
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"
MAX_CHARS = 35000  # Keeps 100+ page textbooks fast and within free-tier TPM limits

LECTURES: dict[str, dict] = {}


class HistoryItem(BaseModel):
    role: str
    text: str


class AskRequest(BaseModel):
    doc_id: str
    question: str
    lang: str = "ge"
    history: list[HistoryItem] = []


class DocRequest(BaseModel):
    doc_id: str
    lang: str = "ge"


def run_ai(prompt: str) -> str:
    try:
        response = client.models.generate_content(model=MODEL, contents=prompt)
        return response.text or ""
    except Exception as e:
        print("GEMINI ERROR:", repr(e))
        raise HTTPException(status_code=500, detail=f"AI error: {e}")


@app.get("/")
def health():
    return {"status": "ok", "service": "GAUMARTIVE AI Study Hub"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    raw = await file.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF is too large (max 15 MB).")
    reader = PdfReader(io.BytesIO(raw))
    pages = [page.extract_text() or "" for page in reader.pages]
    full_text = "\n\n".join(pages).strip()

    if not full_text:
        raise HTTPException(status_code=400, detail="Could not extract text from this PDF.")

    doc_id = str(uuid.uuid4())[:8]
    LECTURES[doc_id] = {"filename": file.filename, "text": full_text, "pages": len(pages)}

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "pages": len(pages),
        "chars": len(full_text),
    }


@app.post("/ask")
def ask_lecture(req: AskRequest):
    doc = LECTURES.get(req.doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Lecture not found. Upload the PDF again.")

    lang_rule = "Answer in clear Georgian." if req.lang == "ge" else "Answer in clear English."
    history_block = ""
    if req.history:
        recent = req.history[-6:]
        lines = [f"{'Student' if m.role == 'user' else 'Tutor'}: {m.text}" for m in recent]
        history_block = (
            "--- RECENT CHAT (for context only — do NOT repeat previous answers or greet again) ---\n"
            + "\n".join(lines)
            + "\n\n"
        )

    prompt = (
        f"You are a GAU university study tutor. {lang_rule}\n"
        f"Answer ONLY the student's latest question concisely using the lecture notes below. "
        f"Never repeat earlier answers or re-introduce the lecture if Recent Chat already exists. "
        f"Format math with standard LaTeX ($...$ inline, $$...$$ block).\n\n"
        f"--- LECTURE NOTES ({doc['filename']}) ---\n{doc['text'][:MAX_CHARS]}\n\n"
        f"{history_block}"
        f"--- LATEST QUESTION ---\n{req.question}"
    )
    return {"answer": run_ai(prompt)}


@app.post("/cheatsheet")
def generate_cheatsheet(req: DocRequest):
    doc = LECTURES.get(req.doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Lecture not found. Upload the PDF again.")

    lang_rule = "Write in Georgian (keep technical terms/formulas intact)." if req.lang == "ge" else "Write in English."
    prompt = (
        f"Create a high-yield exam cheat sheet from these lecture notes. {lang_rule}\n"
        f"Include: 1) Core Concepts & Definitions, 2) Key Formulas / Rules, 3) Likely Midterm Traps.\n"
        f"Keep it crisp and scannable with bullet points.\n\n"
        f"--- LECTURE NOTES ---\n{doc['text'][:MAX_CHARS]}"
    )
    return {"cheatsheet": run_ai(prompt)}


@app.post("/quiz")
def generate_quiz(req: DocRequest):
    doc = LECTURES.get(req.doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Lecture not found. Upload the PDF again.")

    lang_rule = "Write questions and options in Georgian." if req.lang == "ge" else "Write in English."
    prompt = (
        f"Generate 5 university midterm multiple-choice questions from these lecture notes. {lang_rule}\n"
        f"Return ONLY valid raw JSON (no markdown fences) as a list of objects with keys:\n"
        f'[{{"q": "question", "options": ["A", "B", "C", "D"], "answerIndex": 0, "explanation": "short reason"}}]\n\n'
        f"--- LECTURE NOTES ---\n{doc['text'][:MAX_CHARS]}"
    )
    raw = run_ai(prompt).strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        questions = json.loads(raw)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Model returned invalid JSON. Try again.")
    return {"questions": questions}