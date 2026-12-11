from fastapi.responses import StreamingResponse
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import io
import json
import os
import time
import uuid
from dotenv import load_dotenv
from pydantic import BaseModel
from pypdf import PdfReader
from google import genai

load_dotenv()

app = FastAPI(title="GAUMARTIVE AI Study Hub API")

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://gaumartive.vercel.app",
    ],
    allow_origin_regex=r"https://gaumartive.*\.vercel\.app",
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
    last_error = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(model=MODEL, contents=prompt)
            return response.text or ""
        except Exception as e:
            last_error = e
            err_str = str(e)
            is_overloaded = "503" in err_str or "UNAVAILABLE" in err_str or "overloaded" in err_str.lower()
            if is_overloaded and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            print("GEMINI ERROR:", repr(e))
            if is_overloaded:
                raise HTTPException(
                    status_code=503,
                    detail="AI servers are temporarily busy. Please try again in a few seconds.",
                )
            raise HTTPException(status_code=500, detail=f"AI error: {e}")

    raise HTTPException(status_code=503, detail=f"AI servers are temporarily busy: {last_error}")

def stream_ai(prompt: str):
    for attempt in range(3):
        try:
            stream = client.models.generate_content_stream(model=MODEL, contents=prompt)
            for chunk in stream:
                if chunk.text:
                    yield chunk.text
            return
        except Exception as e:
            err_str = str(e)
            is_overloaded = "503" in err_str or "UNAVAILABLE" in err_str or "overloaded" in err_str.lower()
            if is_overloaded and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            print("GEMINI STREAM ERROR:", repr(e))
            yield "\n\n⚠️ AI servers are temporarily busy. Please try again in a few seconds."
            return


@app.get("/")
def health():
    return {"status": "ok", "service": "GAUMARTIVE AI Study Hub"}


@app.post("/upload")
@limiter.limit("5/minute")
async def upload_pdf(request: Request, file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    raw = await file.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF is too large (max 15 MB).")

    try:
        reader = PdfReader(io.BytesIO(raw))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this PDF. It may be corrupted or password-protected.")

    full_text = "\n\n".join(pages).strip()
    if not full_text:
        raise HTTPException(
            status_code=400,
            detail="No selectable text found in this PDF. Scanned/image-only PDFs aren't supported yet.",
        )

    doc_id = str(uuid.uuid4())[:8]
    LECTURES[doc_id] = {"filename": file.filename, "text": full_text, "pages": len(pages)}

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "pages": len(pages),
        "chars": len(full_text),
    }


@app.post("/ask")
@limiter.limit("15/minute")
def ask_lecture(request: Request, req: AskRequest):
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
@limiter.limit("15/minute")
def generate_cheatsheet(request: Request, req: DocRequest):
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
@limiter.limit("15/minute")
def generate_quiz(request: Request, req: DocRequest):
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

@app.post("/flashcards")
@limiter.limit("15/minute")
def generate_flashcards(request: Request, req: DocRequest):
    doc = LECTURES.get(req.doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Lecture not found. Upload the PDF again.")

    lang_rule = (
        "Write fronts and backs in Georgian (keep technical terms/formulas intact)."
        if req.lang == "ge"
        else "Write fronts and backs in English."
    )
    prompt = (
        f"Create 8 high-yield study flashcards from these lecture notes. {lang_rule}\n"
        f"Format math with LaTeX ($...$ inline) and properly escape backslashes for JSON (e.g. \\\\frac).\n"
        f"Return ONLY valid raw JSON (no markdown fences) as a list of objects with keys:\n"
        f'[{{"front": "concise term, concept, or question", "back": "clear answer, definition, or formula"}}]\n\n'
        f"--- LECTURE NOTES ---\n{doc['text'][:MAX_CHARS]}"
    )
    raw = run_ai(prompt).strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        cards = json.loads(raw)
        if not isinstance(cards, list):
            raise ValueError("Not a list")
    except (json.JSONDecodeError, ValueError):
        raise HTTPException(status_code=500, detail="Model returned invalid JSON. Try again.")
    return {"cards": cards}

@app.post("/ask/stream")
@limiter.limit("15/minute")
def ask_lecture_stream(request: Request, req: AskRequest):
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
    return StreamingResponse(
        stream_ai(prompt),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/cheatsheet/stream")
@limiter.limit("15/minute")
def generate_cheatsheet_stream(request: Request, req: DocRequest):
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
    return StreamingResponse(
        stream_ai(prompt),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )