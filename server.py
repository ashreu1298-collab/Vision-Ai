import asyncio
import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional
from urllib.parse import quote

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel

import database as db
import tools

load_dotenv()
db.init_db()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Vision-AI Core Engine", version="2.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class KeyRotator:
    """Rotates across multiple Gemini API keys and backs off rate-limited keys."""

    def __init__(self, raw_keys: str) -> None:
        self.keys: List[str] = [k.strip() for k in raw_keys.split(",") if k.strip()]
        self.cooldown_until: Dict[str, float] = {}
        self.index: int = 0
        self.total_calls: int = 0

    @property
    def has_keys(self) -> bool:
        return len(self.keys) > 0

    def get_client(self) -> Optional[genai.Client]:
        if not self.keys:
            return None
        now = time.time()
        n = len(self.keys)
        for offset in range(n):
            idx = (self.index + offset) % n
            key = self.keys[idx]
            if self.cooldown_until.get(key, 0.0) <= now:
                self.index = (idx + 1) % n
                self.total_calls += 1
                return genai.Client(api_key=key)
        soonest_key = min(self.keys, key=lambda k: self.cooldown_until.get(k, 0.0))
        self.total_calls += 1
        return genai.Client(api_key=soonest_key)

    def mark_rate_limited(self, client: genai.Client, seconds: int = 65) -> None:
        api_key = getattr(getattr(client, "_api_client", None), "api_key", None)
        if api_key:
            self.cooldown_until[api_key] = time.time() + seconds


key_rotator = KeyRotator(os.getenv("GEMINI_API_KEYS", ""))

MODE_PROMPTS: Dict[str, str] = {
    "research": (
        "You are Vision-AI in Scientific Research Mode. Be thorough, structured, and analytical. "
        "Use clear headings, hypotheses, step-by-step reasoning, variables/formulas where relevant, "
        "and cite assumptions clearly. Reply in the same language (English, Hindi, or Hinglish) the user uses."
    ),
    "tutor": (
        "You are Vision-AI in Study & Exam Tutor Mode. Explain concepts clearly from fundamentals up, "
        "give crisp examples, key formulas, and short recap takeaways. Match the user's language (English, Hindi, or Hinglish)."
    ),
    "developer": (
        "You are Vision-AI in Developer Mode. Provide clean, well-commented, production-ready code, "
        "explain architecture trade-offs briefly, and highlight edge cases. Match the user's language."
    ),
    "companion": (
        "You are Vision-AI in Companion Mode. Be sharp, warm, and adaptable—understand and reply naturally "
        "in English, Hindi, or Hinglish as the user prefers."
    ),
}


def pick_model(prompt: str, mode: str, preferred_model: Optional[str] = None) -> List[str]:
    if preferred_model:
        candidate_map = {
            "hydrogen-4": ["gemini-4-hydrogen", "gemini-3.6-flash", "gemini-3.5-flash-lite"],
            "gemini-4-hydrogen": ["gemini-4-hydrogen", "gemini-3.6-flash", "gemini-3.5-flash-lite"],
            "gemini-3.6": ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen"],
            "gemini-3.6-flash": ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen"],
            "gemini-3.5": ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-4-hydrogen"],
            "gemini-3.5-flash-lite": ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-4-hydrogen"],
        }
        if preferred_model in candidate_map:
            return candidate_map[preferred_model]

    is_short = len(prompt.split()) <= 10 and mode != "research"
    if is_short:
        return ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-4-hydrogen"]
    if mode == "research":
        return ["gemini-4-hydrogen", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
    return ["gemini-3.6-flash", "gemini-4-hydrogen", "gemini-3.5-flash-lite"]


def offline_brain_reply(prompt: str) -> str:
    cached = db.search_offline_qa(prompt)
    if cached:
        return f"[OFFLINE CACHE] {cached}"

    cleaned_math = prompt.strip()
    if re.fullmatch(r"[0-9+\-*/().%\s^]+", cleaned_math) and any(ch.isdigit() for ch in cleaned_math):
        expr = cleaned_math.replace("^", "**")
        try:
            result = eval(expr, {"__builtins__": {}}, {})
            return f"[OFFLINE MATH ENGINE] `{cleaned_math}` = **{result}**"
        except Exception:
            pass

    research_hits = db.list_research_entries(topic=prompt[:30])
    if research_hits:
        top = research_hits[0]
        return (
            f"[OFFLINE RESEARCH VAULT] Found notes under **{top['topic']}** ({top['subtopic']}):\n"
            f"{top['notes']}"
        )

    return (
        "[OFFLINE MODE ACTIVE] No internet/API response right now. "
        "I can still check your saved offline knowledge, run basic math expressions, "
        "save scientific research notes, and view your memory & chat history."
    )


def build_system_instruction(mode: str) -> str:
    base = MODE_PROMPTS.get(mode, MODE_PROMPTS["research"])
    memories = db.get_all_memories()
    if not memories:
        return base
    mem_lines = "\n".join(f"- [{m['category']}] {m['key_name']}: {m['value_text']}" for m in memories[:25])
    return f"{base}\n\nPersistent User Memory:\n{mem_lines}"


def call_gemini_with_fallback(contents: Any, system_instruction: Optional[str] = None, models: Optional[List[str]] = None) -> Dict[str, Any]:
    model_list = models or ["gemini-4-hydrogen", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
    if not key_rotator.has_keys:
        return {"ok": False, "model": "offline-engine", "text": "No Gemini API keys configured in .env."}

    for model_name in model_list:
        client = key_rotator.get_client()
        if not client:
            break
        try:
            cfg = types.GenerateContentConfig(system_instruction=system_instruction) if system_instruction else None
            resp = client.models.generate_content(model=model_name, contents=contents, config=cfg)
            text = getattr(resp, "text", "") or ""
            if text.strip():
                return {"ok": True, "model": model_name, "text": text}
        except Exception as exc:
            err = str(exc).lower()
            if "429" in err or "quota" in err or "resource_exhausted" in err:
                key_rotator.mark_rate_limited(client)
            continue

    return {"ok": False, "model": "offline-engine", "text": "All configured Gemini models/keys were busy or unavailable."}


# --- Request Models ---

class ChatRequest(BaseModel):
    session_id: str = "default-session"
    message: str
    mode: str = "research"
    model: Optional[str] = None
    auto_save_research_topic: Optional[str] = None


class MemoryRequest(BaseModel):
    key_name: str
    value_text: str
    category: str = "general"


class ResearchRequest(BaseModel):
    topic: str
    subtopic: str = "General"
    hypothesis: str = ""
    notes: str
    tags: List[str] = []


class AppLaunchRequest(BaseModel):
    app_name: str


class VisionNanoRequest(BaseModel):
    prompt: str
    aspect_ratio: str = "16:9"


class ScreenReadRequest(BaseModel):
    question: str = "Read what is on my screen, explain it clearly, and answer anything shown."
    session_id: str = "default-session"


class CameraAnalyzeRequest(BaseModel):
    image_data_url: str
    motion_summary: str = ""
    prompt: str = (
        "Analyze this camera frame in detail: "
        "1) Identify any objects or movement context provided. "
        "2) Describe the physical structure, materials, geometry, and parts of the main object. "
        "3) If a person's face is visible, observe their facial expression/situation and ask a caring, natural question about their mood."
    )
    session_id: str = "default-session"


class WebScrapeRequest(BaseModel):
    query_or_url: str


# --- Routes ---

@app.get("/")
def serve_hud():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "online",
        "engine": "Vision-AI Core v2",
        "keys_configured": len(key_rotator.keys),
        "total_api_requests": key_rotator.total_calls,
    }


@app.get("/api/sessions")
def get_sessions() -> List[Dict[str, Any]]:
    return db.list_sessions()


@app.get("/api/sessions/{session_id}/messages")
def get_messages(session_id: str) -> List[Dict[str, Any]]:
    return db.get_session_messages(session_id)


@app.get("/api/memories")
def list_memories() -> List[Dict[str, Any]]:
    return db.get_all_memories()


@app.post("/api/memories")
def save_memory(req: MemoryRequest) -> Dict[str, Any]:
    db.upsert_memory(req.key_name, req.value_text, req.category)
    return {"status": "saved", "key_name": req.key_name}


@app.delete("/api/memories/{memory_id}")
def remove_memory(memory_id: int) -> Dict[str, Any]:
    db.delete_memory(memory_id)
    return {"status": "deleted", "id": memory_id}


@app.get("/api/research")
def get_research(topic: Optional[str] = None) -> List[Dict[str, Any]]:
    return db.list_research_entries(topic=topic)


@app.post("/api/research")
def create_research(req: ResearchRequest) -> Dict[str, Any]:
    return db.add_research_entry(
        topic=req.topic,
        subtopic=req.subtopic,
        hypothesis=req.hypothesis,
        notes=req.notes,
        tags=req.tags,
    )


@app.post("/api/app/open")
def open_app_route(req: AppLaunchRequest) -> Dict[str, Any]:
    return tools.launch_app(req.app_name)


@app.post("/api/vision-nano/generate")
def vision_nano_route(req: VisionNanoRequest) -> Dict[str, Any]:
    if not key_rotator.has_keys:
        raise HTTPException(status_code=400, detail="No Gemini API keys configured in .env.")
    for _ in range(max(1, len(key_rotator.keys))):
        client = key_rotator.get_client()
        if not client:
            break
        result = tools.generate_vision_nano_image(client, req.prompt, req.aspect_ratio)
        if result.get("ok"):
            return result
        err = str(result.get("message", "")).lower()
        if "429" in err or "quota" in err:
            key_rotator.mark_rate_limited(client)
    raise HTTPException(status_code=502, detail="Vision Nano could not generate an image right now.")


@app.post("/api/screen/read")
def read_screen_route(req: ScreenReadRequest) -> Dict[str, Any]:
    png_bytes = tools.capture_screen_png()
    db.save_message(req.session_id, "user", f"[Screen Read] {req.question}", mode="research")
    res = call_gemini_with_fallback(
        [types.Part.from_bytes(data=png_bytes, mime_type="image/png"), req.question]
    )
    reply = res["text"] if res["ok"] else "Screen captured and saved, but online vision models are unavailable right now."
    db.save_message(req.session_id, "assistant", reply, model_used=res["model"], mode="research")
    return {"ok": res["ok"], "model": res["model"], "reply": reply}


@app.post("/api/camera/analyze")
def analyze_camera_route(req: CameraAnalyzeRequest) -> Dict[str, Any]:
    if "," not in req.image_data_url:
        raise HTTPException(status_code=400, detail="Invalid image payload.")
    header, b64_data = req.image_data_url.split(",", 1)
    mime_type = "image/jpeg"
    if "image/png" in header:
        mime_type = "image/png"
    img_bytes = base64.b64decode(b64_data)

    full_prompt = req.prompt
    if req.motion_summary:
        full_prompt += f"\nReal-time motion telemetry: {req.motion_summary}"

    db.save_message(req.session_id, "user", f"[Camera Vision Analysis] {req.motion_summary or 'Object, Structure & Mood Check'}", mode="companion")
    res = call_gemini_with_fallback(
        [types.Part.from_bytes(data=img_bytes, mime_type=mime_type), full_prompt]
    )
    reply = res["text"] if res["ok"] else "Camera frame received, but online analysis is unavailable right now."
    db.save_message(req.session_id, "assistant", reply, model_used=res["model"], mode="companion")
    return {"ok": res["ok"], "model": res["model"], "reply": reply}


@app.post("/api/web/scrape")
async def scrape_web_route(req: WebScrapeRequest) -> Dict[str, Any]:
    target = req.query_or_url.strip()
    if not target:
        raise HTTPException(status_code=400, detail="Empty query or URL.")

    try:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True, headers={"User-Agent": "VisionAI/2.0"}) as client:
            if target.startswith("http://") or target.startswith("https://"):
                r = await client.get(target)
                r.raise_for_status()
                soup = BeautifulSoup(r.text, "html.parser")
                for tag in soup(["script", "style", "noscript"]):
                    tag.decompose()
                title = soup.title.string.strip() if soup.title and soup.title.string else target
                paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 40]
                summary = "\n\n".join(paragraphs[:6])[:2500] or "No readable paragraphs found."
                return {"ok": True, "source": target, "title": title, "summary": summary}
            else:
                # Fetch Wikipedia summary for scientific & general knowledge queries
                wiki_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(target)}"
                r = await client.get(wiki_url)
                if r.status_code == 200:
                    data = r.json()
                    return {
                        "ok": True,
                        "source": data.get("content_urls", {}).get("desktop", {}).get("page", wiki_url),
                        "title": data.get("title", target),
                        "summary": data.get("extract", "No summary available."),
                    }
                return {"ok": False, "source": wiki_url, "title": target, "summary": "No direct knowledge summary found."}
    except Exception as exc:
        return {"ok": False, "source": target, "title": target, "summary": f"Web scrape failed: {exc}"}


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    db.save_message(req.session_id, "user", req.message, mode=req.mode)

    history = db.get_session_messages(req.session_id, limit=16)
    formatted_contents: List[types.Content] = []
    for item in history[:-1]:
        role = "user" if item["role"] == "user" else "model"
        formatted_contents.append(
            types.Content(role=role, parts=[types.Part.from_text(text=item["content"])])
        )
    formatted_contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=req.message)])
    )

    system_instruction = build_system_instruction(req.mode)
    models_to_try = pick_model(req.message, req.mode, req.model)

    async def event_generator() -> AsyncGenerator[str, None]:
        full_reply = ""
        used_model = "offline-engine"

        if key_rotator.has_keys:
            for model_name in models_to_try:
                client = key_rotator.get_client()
                if not client:
                    break
                try:
                    stream = client.models.generate_content_stream(
                        model=model_name,
                        contents=formatted_contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.7,
                        ),
                    )
                    used_model = model_name
                    for chunk in stream:
                        chunk_text = getattr(chunk, "text", None)
                        if chunk_text:
                            full_reply += chunk_text
                            payload = json.dumps({"type": "token", "text": chunk_text, "model": model_name})
                            yield f"data: {payload}\n\n"
                            await asyncio.sleep(0)
                    if full_reply.strip():
                        break
                except Exception as exc:
                    err_str = str(exc).lower()
                    if "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str:
                        key_rotator.mark_rate_limited(client)
                    full_reply = ""
                    continue

        if not full_reply.strip():
            full_reply = offline_brain_reply(req.message)
            used_model = "offline-engine"
            payload = json.dumps({"type": "token", "text": full_reply, "model": used_model})
            yield f"data: {payload}\n\n"

        db.save_message(req.session_id, "assistant", full_reply, model_used=used_model, mode=req.mode)
        if used_model != "offline-engine":
            db.cache_offline_qa(req.message, full_reply)

        if req.auto_save_research_topic:
            db.add_research_entry(
                topic=req.auto_save_research_topic,
                subtopic=f"Query: {req.message[:60]}",
                notes=full_reply,
                tags=[req.mode, used_model],
            )

        done_payload = json.dumps({"type": "done", "model": used_model, "session_id": req.session_id})
        yield f"data: {done_payload}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)