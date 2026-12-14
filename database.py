import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent / "vision_memory.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db() -> None:
    conn = get_connection()
    cur = conn.cursor()

    # 1. Chat Sessions
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            mode TEXT NOT NULL DEFAULT 'research',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    # 2. Chat Messages
    cur.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            model_used TEXT,
            mode TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
        )
    """)

    # 3. Persistent Long-Term Memory HUD
    cur.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL DEFAULT 'general',
            key_name TEXT UNIQUE NOT NULL,
            value_text TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    # 4. Deeply Organized Scientific Research Vault
    cur.execute("""
        CREATE TABLE IF NOT EXISTS research_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            subtopic TEXT NOT NULL DEFAULT 'General',
            hypothesis TEXT DEFAULT '',
            notes TEXT NOT NULL,
            tags TEXT DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    # 5. Offline Q&A / Knowledge Cache (auto-saves answered pairs for offline reuse)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS offline_cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question_norm TEXT UNIQUE NOT NULL,
            question_raw TEXT NOT NULL,
            answer_text TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    # Seed helpful offline starter knowledge if empty
    cur.execute("SELECT COUNT(*) AS cnt FROM offline_cache")
    if cur.fetchone()["cnt"] == 0:
        starter_facts = [
            (
                "newton second law force mass acceleration",
                "What is Newton's second law?",
                "Newton's second law states that acceleration (a) of an object is directly proportional to the net force (F) acting on it and inversely proportional to its mass (m): F = m * a."
            ),
            (
                "speed of light vacuum",
                "What is the speed of light?",
                "In a vacuum, the speed of light is approximately 3 x 10^8 meters per second (about 299,792 km/s)."
            ),
            (
                "photosynthesis equation plants",
                "What is photosynthesis?",
                "Photosynthesis is the process by which green plants convert light energy, carbon dioxide (CO2), and water (H2O) into glucose (C6H12O6) and oxygen (O2) in the presence of chlorophyll."
            ),
        ]
        now = datetime.utcnow().isoformat()
        for q_norm, q_raw, ans in starter_facts:
            cur.execute(
                "INSERT OR IGNORE INTO offline_cache (question_norm, question_raw, answer_text, created_at) VALUES (?, ?, ?, ?)",
                (q_norm, q_raw, ans, now),
            )

    conn.commit()
    conn.close()


def create_session(session_id: str, title: str = "New Vision Session", mode: str = "research") -> Dict[str, Any]:
    now = datetime.utcnow().isoformat()
    conn = get_connection()
    conn.execute(
        "INSERT OR REPLACE INTO chat_sessions (id, title, mode, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (session_id, title, mode, now, now),
    )
    conn.commit()
    conn.close()
    return {"id": session_id, "title": title, "mode": mode, "created_at": now, "updated_at": now}


def list_sessions(limit: int = 50) -> List[Dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, title, mode, created_at, updated_at FROM chat_sessions ORDER BY updated_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_session_messages(session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, session_id, role, content, model_used, mode, created_at FROM messages WHERE session_id = ? ORDER BY id ASC LIMIT ?",
        (session_id, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def save_message(
    session_id: str,
    role: str,
    content: str,
    model_used: Optional[str] = None,
    mode: Optional[str] = None,
) -> None:
    now = datetime.utcnow().isoformat()
    conn = get_connection()
    existing = conn.execute("SELECT id, title FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
    if not existing:
        auto_title = content[:42].strip() + ("..." if len(content) > 42 else "")
        conn.execute(
            "INSERT INTO chat_sessions (id, title, mode, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, auto_title or "Vision Chat", mode or "research", now, now),
        )
    else:
        conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (now, session_id))

    conn.execute(
        "INSERT INTO messages (session_id, role, content, model_used, mode, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (session_id, role, content, model_used, mode, now),
    )
    conn.commit()
    conn.close()


def upsert_memory(key_name: str, value_text: str, category: str = "general") -> None:
    now = datetime.utcnow().isoformat()
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO memories (category, key_name, value_text, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(key_name) DO UPDATE SET
            category = excluded.category,
            value_text = excluded.value_text,
            updated_at = excluded.updated_at
        """,
        (category, key_name.strip().lower(), value_text.strip(), now),
    )
    conn.commit()
    conn.close()


def get_all_memories() -> List[Dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute("SELECT id, category, key_name, value_text, updated_at FROM memories ORDER BY updated_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_memory(memory_id: int) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
    conn.commit()
    conn.close()


def add_research_entry(
    topic: str,
    notes: str,
    subtopic: str = "General",
    hypothesis: str = "",
    tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    now = datetime.utcnow().isoformat()
    tags_json = json.dumps(tags or [])
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO research_entries (topic, subtopic, hypothesis, notes, tags, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (topic.strip(), subtopic.strip(), hypothesis.strip(), notes.strip(), tags_json, now, now),
    )
    entry_id = cur.lastrowid
    conn.commit()
    conn.close()
    return {
        "id": entry_id,
        "topic": topic,
        "subtopic": subtopic,
        "hypothesis": hypothesis,
        "notes": notes,
        "tags": tags or [],
        "created_at": now,
    }


def list_research_entries(topic: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_connection()
    if topic:
        rows = conn.execute(
            "SELECT * FROM research_entries WHERE LOWER(topic) LIKE ? ORDER BY updated_at DESC",
            (f"%{topic.lower()}%",),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM research_entries ORDER BY updated_at DESC").fetchall()
    conn.close()

    results = []
    for r in rows:
        item = dict(r)
        try:
            item["tags"] = json.loads(item.get("tags") or "[]")
        except Exception:
            item["tags"] = []
        results.append(item)
    return results


def cache_offline_qa(question: str, answer: str) -> None:
    norm = " ".join("".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in question).split())
    if not norm or len(answer.strip()) < 5:
        return
    now = datetime.utcnow().isoformat()
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO offline_cache (question_norm, question_raw, answer_text, created_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(question_norm) DO UPDATE SET
            answer_text = excluded.answer_text,
            created_at = excluded.created_at
        """,
        (norm, question.strip(), answer.strip(), now),
    )
    conn.commit()
    conn.close()


def search_offline_qa(question: str) -> Optional[str]:
    norm = " ".join("".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in question).split())
    if not norm:
        return None
    words = set(norm.split())
    conn = get_connection()
    rows = conn.execute("SELECT question_norm, answer_text FROM offline_cache").fetchall()
    conn.close()

    best_score = 0.0
    best_answer = None
    for r in rows:
        q_norm = r["question_norm"]
        if q_norm == norm:
            return r["answer_text"]
        q_words = set(q_norm.split())
        if not q_words:
            continue
        overlap = len(words.intersection(q_words)) / len(words.union(q_words))
        if overlap > best_score and overlap >= 0.45:
            best_score = overlap
            best_answer = r["answer_text"]
    return best_answer