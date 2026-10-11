import sqlite3
from pathlib import Path

DB_PATH = Path("data/sakha_memory.sqlite3")

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    
    db.execute("""
    CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, 
    content TEXT NOT NULL, 
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """)

    db.execute("""
    CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, 
    role TEXT NOT NULL, 
    content TEXT NOT NULL, 
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """)

    db.commit()
    return db

def remember(content):
    content = content.strip()
    if not content:
        raise ValueError("A memory cannot be empty.")

    with connect() as db:
        db.execute(
            "INSERT INTO notes (content) VALUES (?)", 
            (content,)
        )
    
def recall(keyword="", limit=20):
    with connect() as db:
        if keyword.strip():
            pattern = "%" + keyword.strip() + "%"
            rows = db.execute(
                """SELECT id, content, created_at FROM notes 
                WHERE content LIKE ? 
                ORDER BY id DESC LIMIT ?""",
                (pattern, limit)
            ).fetchall()
        else:
            rows = db.execute(
                """SELECT id, content, created_at FROM notes 
                ORDER BY id DESC LIMIT ?""",
                (limit,)
            ).fetchall()

    return [dict(row) for row in rows]

def save_message(role, content):
    if role not in {"user", "sakha", "system"}:
        raise ValueError("Unknown conversation role.")

    with connect() as db:
        db.execute(
            "INSERT INTO messages (role, content) VALUES (?, ?)",
            (role, content)
        )

def search_messages(keyword, limit=20):
    pattern = "%" + keyword.strip() + "%"

    with connect() as db:
        rows = db.execute(
            """SELECT id, role, content, created_at FROM messages 
            WHERE content LIKE ? 
            ORDER BY id DESC LIMIT ?""",
            (pattern, limit)
        ).fetchall()

    return [dict(row) for row in rows]