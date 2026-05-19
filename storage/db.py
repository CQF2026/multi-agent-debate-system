"""SQLite storage for debate history and results."""

import json
import sqlite3
import time
from pathlib import Path


DB_PATH = Path(__file__).parent / "debates.db"


def get_connection() -> sqlite3.Connection:
    """Get a database connection with row factory."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    """Initialize database tables."""
    conn = get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS debates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            rounds INTEGER DEFAULT 3,
            model TEXT DEFAULT 'deepseek-chat',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'pending'
        );

        CREATE TABLE IF NOT EXISTS agents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            debate_id INTEGER NOT NULL,
            role_id TEXT NOT NULL,
            name TEXT NOT NULL,
            emoji TEXT,
            color TEXT,
            stance TEXT,
            consensus_score REAL,
            FOREIGN KEY (debate_id) REFERENCES debates(id)
        );

        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            debate_id INTEGER NOT NULL,
            role_id TEXT NOT NULL,
            phase TEXT NOT NULL,
            content TEXT NOT NULL,
            target TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (debate_id) REFERENCES debates(id)
        );

        CREATE TABLE IF NOT EXISTS consensus_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            debate_id INTEGER NOT NULL UNIQUE,
            avg_similarity REAL,
            avg_vote REAL,
            vote_std REAL,
            consensus_level TEXT,
            report TEXT,
            analysis_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (debate_id) REFERENCES debates(id)
        );

        CREATE INDEX IF NOT EXISTS idx_messages_debate ON messages(debate_id);
        CREATE INDEX IF NOT EXISTS idx_agents_debate ON agents(debate_id);
    """)
    conn.commit()
    conn.close()


def save_debate(result: dict) -> int:
    """Save a complete debate result to the database."""
    conn = get_connection()

    # Insert debate
    cur = conn.execute(
        "INSERT INTO debates (topic, rounds, model, status) VALUES (?, ?, ?, ?)",
        (result["topic"], result.get("rounds", 3),
         result.get("model", "deepseek-chat"), "completed")
    )
    debate_id = cur.lastrowid

    # Insert agents
    for agent in result.get("agents", []):
        conn.execute(
            "INSERT INTO agents (debate_id, role_id, name, emoji, color, stance, consensus_score) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (debate_id, agent["role_id"], agent["name"],
             agent.get("emoji", ""), agent.get("color", ""),
             agent.get("stance", ""), agent.get("consensus_score", 0))
        )

    # Insert messages from history
    for msg in result.get("history", []):
        if msg.get("type") == "speech":
            conn.execute(
                "INSERT INTO messages (debate_id, role_id, phase, content, target) "
                "VALUES (?, ?, ?, ?, ?)",
                (debate_id, msg.get("role", ""), msg.get("phase", ""),
                 msg.get("content", ""), msg.get("target", ""))
            )

    # Insert consensus
    analysis = result.get("analysis", {})
    if analysis:
        conn.execute(
            "INSERT INTO consensus_results "
            "(debate_id, avg_similarity, avg_vote, vote_std, consensus_level, report, analysis_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (debate_id,
             analysis.get("average_similarity", 0),
             analysis.get("average_vote", 0),
             analysis.get("vote_std", 0),
             analysis.get("consensus_level", ""),
             result.get("report", ""),
             json.dumps(analysis, ensure_ascii=False))
        )

    conn.commit()
    conn.close()
    return debate_id


def list_debates(limit: int = 20) -> list[dict]:
    """List recent debates."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, topic, rounds, created_at, status FROM debates "
        "ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_debate(debate_id: int) -> dict:
    """Get a full debate with messages and consensus."""
    conn = get_connection()

    debate = conn.execute("SELECT * FROM debates WHERE id=?", (debate_id,)).fetchone()
    if not debate:
        conn.close()
        return {}

    agents = [dict(a) for a in conn.execute(
        "SELECT * FROM agents WHERE debate_id=?", (debate_id,)
    ).fetchall()]

    messages = [dict(m) for m in conn.execute(
        "SELECT * FROM messages WHERE debate_id=? ORDER BY timestamp",
        (debate_id,)
    ).fetchall()]

    consensus = conn.execute(
        "SELECT * FROM consensus_results WHERE debate_id=?", (debate_id,)
    ).fetchone()

    conn.close()
    return {
        "debate": dict(debate),
        "agents": agents,
        "messages": messages,
        "consensus": dict(consensus) if consensus else {},
    }


# Auto-initialize on import
init_db()
