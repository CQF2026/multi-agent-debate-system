"""FastAPI Web UI with WebSocket for real-time debate monitoring."""

import asyncio
import json
import threading
import queue
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

from config import LLM_CONFIG, WEB_CONFIG, DEBATE_CONFIG
from core.llm_client import LLMClient
from core.debate import DebateOrchestrator
from core.consensus import ConsensusEngine
from roles.definitions import ROLES, ROLE_ORDER

app = FastAPI(title="多Agent协同辩论系统", version="1.0.0")

BASE_DIR = Path(__file__).parent
templates = Jinja2Templates(directory=str(BASE_DIR / "web" / "templates"))
static_dir = str(BASE_DIR / "web" / "static")
if Path(static_dir).exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Global state
active_debates: dict[str, dict] = {}
ws_clients: list[WebSocket] = []


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Home page — topic configuration."""
    return templates.TemplateResponse("index.html", {
        "request": request,
        "roles": ROLES,
    })


@app.get("/debate", response_class=HTMLResponse)
async def debate_page(request: Request):
    """Debate live monitoring page."""
    return templates.TemplateResponse("debate.html", {
        "request": request,
        "roles": ROLES,
    })


@app.websocket("/ws/debate/{debate_id}")
async def ws_debate(websocket: WebSocket, debate_id: str):
    """WebSocket for real-time debate updates."""
    await websocket.accept()
    ws_clients.append(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        ws_clients.remove(websocket)


@app.post("/api/debate/start")
async def api_debate_start(request: Request):
    """Start a new debate via API."""
    body = await request.json()
    topic = body.get("topic", "")
    rounds = body.get("rounds", DEBATE_CONFIG["default_rounds"])
    active_roles = body.get("roles", ROLE_ORDER)
    api_key = body.get("api_key", LLM_CONFIG["api_key"])
    model = body.get("model", LLM_CONFIG["model"])

    if not topic:
        return {"error": "Topic is required"}
    if api_key == "your-deepseek-api-key-here":
        return {"error": "API Key is required"}

    debate_id = f"debate_{len(active_debates) + 1}"

    llm_config = dict(LLM_CONFIG)
    llm_config["api_key"] = api_key
    llm_config["model"] = model

    client = LLMClient(llm_config)
    debate = DebateOrchestrator(client)

    def broadcast(event_type: str, data: dict):
        """Send event to all connected WebSocket clients."""
        payload = json.dumps({"type": event_type, "data": data}, ensure_ascii=False)
        for ws in ws_clients:
            try:
                asyncio.run_coroutine_threadsafe(ws.send_text(payload), asyncio.get_event_loop())
            except Exception:
                pass

    debate.set_callback(broadcast)

    # Run debate in a background thread
    result_queue = queue.Queue()

    def run_debate():
        try:
            result = debate.run(topic=topic, rounds=rounds, active_roles=active_roles)

            # Consensus analysis
            positions = {}
            for a_id, agent in debate.agents.items():
                if agent.stance:
                    positions[a_id] = agent.stance

            votes = {
                rid: {"score": info.get("score", 0), "content": info.get("content", "")[:200]}
                for rid, info in result.get("votes", {}).items()
            }

            engine = ConsensusEngine()
            analysis = engine.analyze(positions, votes)
            result["analysis"] = analysis

            active_debates[debate_id] = result
            result_queue.put({"success": True, "debate_id": debate_id, "result": result})
        except Exception as e:
            result_queue.put({"success": False, "error": str(e)})

    thread = threading.Thread(target=run_debate, daemon=True)
    thread.start()

    return {"debate_id": debate_id, "status": "started"}


@app.get("/api/debate/{debate_id}")
async def api_debate_status(debate_id: str):
    """Get debate result."""
    if debate_id in active_debates:
        result = active_debates[debate_id]
        return {
            "topic": result["topic"],
            "agents": result["agents"],
            "report": result["report"],
            "analysis": result.get("analysis", {}),
        }
    return {"status": "pending"}


@app.get("/api/roles")
async def api_roles():
    """Get all role definitions."""
    return ROLES


if __name__ == "__main__":
    import uvicorn
    print(f"\n  多Agent协同辩论系统 Web UI")
    print(f"  访问: http://localhost:{WEB_CONFIG['port']}")
    print(f"\n")
    uvicorn.run(app, host=WEB_CONFIG["host"], port=WEB_CONFIG["port"])
