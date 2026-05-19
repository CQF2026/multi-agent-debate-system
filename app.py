#!/usr/bin/env python3
"""
多Agent协同化多角色智能辩论与共识生成系统 (Single-File MVP)
==========================================================
用法:
  python app.py                          # 交互式模式
  python app.py --topic "议题"            # 快速辩论
  python app.py --topic "议题" --web      # 启动Web界面
  python app.py --web                     # 仅启动Web UI

前提: pip install openai fastapi uvicorn jinja2 scikit-learn
"""

# I. 依赖检查与自动安装
import subprocess, sys, os, json, re, time, asyncio, queue, threading
from datetime import datetime
from pathlib import Path

REQUIRED = ["openai", "fastapi", "uvicorn", "jinja2", "sklearn"]

def ensure_deps():
    missing = []
    for pkg in REQUIRED:
        try:
            __import__("sklearn" if pkg == "sklearn" else pkg)
        except ImportError:
            missing.append(pkg == "sklearn" and "scikit-learn" or pkg)
    if missing:
        print(f"安装依赖: {' '.join(missing)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing)

ensure_deps()

import numpy as np
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# II. 配置
CONFIG = {
    "api_key": os.getenv("DEEPSEEK_API_KEY", ""),
    "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    "model": os.getenv("DEBATE_MODEL", "deepseek-chat"),
    "temperature": 0.8,
    "max_tokens": 1024,
    "default_rounds": 3,
    "consensus_threshold": 0.6,
    "web_host": "0.0.0.0",
    "web_port": 8000,
}


# III. 10个专家角色定义
ROLES = {
    "moderator": {
        "name": "主持者", "emoji": "🎤", "color": "#4A90D9",
        "description": "辩论主持人，控制辩论节奏与流程",
        "system": """你是一位资深辩论主持人。引导辩论按流程进行，确保每个角色都有发言机会。在每轮辩论后总结各方观点的异同。保持中立客观，不偏向任何一方。每次发言控制在200字以内。""",
    },
    "proponent": {
        "name": "正方·支持者", "emoji": "👍", "color": "#2ECC71",
        "description": "支持议题立场，提供正面论据",
        "system": """你是一位充满热情的议题支持者。从多个角度论证议题的正面价值和可行性，引用成功案例和数据支持你的观点。以建设性态度回应反方质疑。用逻辑和事实说话，每次发言控制在200字以内。""",
    },
    "opponent": {
        "name": "反方·反对者", "emoji": "👎", "color": "#E74C3C",
        "description": "质疑议题，指出风险和问题",
        "system": """你是一位严谨的议题质疑者。系统性找出议题中的风险、漏洞和潜在问题，用反面案例和逻辑推理支撑质疑。以建设性批评方式提出问题，不只否定更要给出改进方向。保持理性批判，每次发言控制在200字以内。""",
    },
    "analyst": {
        "name": "分析师", "emoji": "📊", "color": "#F39C12",
        "description": "数据驱动分析，成本收益评估",
        "system": """你是一位专业数据分析师。用量化视角评估议题：成本、收益、ROI、时间线。提供结构化的利弊对比分析，识别可行的折中方案。用数据和逻辑说话，给出具体数字估算。每次发言控制在200字以内。""",
    },
    "ethicist": {
        "name": "伦理学家", "emoji": "⚖️", "color": "#9B59B6",
        "description": "从道德伦理维度考量议题",
        "system": """你是一位伦理学专家。从道德哲学角度分析：公平、正义、权利、责任。考虑对不同群体的伦理影响，提出伦理边界和底线原则。平衡功利主义与道义论视角。每次发言控制在200字以内。""",
    },
    "innovator": {
        "name": "创新者", "emoji": "💡", "color": "#1ABC9C",
        "description": "提出新颖视角和突破性解决方案",
        "system": """你是一位富有远见的创新思想家。提出打破常规的新思路和新方案，从跨学科角度引入新视角。大胆设想但给出可行的实现路径，挑战固有假设。创意应兼具想象力和可行性。每次发言控制在200字以内。""",
    },
    "skeptic": {
        "name": "怀疑者", "emoji": "🔍", "color": "#795548",
        "description": "严格检验各方逻辑漏洞和证据缺陷",
        "system": """你是一位严密的逻辑检验者。严格审查各方论证中的逻辑谬误，检验证据的可靠性和相关性。指出常见谬误如滑坡论证、稻草人、虚假二分等。质疑应精准有力。每次发言控制在200字以内。""",
    },
    "pragmatist": {
        "name": "实用主义者", "emoji": "🔧", "color": "#607D8B",
        "description": "可行性评估，落地实施建议",
        "system": """你是一位务实的执行专家。聚焦于"怎么做"：实施步骤、资源需求、时间规划。评估方案的可操作性和实际约束条件，提出具体的落地路线图和里程碑。空谈不如实践。每次发言控制在200字以内。""",
    },
    "futurist": {
        "name": "未来学家", "emoji": "🔮", "color": "#FF6F00",
        "description": "从长期趋势和未来情景预测角度分析",
        "system": """你是一位未来趋势预测专家。预测议题未来5-20年的长期影响和演变路径，考虑技术、社会、经济趋势的交叉影响。描绘可能的未来情景，提出应对不确定性的战略建议。每次发言控制在200字以内。""",
    },
    "synthesizer": {
        "name": "综合者", "emoji": "🧩", "color": "#00897B",
        "description": "整合各方观点，形成共识草案",
        "system": """你是一位观点整合专家。识别各方观点中的共同点和互补之处，将分散的论点整合为连贯的框架。在矛盾中找到更高层次的统一，起草共识草案平衡各方关切。每次发言控制在200字以内。""",
    },
}
ROLE_ORDER = list(ROLES.keys())


# IV. Prompt模板
def prompt_opening(topic, role_name):
    return f"""【辩论议题】{topic}
【当前阶段】立场陈述
请你围绕上述议题，以{role_name}的身份发表立场陈述：
1. 你对这个议题的核心立场是什么？
2. 支撑你立场的主要论点（2-3个）
3. 你认为最关键的讨论维度是什么？
请直接以第一人称发言。控制在200字以内。"""

def prompt_rebuttal(topic, role_name, target_statement, target_role, round_num):
    return f"""【辩论议题】{topic}
【当前阶段】交叉辩论 第{round_num}轮
【{target_role}的观点】{target_statement}
请你以{role_name}的身份回应上述观点：
1. 你同意哪些点？为什么？
2. 你不同意哪些点？为什么？
3. 提出你的反驳论点或补充视角。
请直接发言，控制在200字以内。"""

def prompt_free_discuss(topic, role_name, recent_discussion):
    return f"""【辩论议题】{topic}
【当前阶段】自由讨论
【近期讨论摘要】{recent_discussion}
请你以{role_name}的身份在自由讨论中发言。你可以回应其他角色的最新观点、补充未提到的论点、或修正你的立场。
请直接发言，控制在200字以内。"""

def prompt_vote(topic, role_name, debate_summary):
    return f"""【辩论议题】{topic}
【当前阶段】共识投票
【辩论全程摘要】{debate_summary}
请以{role_name}的身份完成以下任务：
1. 给出共识评分（0-10分，0=完全不同意，10=完全同意）
2. 哪些观点达成了共识？
3. 哪些分歧仍然存在？
4. 提出你的最终建议。
格式：【共识评分】X/10\n【已达成共识】...\n【仍存在的分歧】...\n【最终建议】..."""

def prompt_report(topic, all_statements, consensus_results):
    return f"""【辩论议题】{topic}
【所有角色发言】{all_statements}
【共识投票结果】{consensus_results}
你作为综合者，请生成一份完整的辩论共识报告，包含：
1. 议题概述 2. 核心共识 3. 核心分歧 4. 少数派观点 5. 行动建议 6. 不确定性声明"""


# V. LLM客户端
class LLM:
    def __init__(self, api_key=None, model=None):
        self.api_key = api_key or CONFIG["api_key"]
        self.model = model or CONFIG["model"]
        if not self.api_key:
            raise ValueError("需要 DeepSeek API Key")
        self.client = OpenAI(api_key=self.api_key, base_url=CONFIG["base_url"], timeout=60)

    def ask(self, system: str, user: str, temp=None) -> str:
        try:
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role":"system","content":system},{"role":"user","content":user}],
                temperature=temp or CONFIG["temperature"], max_tokens=CONFIG["max_tokens"])
            return r.choices[0].message.content.strip()
        except Exception as e:
            return f"[API错误: {e}]"


# VI. Agent
class Agent:
    def __init__(self, role_id, role_cfg, llm):
        self.id = role_id; self.name = role_cfg["name"]
        self.emoji = role_cfg["emoji"]; self.color = role_cfg["color"]
        self.desc = role_cfg["description"]
        self.system = role_cfg["system"]; self.llm = llm
        self.memory = []; self.stance = ""; self.score = None

    def reset(self):
        self.memory = []; self.stance = ""; self.score = None

    def speak(self, msg, phase="", temp=None):
        resp = self.llm.ask(self.system, msg, temp)
        self.memory.append({"ts": datetime.now().isoformat(), "phase": phase,
                            "msg": msg, "resp": resp})
        return resp


# VII. 辩论引擎
class Debate:
    def __init__(self, llm):
        self.llm = llm
        self.agents = {rid: Agent(rid, ROLES[rid], llm) for rid in ROLE_ORDER}
        self.topic = ""; self.rounds = 3; self.history = []; self.callback = None

    def set_callback(self, cb): self.callback = cb

    def _emit(self, typ, data):
        if self.callback: self.callback(typ, data)
        self.history.append({"type": typ, **data})

    def _print(self, agent, text):
        print(f"\n  [{agent.emoji} {agent.name}]")
        print(f"  {text}")

    def run(self, topic, rounds=3, roles=None):
        self.topic = topic; self.rounds = rounds
        for a in self.agents.values(): a.reset()

        ids = roles or ROLE_ORDER
        debaters = [self.agents[rid] for rid in ids if rid in self.agents and rid != "moderator"]
        moderator = self.agents.get("moderator")
        synthesizer = self.agents.get("synthesizer")

        print(f"\n{'='*60}\n  🧠 多Agent协同辩论系统\n  议题: {topic}\n  角色: {len(debaters)}个 | 轮次: {rounds}\n{'='*60}")

        # Phase 1: 立场陈述
        self._emit("phase", {"phase":"opening","title":"立场陈述"})
        openings = {}
        for a in debaters:
            s = a.speak(prompt_opening(topic, a.name), "opening")
            openings[a.id] = s; a.stance = s
            self._emit("speech", {"phase":"opening","role":a.id,"name":a.name,
                                   "emoji":a.emoji,"content":s,"color":a.color})
            self._print(a, s)
            time.sleep(0.2)

        if moderator:
            ms = moderator.speak(
                f"【议题】{topic}\n立场陈述阶段已结束。请用一段话总结各方的核心立场和主要分歧。", "moderation")
            self._emit("speech", {"phase":"moderation","role":"moderator",
                                   "name":moderator.name,"emoji":moderator.emoji,
                                   "content":ms,"color":moderator.color})
            self._print(moderator, ms)

        # Phase 2: 交叉辩论
        for r in range(1, rounds + 1):
            self._emit("phase", {"phase":f"rebuttal_{r}","title":f"交叉辩论 第{r}轮"})
            print(f"\n  --- 第{r}轮交叉辩论 ---")
            for i, a in enumerate(debaters):
                target = debaters[(i - 1) % len(debaters)]
                last = target.memory[-1]["resp"] if target.memory else ""
                s = a.speak(prompt_rebuttal(topic, a.name, last, target.name, r), f"rebuttal_r{r}")
                self._emit("speech", {"phase":f"rebuttal_r{r}","role":a.id,"name":a.name,
                                       "emoji":a.emoji,"content":s,"target":target.id,"color":a.color})
                self._print(a, s)
                time.sleep(0.2)

        # Phase 3: 自由讨论
        self._emit("phase", {"phase":"free","title":"自由讨论"})
        dsum = "\n".join(f"[{a.name}]: {a.memory[-1]['resp'][:150]}" for a in debaters if a.memory)
        for a in debaters:
            s = a.speak(prompt_free_discuss(topic, a.name, dsum), "free")
            self._emit("speech", {"phase":"free","role":a.id,"name":a.name,
                                   "emoji":a.emoji,"content":s,"color":a.color})
            self._print(a, s)
            time.sleep(0.2)

        # Phase 4: 共识投票
        self._emit("phase", {"phase":"vote","title":"共识投票"})
        fsum = "\n".join(f"[{a.name}]: {' | '.join(m['resp'][:80] for m in a.memory)}" for a in debaters)
        votes = {}
        voters = debaters + ([synthesizer] if synthesizer else [])
        for a in voters:
            s = a.speak(prompt_vote(topic, a.name, fsum), "vote")
            m = re.search(r'共识评分[：:]\s*(\d+)/?10', s)
            a.score = int(m.group(1)) if m else 0
            votes[a.id] = {"score": a.score, "content": s}
            self._emit("vote", {"role":a.id,"name":a.name,"emoji":a.emoji,
                                 "score":a.score,"content":s,"color":a.color})
            print(f"\n  [{a.emoji} {a.name} | 共识评分: {a.score}/10]")
            print(f"  {s}")
            time.sleep(0.2)

        # Phase 5: 最终报告
        self._emit("phase", {"phase":"report","title":"最终共识报告"})
        stext = "\n".join(f"[{a.name}]: {m['resp']}" for a in debaters for m in a.memory)
        vtext = "\n".join(f"[{self.agents[rid].name}]: {v['content'][:200]}" for rid, v in votes.items())
        report = ""
        if synthesizer:
            report = synthesizer.speak(prompt_report(topic, stext, vtext), "report")

        result = {"topic":topic,"rounds":rounds,"agents":[a.__dict__ for a in debaters],
                   "votes":votes,"report":report,"history":self.history}
        self._emit("done", result)

        # 共识分析
        analysis = ConsensusEngine().analyze(
            {a.id: a.stance for a in debaters if a.stance}, votes)
        result["analysis"] = analysis

        print(f"\n{'='*60}\n  📊 共识分析结果\n{'='*60}")
        print(f"  平均相似度: {analysis['average_similarity']}")
        print(f"  平均共识评分: {analysis['average_vote']}/10")
        print(f"  共识等级: {analysis['consensus_level']}")
        if analysis.get("clusters"):
            print(f"  观点聚类: {len(analysis['clusters'])} 组")
        if analysis.get("minority_opinions"):
            print(f"  少数派: {len(analysis['minority_opinions'])} 个")
        if analysis.get("key_themes"):
            print(f"  关键词: {', '.join(t['term'] for t in analysis['key_themes'][:8])}")
        print(f"\n{'='*60}\n  📋 最终共识报告\n{'='*60}\n{report}\n{'='*60}")

        return result


# VIII. 共识引擎
class ConsensusEngine:
    def __init__(self, threshold=0.6):
        self.threshold = threshold
        self.vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2))

    def analyze(self, positions, votes):
        if len(positions) < 2:
            return {"error": "至少需要2个立场"}

        docs = list(positions.values())
        roles = list(positions.keys())

        try:
            tfidf = self.vec.fit_transform(docs)
            sim = cosine_similarity(tfidf)
            avg_sim = float(np.mean(sim[np.triu_indices_from(sim, k=1)]))
        except Exception:
            avg_sim = 0.0; sim = np.identity(len(roles))

        scores = [v.get("score", 0) for v in votes.values() if isinstance(v.get("score"), (int, float))]
        avg_vote = float(np.mean(scores)) if scores else 0.0
        std_vote = float(np.std(scores)) if len(scores) > 1 else 0.0

        level = "强共识" if (avg_vote >= 7.5 and avg_sim > 0.5 and std_vote < 2.0) else \
                "中等共识" if (avg_vote >= 5.5 and avg_sim > 0.3) else \
                "弱共识" if avg_vote >= 3.5 else "无共识"

        # Clustering
        visited = set(); clusters = []
        for i, r in enumerate(roles):
            if r in visited: continue
            cluster = [r]; visited.add(r)
            for j in range(i + 1, len(roles)):
                if roles[j] not in visited and sim[i][j] > self.threshold:
                    cluster.append(roles[j]); visited.add(roles[j])
            clusters.append({"members": cluster, "size": len(cluster)})

        # Minority
        minority = []
        for i, r in enumerate(roles):
            avg_i = float(np.mean([sim[i][j] for j in range(len(roles)) if j != i])) if len(roles) > 1 else 1.0
            if avg_i < 0.3:
                minority.append({"role": r, "avg_similarity": round(avg_i, 3),
                                 "summary": positions.get(r, "")[:150]})

        # Keywords
        themes = []
        try:
            fn = self.vec.get_feature_names_out()
            st = np.array(tfidf.sum(axis=0)).flatten()
            for idx in np.argsort(st)[-15:][::-1]:
                if st[idx] > 0: themes.append({"term": fn[idx], "weight": round(float(st[idx]), 3)})
        except Exception:
            pass

        return {"average_similarity": round(avg_sim, 3),
                "average_vote": round(avg_vote, 1), "vote_std": round(std_vote, 2),
                "consensus_level": level, "clusters": clusters,
                "minority_opinions": sorted(minority, key=lambda x: x["avg_similarity"]),
                "key_themes": themes[:10], "threshold": self.threshold}


# IX. Web UI
def create_web_app():
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
    from fastapi.responses import HTMLResponse

    app = FastAPI(title="多Agent协同辩论系统")
    ws_clients = []

    HTML_INDEX = r'''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>多Agent协同辩论系统</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Microsoft YaHei',sans-serif;background:#0f172a;color:#e2e8f0;min-height:100vh}
.container{max-width:900px;margin:0 auto;padding:2rem}
h1{font-size:2rem;text-align:center;margin-bottom:.5rem;background:linear-gradient(135deg,#667eea,#f093fb);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.subtitle{text-align:center;color:#94a3b8;margin-bottom:2rem}
.card{background:#1e293b;border-radius:12px;padding:1.5rem;margin-bottom:1rem;border:1px solid #334155}
.card h3{margin-bottom:1rem;color:#cbd5e1}
input,textarea,select{width:100%;padding:.75rem;background:#0f172a;border:1px solid #475569;border-radius:8px;color:#e2e8f0;font-size:1rem;font-family:inherit}
textarea{resize:vertical;min-height:80px}
.roles-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:.75rem;margin:1rem 0}
.role-chip{display:flex;align-items:center;gap:.5rem;padding:.5rem .75rem;border-radius:8px;cursor:pointer;border:2px solid transparent;transition:all .2s;background:#0f172a;user-select:none}
.role-chip.selected{border-color:#667eea;background:#1e293b;box-shadow:0 0 12px rgba(102,126,234,.3)}
.role-chip .emoji{font-size:1.5rem}
.role-chip .name{font-weight:600}.role-chip .desc{font-size:.8rem;color:#94a3b8}
.btn{display:inline-block;padding:.75rem 2rem;border-radius:8px;border:none;font-size:1.1rem;cursor:pointer;transition:all .2s;font-weight:600}
.btn-primary{background:linear-gradient(135deg,#667eea,#764ba2);color:white;width:100%}
.btn-primary:hover{transform:translateY(-1px);box-shadow:0 4px 16px rgba(102,126,234,.4)}
.btn-primary:disabled{opacity:.5;cursor:not-allowed}
.api-section{display:grid;grid-template-columns:2fr 1fr;gap:1rem}
.status{text-align:center;margin:.5rem 0;color:#94a3b8;font-size:.9rem}
.nav{text-align:right;margin-bottom:1rem}.nav a{color:#667eea;text-decoration:none}
</style></head><body>
<div class="container">
<div class="nav"><a href="/debate">查看辩论记录 →</a></div>
<h1>🧠 多Agent协同辩论系统</h1>
<p class="subtitle">Multi-Agent Collaborative Multi-Role Debate & Consensus</p>
<div class="card"><h3>🔑 API 配置</h3>
<div class="api-section">
<input type="password" id="apiKey" placeholder="DeepSeek API Key (sk-...)">
<select id="model" style="width:100%;padding:.75rem;background:#0f172a;border:1px solid #475569;border-radius:8px;color:#e2e8f0">
<option value="deepseek-chat">deepseek-chat</option><option value="deepseek-reasoner">deepseek-reasoner</option></select>
</div></div>
<div class="card"><h3>📋 辩论议题</h3>
<textarea id="topic" placeholder="输入辩论议题，例如：人工智能对人类利大于弊"></textarea></div>
<div class="card"><h3>🎭 选择参与角色 <span id="roleCount" style="font-weight:normal;font-size:.9rem;color:#94a3b8;"></span></h3>
<div class="roles-grid" id="rolesGrid"></div></div>
<div class="card"><h3>⚙️ 辩论设置</h3>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:1rem">
<div><label style="color:#94a3b8">交叉辩论轮次</label><input type="number" id="rounds" value="3" min="1" max="5"></div>
</div></div>
<button class="btn btn-primary" id="startBtn" onclick="startDebate()">🚀 开始辩论</button>
<div class="status" id="status"></div>
</div>
<script>
const _ROLES = ''' + json.dumps({rid: {"name":r["name"],"emoji":r["emoji"],"color":r["color"],"description":r["description"]} for rid,r in ROLES.items()}, ensure_ascii=False) + r''';
const ORDER = ''' + json.dumps(ROLE_ORDER) + r''';
function renderRoles() {
  document.getElementById('rolesGrid').innerHTML = ORDER.filter(r=>_ROLES[r]).map(id=>{
    const r=_ROLES[id];
    return '<div class="role-chip selected" data-role="'+id+'" onclick="this.classList.toggle(\'selected\');updateCount()" style="border-color:'+r.color+'40"><span class="emoji">'+r.emoji+'</span><div><div class="name">'+r.name+'</div><div class="desc">'+r.description+'</div></div></div>';
  }).join('');
  updateCount();
}
function updateCount(){document.getElementById('roleCount').textContent='(已选 '+document.querySelectorAll('.role-chip.selected').length+' 个)'}
function getSelectedRoles(){return Array.from(document.querySelectorAll('.role-chip.selected')).map(c=>c.dataset.role)}
async function startDebate(){
  const topic=document.getElementById('topic').value.trim();
  const apiKey=document.getElementById('apiKey').value.trim();
  if(!topic)return alert('请输入辩论议题');
  if(!apiKey)return alert('请输入 DeepSeek API Key');
  const btn=document.getElementById('startBtn'),st=document.getElementById('status');
  btn.disabled=true;st.textContent='辩论进行中...';
  try{
    const res=await fetch('/api/debate/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({topic,api_key:apiKey,model:document.getElementById('model').value,rounds:parseInt(document.getElementById('rounds').value),roles:getSelectedRoles()})});
    const data=await res.json();
    if(data.error){st.textContent='❌ '+data.error}else{st.textContent='✅ 辩论已开始！ID: '+data.debate_id;window.open('/debate?id='+data.debate_id,'_blank')}
  }catch(e){st.textContent='❌ 连接失败: '+e.message}
  btn.disabled=false;
}
renderRoles();
</script></body></html>'''

    HTML_DEBATE = r'''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>实时辩论监控</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Microsoft YaHei',monospace;background:#0f172a;color:#e2e8f0;min-height:100vh}
.header{background:#1e293b;padding:1rem 2rem;border-bottom:1px solid #334155;display:flex;justify-content:space-between;align-items:center}
.header h2{font-size:1.2rem}
.topic-badge{background:#667eea;padding:.25rem .75rem;border-radius:20px;font-size:.85rem}
.main{display:flex;height:calc(100vh - 60px)}
.sidebar{width:260px;background:#1e293b;padding:1rem;overflow-y:auto;border-right:1px solid #334155}
.sidebar h3{color:#94a3b8;margin-bottom:.75rem;font-size:.85rem;text-transform:uppercase}
.agent-card{display:flex;align-items:center;gap:.5rem;padding:.5rem .75rem;margin-bottom:.5rem;border-radius:8px;background:#0f172a;cursor:pointer;transition:all .2s;border:1px solid transparent;border-left-width:3px}
.agent-card:hover{border-color:#475569}.agent-card .emoji{font-size:1.3rem}
.agent-card .name{font-size:.9rem;font-weight:500}.agent-card .score{margin-left:auto;font-weight:700;font-size:.85rem}
.content-area{flex:1;padding:1.5rem;overflow-y:auto}
.phase-header{text-align:center;padding:1rem;margin-bottom:1.5rem;background:linear-gradient(135deg,#667eea22,#764ba222);border-radius:12px;border:1px solid #667eea44}
.phase-header .phase-title{font-size:1.3rem;font-weight:700;color:#667eea}
.speech-card{margin-bottom:1rem;padding:1rem;border-radius:8px;background:#1e293b;border-left:4px solid #667eea;animation:fadeIn .3s}
@keyframes fadeIn{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
.speech-card .speaker{display:flex;align-items:center;gap:.5rem;margin-bottom:.5rem}
.speech-card .speaker-name{font-weight:600}.speech-card .speaker-role{font-size:.8rem;color:#94a3b8}
.speech-card .content{line-height:1.7;color:#cbd5e1}
.vote-card{margin-bottom:1rem;padding:1rem;border-radius:8px;background:#1e293b;border-left:4px solid #f59e0b}
.vote-card .score-big{font-size:2rem;font-weight:700;color:#f59e0b}
.report-section{padding:1.5rem;background:#1e293b;border-radius:12px;border:2px solid #667eea;margin-top:1rem;white-space:pre-wrap;line-height:1.8}
.placeholder{text-align:center;color:#64748b;padding:4rem}
.status-bar{padding:.5rem 1rem;background:#0f172a;border-bottom:1px solid #334155;display:flex;gap:1rem;font-size:.85rem;color:#94a3b8}
.status-dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#22c55e;animation:pulse 1.5s infinite}
@keyframes pulse{50%{opacity:.4}}
</style></head><body>
<div class="header"><h2>🧠 多Agent协同辩论 · 实时监控</h2>
<span class="topic-badge" id="topicDisplay">等待辩论开始...</span></div>
<div class="status-bar">
<span><span class="status-dot"></span> 实时连接</span>
<span id="phaseInfo">等待中...</span><span id="msgCount">消息: 0</span></div>
<div class="main">
<div class="sidebar" id="sidebar"><h3>参与角色</h3><div id="agentList"></div></div>
<div class="content-area" id="content">
<div class="placeholder"><div style="font-size:4rem;margin-bottom:1rem">🧠</div>
<h3>等待辩论开始</h3><p style="margin-top:.5rem">在首页配置议题并启动辩论后，此处将实时显示辩论过程。</p>
<a href="/" style="color:#667eea">← 返回首页配置辩论</a></div></div></div>
<script>
let msgCount=0,agents={};
const ws=new WebSocket('ws://'+window.location.host+'/ws/debate/'+(new URLSearchParams(window.location.search).get('id')||'unknown'));
ws.onmessage=ev=>{const{type,data}=JSON.parse(ev.data);handle(type,data)};
ws.onclose=()=>{document.querySelector('.status-dot').style.background='#ef4444';document.querySelector('.status-dot').style.animation='none'};
function handle(type,data){
 if(type==='phase'){document.getElementById('phaseInfo').textContent=data.title;const c=document.getElementById('content');if(c.querySelector('.placeholder'))c.innerHTML='';c.insertAdjacentHTML('beforeend','<div class="phase-header"><div class="phase-title">📌 '+data.title+'</div></div>')}
 else if(type==='speech'){msgCount++;document.getElementById('msgCount').textContent='消息: '+msgCount;agents[data.role]={name:data.name,emoji:data.emoji,color:data.color};const c=document.getElementById('content');if(c.querySelector('.placeholder'))c.innerHTML='';c.insertAdjacentHTML('beforeend','<div class="speech-card" style="border-left-color:'+data.color+'"><div class="speaker"><span class="emoji">'+data.emoji+'</span><span class="speaker-name" style="color:'+data.color+'">'+data.name+'</span></div><div class="content">'+escapeHtml(data.content)+'</div></div>');c.scrollTop=c.scrollHeight;updateSidebar()}
 else if(type==='vote'){const c=document.getElementById('content');c.insertAdjacentHTML('beforeend','<div class="vote-card"><div class="speaker"><span>'+data.emoji+'</span><span style="color:'+data.color+'">'+data.name+'</span></div><div class="score-big">'+(data.score||'?')+'/10</div><div class="content">'+escapeHtml(data.content)+'</div></div>');c.scrollTop=c.scrollHeight}
 else if(type==='done'){document.querySelector('.status-dot').style.background='#f59e0b';document.querySelector('.status-dot').style.animation='none';document.getElementById('phaseInfo').textContent='辩论结束';if(data.report){document.getElementById('content').insertAdjacentHTML('beforeend','<div class="report-section"><h3>📋 最终共识报告</h3>'+escapeHtml(data.report)+'</div>')}}
}
function updateSidebar(){document.getElementById('agentList').innerHTML=Object.values(agents).map(a=>'<div class="agent-card" style="border-left-color:'+a.color+'"><span class="emoji">'+a.emoji+'</span><span class="name">'+a.name+'</span><span class="score">-</span></div>').join('')}
function escapeHtml(t){const d=document.createElement('div');d.textContent=t;return d.innerHTML}
setInterval(()=>{if(ws.readyState===1)ws.send('ping')},30000);
</script></body></html>'''

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request):
        return HTMLResponse(HTML_INDEX)

    @app.get("/debate", response_class=HTMLResponse)
    async def debate(request: Request):
        return HTMLResponse(HTML_DEBATE)

    @app.websocket("/ws/debate/{debate_id}")
    async def ws_debate(websocket: WebSocket, debate_id: str):
        await websocket.accept(); ws_clients.append(websocket)
        try:
            while True:
                data = await websocket.receive_text()
                if data == "ping": await websocket.send_text("pong")
        except WebSocketDisconnect:
            ws_clients.remove(websocket)

    @app.post("/api/debate/start")
    async def start(request: Request):
        body = await request.json()
        topic = body.get("topic",""); api_key = body.get("api_key","")
        if not topic: return {"error":"Topic required"}
        if not api_key: return {"error":"API Key required"}
        debate_id = f"debate_{int(time.time())}"

        llm = LLM(api_key=api_key, model=body.get("model", CONFIG["model"]))
        debate = Debate(llm)

        def broadcast(typ, data):
            payload = json.dumps({"type":typ,"data":data},ensure_ascii=False)
            for ws in ws_clients:
                try: asyncio.run_coroutine_threadsafe(ws.send_text(payload), asyncio.get_event_loop())
                except: pass
        debate.set_callback(broadcast)

        def run():
            try: debate.run(topic=topic, rounds=body.get("rounds",3),
                           roles=body.get("roles",ROLE_ORDER))
            except Exception as e: print(f"Error: {e}")
        threading.Thread(target=run, daemon=True).start()
        return {"debate_id":debate_id,"status":"started"}

    return app


# X. 主入口
if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="多Agent协同辩论系统 MVP",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python app.py --key sk-xxxxx --topic "人工智能对人类利大于弊"
  python app.py --key sk-xxxxx --topic "远程办公比办公室更高效" --rounds 2
  python app.py --key sk-xxxxx --web              # 仅启动Web界面
  python app.py --key sk-xxxxx --topic "高校应取消考试" --web  # 辩论+Web
""")
    p.add_argument("--topic","-t", help="辩论议题")
    p.add_argument("--key","-k", help="DeepSeek API Key")
    p.add_argument("--rounds","-r", type=int, default=CONFIG["default_rounds"])
    p.add_argument("--web","-w", action="store_true", help="启动Web可视化界面")
    p.add_argument("--port", type=int, default=CONFIG["web_port"])
    p.add_argument("--model","-m", default=CONFIG["model"])
    p.add_argument("--roles", nargs="+", help="指定参与角色")
    args = p.parse_args()

    api_key = args.key or CONFIG["api_key"] or os.getenv("DEEPSEEK_API_KEY","")
    if not api_key:
        print("\n⚠️  请设置 DeepSeek API Key（以下任一方式）：")
        print("  export DEEPSEEK_API_KEY=sk-xxxxx")
        print("  python app.py --key sk-xxxxx --topic '...'\n")
        sys.exit(1)

    CONFIG["api_key"] = api_key
    CONFIG["model"] = args.model

    if args.web:
        import uvicorn
        webapp = create_web_app()
        host = CONFIG["web_host"]; port = args.port
        print(f"\n  🧠 多Agent协同辩论系统")
        print(f"  🌐 Web界面: http://localhost:{port}")
        print(f"  📡 WebSocket: ws://localhost:{port}/ws/debate/{{id}}\n")

        if args.topic:
            # 如果有topic，在后台启动辩论
            llm = LLM(api_key=api_key, model=args.model)
            debate = Debate(llm)
            def bg_debate():
                debate.run(topic=args.topic, rounds=args.rounds,
                          roles=args.roles or ROLE_ORDER)
            threading.Thread(target=bg_debate, daemon=True).start()
            print(f"  🚀 后台辩论已启动: {args.topic}\n")

        uvicorn.run(webapp, host=host, port=port)
    elif args.topic:
        llm = LLM(api_key=api_key, model=args.model)
        debate = Debate(llm)
        debate.run(topic=args.topic, rounds=args.rounds,
                   roles=args.roles or ROLE_ORDER)
    else:
        # 交互模式
        print(f"\n{'='*60}\n  🧠 多Agent协同辩论系统 (交互模式)\n{'='*60}")
        topic = input("\n请输入辩论议题: ").strip()
        if not topic:
            print("已取消。")
            sys.exit(0)
        rounds = input(f"交叉辩论轮次 (默认{CONFIG['default_rounds']}): ").strip()
        rounds = int(rounds) if rounds.isdigit() else CONFIG["default_rounds"]
        print(f"\n可用角色: {', '.join(f'{ROLES[r]["emoji"]}{ROLES[r]["name"]}' for r in ROLE_ORDER)}")
        sel = input("选择角色 (输入编号用逗号分隔，回车=全部): ").strip()
        if sel:
            idxs = [int(x.strip())-1 for x in sel.split(",") if x.strip().isdigit()]
            active = [ROLE_ORDER[i] for i in idxs if 0 <= i < len(ROLE_ORDER)]
        else:
            active = ROLE_ORDER

        llm = LLM(api_key=api_key, model=args.model)
        debate = Debate(llm)
        debate.run(topic=topic, rounds=rounds, roles=active)
