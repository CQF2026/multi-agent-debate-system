# 多Agent协同化多角色智能辩论与共识生成系统

Multi-Agent Collaborative Multi-Role Intelligent Debate & Consensus Generation System

## 简介

基于 LLM 的多 Agent 协同辩论系统。10 个专家角色围绕议题进行结构化辩论，最终通过共识引擎生成综合报告。

## 快速开始

```bash
# 安装依赖
pip install openai fastapi uvicorn jinja2 scikit-learn

# CLI 辩论
python app.py --key sk-xxxxx --topic "你的议题"

# Web 可视化界面
python app.py --key sk-xxxxx --web
```

或双击 `run.bat` 一键启动。

## 核心功能

- **10 个专家角色**：主持者、正反方、分析师、伦理学家、创新者、怀疑者、实用主义者、未来学家、综合者
- **6 阶段辩论流程**：立场陈述 → 交叉辩论 → 自由讨论 → 共识投票 → 共识分析 → 最终报告
- **TF-IDF 共识引擎**：余弦相似度分析、观点聚类、少数派观点识别
- **Web 实时监控**：WebSocket 推送，实时观察每个 Agent 发言
- **单文件 MVP**：app.py 包含全部代码，丢到哪都能跑

## 角色一览

| 角色 | 职责 |
|------|------|
| 🎤 主持者 | 控制辩论节奏，总结阶段性成果 |
| 👍 正方 | 支持议题，提出正面论据 |
| 👎 反方 | 质疑议题，指出风险和问题 |
| 📊 分析师 | 数据驱动分析，成本收益评估 |
| ⚖️ 伦理学家 | 道德伦理维度考量 |
| 💡 创新者 | 提出新颖视角和解决方案 |
| 🔍 怀疑者 | 严格检验逻辑漏洞 |
| 🔧 实用主义者 | 可行性评估，落地实施建议 |
| 🔮 未来学家 | 长期影响和趋势预测 |
| 🧩 综合者 | 整合各方观点，形成共识草案 |

## 技术栈

- Python 3 + FastAPI + WebSocket
- DeepSeek API (OpenAI-compatible)
- scikit-learn (TF-IDF + Cosine Similarity)
- Jinja2 (Web templates)

## 项目结构

```
├── app.py              # 单文件完整 MVP
├── run.bat             # Windows 一键启动
├── main.py             # CLI 入口（模块版）
├── web_app.py          # Web 入口（模块版）
├── config.py           # 配置
├── core/
│   ├── agent.py        # Agent 类
│   ├── debate.py       # 辩论编排引擎
│   ├── consensus.py    # 共识引擎
│   └── llm_client.py   # LLM API 客户端
├── roles/
│   └── definitions.py  # 10 个角色定义
├── prompts/
│   └── templates.py    # 提示词模板
├── storage/
│   └── db.py           # SQLite 持久化
└── web/
    └── templates/       # HTML 模板
```

## License

MIT
