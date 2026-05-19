"""Configuration for Multi-Agent Debate System."""

import os

# DeepSeek API Configuration
LLM_CONFIG = {
    "provider": os.getenv("DEBATE_LLM_PROVIDER", "deepseek"),
    "api_key": os.getenv("DEEPSEEK_API_KEY", "your-deepseek-api-key-here"),
    "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    "model": os.getenv("DEBATE_MODEL", "deepseek-chat"),
    "temperature": 0.8,
    "max_tokens": 1024,
    "timeout": 60,
}

# Debate Configuration
DEBATE_CONFIG = {
    "default_rounds": 3,
    "max_agents_per_side": 5,
    "consensus_threshold": 0.6,
    "max_debate_history": 50,
}

# Web UI Configuration
WEB_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
}

# Storage Configuration
STORAGE_CONFIG = {
    "db_path": "d:/multi-agent-debate/storage/debates.db",
}
