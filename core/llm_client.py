"""LLM API client supporting DeepSeek / OpenAI-compatible APIs."""

from openai import OpenAI


class LLMClient:
    """Unified LLM client for DeepSeek and OpenAI-compatible APIs."""

    def __init__(self, config: dict):
        self.provider = config.get("provider", "deepseek")
        self.model = config.get("model", "deepseek-chat")
        self.temperature = config.get("temperature", 0.8)
        self.max_tokens = config.get("max_tokens", 1024)
        self.timeout = config.get("timeout", 60)

        self.client = OpenAI(
            api_key=config.get("api_key", "your-api-key-here"),
            base_url=config.get("base_url", "https://api.deepseek.com"),
            timeout=self.timeout,
        )

    def chat(self, system_prompt: str, user_message: str,
             temperature: float = None) -> str:
        """Send a chat completion request and return the response text."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=temperature or self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"[API Error: {e}]"

    def chat_with_history(self, messages: list, temperature: float = None) -> str:
        """Send a multi-turn chat request with conversation history."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature or self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"[API Error: {e}]"
