"""Agent class that manages identity, memory, and behavior."""

from datetime import datetime


class Agent:
    """A debate agent with a specific role, memory, and behavior."""

    def __init__(self, role_id: str, role_config: dict, llm_client):
        self.role_id = role_id
        self.name = role_config["name"]
        self.emoji = role_config["emoji"]
        self.color = role_config["color"]
        self.description = role_config["description"]
        self.personality = role_config["personality"]
        self.system_prompt = role_config["system_prompt"]
        self.llm = llm_client

        self.memory: list[dict] = []
        self.stance = None
        self.consensus_score = None
        self.vote_reason = ""

    def reset(self):
        """Reset agent state for a new debate."""
        self.memory = []
        self.stance = None
        self.consensus_score = None
        self.vote_reason = ""

    def think(self, user_message: str, temperature: float = None) -> str:
        """Send a message to the LLM and record the response in memory."""
        response = self.llm.chat(self.system_prompt, user_message, temperature)
        self.memory.append({
            "timestamp": datetime.now().isoformat(),
            "message": user_message,
            "response": response,
        })
        return response

    def opening_statement(self, topic: str, prompt_fn) -> str:
        """Generate opening statement for a debate topic."""
        msg = prompt_fn(topic, self.name)
        response = self.llm.chat(self.system_prompt, msg)
        self.stance = response
        self.memory.append({
            "timestamp": datetime.now().isoformat(),
            "phase": "opening",
            "message": msg,
            "response": response,
        })
        return response

    def rebut(self, topic: str, target_statement: str, target_name: str,
              round_num: int, prompt_fn) -> str:
        """Generate rebuttal to another agent's statement."""
        msg = prompt_fn(topic, self.name, target_statement, target_name, round_num)
        response = self.llm.chat(self.system_prompt, msg)
        self.memory.append({
            "timestamp": datetime.now().isoformat(),
            "phase": f"rebuttal_r{round_num}",
            "target": target_name,
            "message": msg,
            "response": response,
        })
        return response

    def free_discuss(self, topic: str, discussion_summary: str, prompt_fn) -> str:
        """Participate in free discussion."""
        msg = prompt_fn(topic, self.name, discussion_summary)
        response = self.llm.chat(self.system_prompt, msg)
        self.memory.append({
            "timestamp": datetime.now().isoformat(),
            "phase": "free_discussion",
            "message": msg,
            "response": response,
        })
        return response

    def vote(self, topic: str, debate_summary: str, prompt_fn) -> str:
        """Cast vote and provide consensus input."""
        msg = prompt_fn(topic, self.name, debate_summary)
        response = self.llm.chat(self.system_prompt, msg)
        self.memory.append({
            "timestamp": datetime.now().isoformat(),
            "phase": "vote",
            "message": msg,
            "response": response,
        })
        # Parse consensus score from response
        import re
        score_match = re.search(r'共识评分[：:]\s*(\d+)/?10', response)
        if score_match:
            self.consensus_score = int(score_match.group(1))
        self.vote_reason = response
        return response

    def to_dict(self) -> dict:
        return {
            "role_id": self.role_id,
            "name": self.name,
            "emoji": self.emoji,
            "color": self.color,
            "description": self.description,
            "personality": self.personality,
            "stance": self.stance,
            "consensus_score": self.consensus_score,
        }
