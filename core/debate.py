"""Debate orchestrator — manages rounds, turns, and moderation."""

import time
from .agent import Agent
from .llm_client import LLMClient
from roles.definitions import ROLES, ROLE_ORDER
from prompts.templates import (
    opening_statement_prompt, rebuttal_prompt,
    free_discussion_prompt, consensus_vote_prompt
)


class DebateOrchestrator:
    """Orchestrates a full multi-agent debate session."""

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
        self.agents: dict[str, Agent] = {}
        self._init_agents()
        self.topic = ""
        self.rounds = 3
        self.history: list[dict] = []
        self.callback = None  # For real-time UI updates

    def _init_agents(self):
        """Create all agents from role definitions."""
        for role_id in ROLE_ORDER:
            if role_id in ROLES:
                self.agents[role_id] = Agent(
                    role_id, ROLES[role_id], self.llm
                )

    def set_callback(self, callback):
        """Set callback for real-time event reporting (WebSocket)."""
        self.callback = callback

    def _emit(self, event_type: str, data: dict):
        """Emit an event via callback if set."""
        if self.callback:
            self.callback(event_type, data)
        self.history.append({"type": event_type, **data})

    def run(self, topic: str, rounds: int = 3,
            active_roles: list[str] = None) -> dict:
        """Run a full debate and return results."""
        self.topic = topic
        self.rounds = rounds
        for agent in self.agents.values():
            agent.reset()

        active = active_roles or ROLE_ORDER
        debaters = [
            self.agents[rid] for rid in active
            if rid in self.agents and rid != "moderator"
        ]
        moderator = self.agents.get("moderator")
        synthesizer = self.agents.get("synthesizer")

        print(f"\n{'='*60}")
        print(f"  多Agent协同辩论系统")
        print(f"  议题: {topic}")
        print(f"  参与角色: {len(debaters)} 个")
        print(f"  辩论轮次: {rounds} 轮")
        print(f"{'='*60}\n")

        # Phase 1: Opening Statements
        self._emit("phase", {"phase": "opening", "title": "立场陈述"})
        openings = {}
        for agent in debaters:
            statement = agent.opening_statement(topic, opening_statement_prompt)
            openings[agent.role_id] = statement
            self._emit("speech", {
                "phase": "opening",
                "role": agent.role_id,
                "name": agent.name,
                "emoji": agent.emoji,
                "content": statement,
                "color": agent.color,
            })
            print(f"  [{agent.emoji} {agent.name}]\n  {statement}\n")
            time.sleep(0.3)

        # Moderator summary of openings
        if moderator:
            mod_msg = (
                f"【议题】{topic}\n"
                f"立场陈述阶段已结束。请用一段话总结各方的核心立场和主要分歧。"
            )
            mod_summary = moderator.think(mod_msg)
            self._emit("speech", {
                "phase": "moderation",
                "role": "moderator",
                "name": moderator.name,
                "emoji": moderator.emoji,
                "content": mod_summary,
                "color": moderator.color,
            })
            print(f"  [{moderator.emoji} {moderator.name} 阶段总结]\n  {mod_summary}\n")

        # Phase 2: Rebuttal Rounds
        for r in range(1, rounds + 1):
            self._emit("phase", {"phase": f"rebuttal_{r}", "title": f"交叉辩论 第{r}轮"})
            print(f"\n--- 第{r}轮交叉辩论 ---\n")

            # Each agent responds to the previous speaker
            for i, agent in enumerate(debaters):
                target_idx = (i - 1) % len(debaters)
                target = debaters[target_idx]
                target_statement = target.memory[-1]["response"] if target.memory else ""

                rebuttal = agent.rebut(
                    topic, target_statement, target.name, r, rebuttal_prompt
                )
                self._emit("speech", {
                    "phase": f"rebuttal_r{r}",
                    "role": agent.role_id,
                    "name": agent.name,
                    "emoji": agent.emoji,
                    "content": rebuttal,
                    "target": target.role_id,
                    "color": agent.color,
                })
                print(f"  [{agent.emoji} {agent.name} → 回应 {target.name}]\n  {rebuttal}\n")
                time.sleep(0.3)

        # Phase 3: Free Discussion
        self._emit("phase", {"phase": "free_discussion", "title": "自由讨论"})
        discussion_summary = self._summarize_discussion(debaters)

        for agent in debaters:
            free_speech = agent.free_discuss(
                topic, discussion_summary, free_discussion_prompt
            )
            self._emit("speech", {
                "phase": "free_discussion",
                "role": agent.role_id,
                "name": agent.name,
                "emoji": agent.emoji,
                "content": free_speech,
                "color": agent.color,
            })
            print(f"  [{agent.emoji} {agent.name}]\n  {free_speech}\n")
            time.sleep(0.3)

        # Phase 4: Consensus Voting
        self._emit("phase", {"phase": "vote", "title": "共识投票"})
        full_summary = self._summarize_full_debate(debaters)
        votes = {}

        for agent in debaters + ([synthesizer] if synthesizer else []):
            vote_result = agent.vote(topic, full_summary, consensus_vote_prompt)
            votes[agent.role_id] = {
                "score": agent.consensus_score,
                "content": vote_result,
            }
            self._emit("vote", {
                "role": agent.role_id,
                "name": agent.name,
                "emoji": agent.emoji,
                "score": agent.consensus_score,
                "content": vote_result,
                "color": agent.color,
            })
            print(f"  [{agent.emoji} {agent.name} 共识评分: {agent.consensus_score}/10]\n  {vote_result}\n")
            time.sleep(0.3)

        # Phase 5: Generate Final Report
        self._emit("phase", {"phase": "report", "title": "最终共识报告"})
        report = self._generate_report(topic, debaters, votes)

        result = {
            "topic": topic,
            "rounds": rounds,
            "agents": [a.to_dict() for a in debaters],
            "votes": votes,
            "report": report,
            "history": self.history,
        }
        self._emit("done", result)
        return result

    def _summarize_discussion(self, debaters: list[Agent]) -> str:
        lines = []
        for a in debaters:
            if a.memory:
                last = a.memory[-1]["response"]
                lines.append(f"[{a.name}]: {last[:150]}")
        return "\n".join(lines)

    def _summarize_full_debate(self, debaters: list[Agent]) -> str:
        lines = []
        for a in debaters:
            all_responses = [
                m["response"] for m in a.memory
                if "response" in m
            ]
            combined = " | ".join(r[:100] for r in all_responses if r)
            lines.append(f"[{a.name}]: {combined}")
        return "\n".join(lines)

    def _generate_report(self, topic: str, debaters: list[Agent],
                         votes: dict) -> str:
        """Use the synthesizer to generate the final report."""
        synthesizer = self.agents.get("synthesizer")
        if not synthesizer:
            return "共识报告生成失败：缺少综合者角色。"

        all_statements = []
        for a in debaters:
            for m in a.memory:
                if "response" in m:
                    all_statements.append(f"[{a.name} ({a.role_id})]: {m['response']}")
        statements_text = "\n".join(all_statements)

        votes_text = "\n".join(
            f"[{self.agents[rid].name}]: {v['content']}"
            for rid, v in votes.items() if rid in self.agents
        )

        from prompts.templates import final_report_prompt
        report_msg = final_report_prompt(topic, statements_text, votes_text)
        report = synthesizer.llm.chat(synthesizer.system_prompt, report_msg)
        return report
