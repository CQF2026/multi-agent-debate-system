#!/usr/bin/env python3
"""Multi-Agent Collaborative Multi-Role Intelligent Debate & Consensus System.

Usage:
    python main.py --topic "Your debate topic" --rounds 3

Configuration: Edit config.py or set environment variables:
    DEEPSEEK_API_KEY = your DeepSeek API key
"""

import argparse
import sys

from config import LLM_CONFIG, DEBATE_CONFIG
from core.llm_client import LLMClient
from core.debate import DebateOrchestrator
from core.consensus import ConsensusEngine
from roles.definitions import ROLE_ORDER


def main():
    parser = argparse.ArgumentParser(
        description="多Agent协同化多角色智能辩论与共识生成系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --topic "AGI should be regulated by governments"
  python main.py --topic "远程办公比办公室办公更高效" --rounds 2
  python main.py --topic "高校应取消考试制度" --roles proponent opponent analyst skeptic
  python main.py --api-key sk-xxxxx --topic "人工智能对人类利大于弊"
        """,
    )
    parser.add_argument("--topic", "-t", type=str, required=True,
                        help="辩论议题")
    parser.add_argument("--rounds", "-r", type=int,
                        default=DEBATE_CONFIG["default_rounds"],
                        help=f"交叉辩论轮次 (默认: {DEBATE_CONFIG['default_rounds']})")
    parser.add_argument("--roles", nargs="+", default=ROLE_ORDER,
                        help="参与辩论的角色 (默认: 全部10个角色)")
    parser.add_argument("--api-key", type=str, default=None,
                        help="DeepSeek API Key")
    parser.add_argument("--model", type=str, default=LLM_CONFIG["model"],
                        help="使用的模型")
    parser.add_argument("--no-consensus", action="store_true",
                        help="不运行共识分析")
    args = parser.parse_args()

    # Configure LLM
    llm_config = dict(LLM_CONFIG)
    if args.api_key:
        llm_config["api_key"] = args.api_key
    llm_config["model"] = args.model

    if llm_config["api_key"] == "your-deepseek-api-key-here":
        print("⚠️  请设置 DeepSeek API Key：")
        print("   方法1: export DEEPSEEK_API_KEY=sk-xxxxx")
        print("   方法2: python main.py --api-key sk-xxxxx --topic '...'")
        print("   方法3: 编辑 config.py 修改 api_key\n")
        sys.exit(1)

    role_ids = [r for r in args.roles if r in ROLE_ORDER]
    if len(role_ids) < 2:
        print("⚠️  至少需要2个参与角色。")
        sys.exit(1)

    print(f"  LLM: {llm_config['provider']} / {llm_config['model']}")
    print(f"  API: {llm_config['base_url']}")

    # Initialize
    client = LLMClient(llm_config)
    debate = DebateOrchestrator(client)

    # Run debate
    result = debate.run(
        topic=args.topic,
        rounds=args.rounds,
        active_roles=role_ids,
    )

    # Consensus Analysis
    if not args.no_consensus:
        print(f"\n{'='*60}")
        print("  共识分析结果")
        print(f"{'='*60}\n")

        engine = ConsensusEngine(
            threshold=DEBATE_CONFIG["consensus_threshold"]
        )

        positions = {}
        for a_id, agent in debate.agents.items():
            if agent.stance:
                positions[a_id] = agent.stance

        votes = {
            rid: {"score": info["score"], "content": info["content"][:200]}
            for rid, info in result["votes"].items()
        }

        analysis = engine.analyze(positions, votes)

        print(f"  📊 平均相似度: {analysis['average_similarity']}")
        print(f"  📈 平均共识评分: {analysis['average_vote']}/10")
        print(f"  📉 评分标准差: {analysis['vote_std']}")
        print(f"  🏷️  共识等级: {analysis['consensus_level']}")

        if analysis.get("clusters"):
            print(f"\n  🗂️  观点聚类 ({len(analysis['clusters'])} 组):")
            for i, cluster in enumerate(analysis["clusters"], 1):
                members = ", ".join(
                    debate.agents[m].name if m in debate.agents else m
                    for m in cluster["members"]
                )
                print(f"     第{i}组 ({cluster['size']}人): {members}")

        if analysis.get("minority_opinions"):
            print(f"\n  🔍 少数派观点:")
            for op in analysis["minority_opinions"]:
                name = debate.agents.get(op["role"])
                name = name.name if name else op["role"]
                print(f"     [{name}] (相似度: {op['avg_similarity']})")
                print(f"     {op['summary'][:120]}...\n")

        if analysis.get("key_themes"):
            print(f"  🏷️  关键词主题: ", end="")
            print(", ".join(t["term"] for t in analysis["key_themes"][:8]))

        result["analysis"] = analysis

    # Print Final Report
    print(f"\n{'='*60}")
    print("  最终共识报告")
    print(f"{'='*60}\n")
    print(result["report"])
    print(f"\n{'='*60}\n")

    print("✅ 辩论完成。启动 Web UI: python web_app.py")
    return result


if __name__ == "__main__":
    main()
