"""Prompt templates for each debate phase."""


def opening_statement_prompt(topic: str, role_name: str) -> str:
    return f"""【辩论议题】{topic}

【当前阶段】立场陈述（第1阶段）

请你围绕上述议题，以{role_name}的身份发表你的立场陈述。
内容包括：
1. 你对这个议题的核心立场是什么？
2. 支撑你立场的主要论点（2-3个）
3. 你认为最关键的讨论维度是什么？

请直接以第一人称发言。控制在200字以内。"""


def rebuttal_prompt(topic: str, role_name: str, target_statement: str,
                    target_role: str, round_num: int) -> str:
    return f"""【辩论议题】{topic}

【当前阶段】交叉辩论 第{round_num}轮（第2阶段）

【{target_role}的观点】
{target_statement}

请你以{role_name}的身份，对上述{target_role}的观点进行回应：
1. 你同意哪些点？为什么？
2. 你不同意哪些点？为什么？
3. 请提出你的反驳论点或补充视角。

请直接发言，控制在200字以内。"""


def free_discussion_prompt(topic: str, role_name: str,
                           recent_discussion: str) -> str:
    return f"""【辩论议题】{topic}

【当前阶段】自由讨论（第3阶段）

【近期讨论摘要】
{recent_discussion}

请你以{role_name}的身份，在自由讨论中发言。
你可以：
1. 回应其他角色的最新观点
2. 补充你之前没有提到的论点
3. 调整或修正你的立场（如果被说服的话）

请直接发言，控制在200字以内。"""


def consensus_vote_prompt(topic: str, role_name: str,
                          debate_summary: str) -> str:
    return f"""【辩论议题】{topic}

【当前阶段】共识投票（第4阶段）

【辩论全程摘要】
{debate_summary}

你已经听取了所有角色的观点。现在请以{role_name}的身份完成以下任务：

1. 给出你的共识评分（0-10分，0=完全不同意，10=完全同意）
2. 你认为哪些观点达成了共识？
3. 你认为哪些分歧仍然存在？
4. 请提出你的最终建议。

请按以下格式回复：
【共识评分】X/10
【已达成共识】...
【仍存在的分歧】...
【最终建议】..."""


def final_report_prompt(topic: str, all_statements: str,
                        consensus_results: str) -> str:
    return f"""【辩论议题】{topic}

【所有角色发言】
{all_statements}

【共识投票结果】
{consensus_results}

你作为综合者，请生成一份完整的辩论共识报告，包含：

1. 议题概述
2. 核心共识（各方一致同意的点）
3. 核心分歧（仍存在争议的点）
4. 少数派观点（值得关注的非主流观点）
5. 行动建议（基于辩论结论的具体建议）
6. 不确定性声明（目前无法确定的方面）

请用专业报告格式输出。"""
