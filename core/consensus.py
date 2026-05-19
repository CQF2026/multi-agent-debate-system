"""Consensus engine — position analysis, agreement scoring, synthesis."""

import re
import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ConsensusEngine:
    """Analyzes agent positions and computes consensus metrics."""

    def __init__(self, threshold: float = 0.6):
        self.threshold = threshold
        self.vectorizer = TfidfVectorizer(
            max_features=500,
            stop_words=None,
            ngram_range=(1, 2),
        )

    def analyze(self, positions: dict[str, str],
                votes: dict[str, dict]) -> dict:
        """
        Analyze agent positions and votes to produce consensus metrics.

        Args:
            positions: {role_id: full_statement_text}
            votes: {role_id: {"score": int, "content": str}}
        """
        if len(positions) < 2:
            return {"error": "Need at least 2 positions to analyze."}

        # 1. TF-IDF + Cosine Similarity
        docs = list(positions.values())
        roles = list(positions.keys())
        tfidf_matrix = self.vectorizer.fit_transform(docs)
        sim_matrix = cosine_similarity(tfidf_matrix)

        # 2. Average pairwise similarity
        avg_similarity = float(np.mean(sim_matrix[np.triu_indices_from(
            sim_matrix, k=1)])) if len(roles) > 1 else 0.0

        # 3. Vote score analysis
        vote_scores = []
        for rid, v in votes.items():
            score = v.get("score", 0)
            if isinstance(score, (int, float)) and 0 <= score <= 10:
                vote_scores.append(score)

        avg_vote = float(np.mean(vote_scores)) if vote_scores else 0.0
        vote_std = float(np.std(vote_scores)) if len(vote_scores) > 1 else 0.0

        # 4. Consensus level determination
        consensus_level = self._determine_consensus(avg_vote, avg_similarity, vote_std)

        # 5. Cluster positions
        clusters = self._cluster_positions(roles, sim_matrix)

        # 6. Identify minority opinions
        minority_opinions = self._identify_minority(roles, sim_matrix, positions)

        # 7. Extract key themes
        key_themes = self._extract_key_themes(docs, roles)

        return {
            "average_similarity": round(avg_similarity, 3),
            "average_vote": round(avg_vote, 1),
            "vote_std": round(vote_std, 2),
            "consensus_level": consensus_level,
            "clusters": clusters,
            "minority_opinions": minority_opinions,
            "key_themes": key_themes,
            "threshold": self.threshold,
        }

    def _determine_consensus(self, avg_vote: float, avg_sim: float,
                             vote_std: float) -> str:
        """Determine consensus level based on metrics."""
        if avg_vote >= 7.5 and avg_sim > 0.5 and vote_std < 2.0:
            return "强共识"
        elif avg_vote >= 5.5 and avg_sim > 0.3:
            return "中等共识"
        elif avg_vote >= 3.5:
            return "弱共识"
        else:
            return "无共识"

    def _cluster_positions(self, roles: list[str],
                           sim_matrix: np.ndarray) -> list[dict]:
        """Cluster agents by position similarity."""
        clusters = []
        visited = set()

        for i, role in enumerate(roles):
            if role in visited:
                continue
            cluster = [role]
            visited.add(role)
            for j in range(i + 1, len(roles)):
                if roles[j] not in visited and sim_matrix[i][j] > self.threshold:
                    cluster.append(roles[j])
                    visited.add(roles[j])
            clusters.append({"members": cluster, "size": len(cluster)})

        return clusters

    def _identify_minority(self, roles: list[str],
                           sim_matrix: np.ndarray,
                           positions: dict[str, str]) -> list[dict]:
        """Identify minority opinions (low similarity to others)."""
        minority = []
        for i, role in enumerate(roles):
            avg_sim = float(np.mean([
                sim_matrix[i][j] for j in range(len(roles)) if j != i
            ])) if len(roles) > 1 else 1.0

            if avg_sim < 0.3:
                summary = positions.get(role, "")[:150]
                minority.append({
                    "role": role,
                    "avg_similarity": round(avg_sim, 3),
                    "summary": summary,
                })

        return sorted(minority, key=lambda x: x["avg_similarity"])

    def _extract_key_themes(self, docs: list[str],
                            roles: list[str]) -> list[dict]:
        """Extract key themes from TF-IDF features."""
        try:
            feature_names = self.vectorizer.get_feature_names_out()
            tfidf_matrix = self.vectorizer.transform(docs)
            sum_tfidf = np.array(tfidf_matrix.sum(axis=0)).flatten()

            top_indices = np.argsort(sum_tfidf)[-15:][::-1]
            themes = [
                {"term": feature_names[i], "weight": round(float(sum_tfidf[i]), 3)}
                for i in top_indices
                if sum_tfidf[i] > 0
            ]
            return themes[:10]
        except Exception:
            return []


def parse_vote_scores(vote_text: str) -> float:
    """Extract numeric score from vote text."""
    match = re.search(r'共识评分[：:]\s*(\d+(?:\.\d+)?)/?10', vote_text)
    if match:
        return float(match.group(1))
    match = re.search(r'[（(]?\s*(\d+(?:\.\d+)?)\s*/\s*10\s*[）)]?', vote_text)
    if match:
        return float(match.group(1))
    return 0.0
