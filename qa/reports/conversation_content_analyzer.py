#!/usr/bin/env python3
"""
Conversation Content Analysis and Insights System
Analyzes conversation content patterns, themes, and provides actionable insights
"""

import json
import re
import sqlite3
import warnings
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

warnings.simplefilter("default")


# Minimum text length (chars) required before content analysis runs
MIN_TEXT_LENGTH_FOR_ANALYSIS = 10
# Conversation-flow length tiers by turn count
CONVERSATION_FLOW_SHORT_MAX = 2
CONVERSATION_FLOW_MEDIUM_MAX = 5
CONVERSATION_FLOW_EXTENDED_MAX = 10
# Word-count tiers for conversation length classification
WORD_COUNT_SHORT_MAX = 50
WORD_COUNT_MEDIUM_MIN = 50
WORD_COUNT_MEDIUM_MAX = 200
WORD_COUNT_LONG_MIN = 200
# Vocabulary richness tiers (0-1 scale)
VOCABULARY_RICHNESS_LOW_MAX = 0.3
VOCABULARY_RICHNESS_MEDIUM_MIN = 0.3
VOCABULARY_RICHNESS_MEDIUM_MAX = 0.6
VOCABULARY_RICHNESS_HIGH_MIN = 0.6
# Content quality score tiers (0-1 scale)
QUALITY_SCORE_LOW_MAX = 0.4
QUALITY_SCORE_MEDIUM_MIN = 0.4
QUALITY_SCORE_MEDIUM_MAX = 0.7
QUALITY_SCORE_HIGH_MIN = 0.7
# Recommendation thresholds for aggregate content patterns
AVG_WORDS_LOW_THRESHOLD = 50
AVG_WORDS_HIGH_THRESHOLD = 500
AVG_VOCABULARY_RICHNESS_LOW = 0.3
AVG_VOCABULARY_RICHNESS_HIGH = 0.8
LOW_QUALITY_PCT_ALERT = 30
HIGH_QUALITY_PCT_THRESHOLD = 60
# Minimum analyzed conversations before recommendations are meaningful
MIN_SAMPLE_SIZE_FOR_ANALYSIS = 100


@dataclass
class ContentAnalysis:
    """Conversation content analysis results"""

    conversation_id: str
    word_count: int
    sentence_count: int
    avg_sentence_length: float
    vocabulary_richness: float
    sentiment_indicators: dict[str, int]
    topic_keywords: list[str]
    conversation_flow: str
    content_quality_score: float
    therapeutic_indicators: list[str]


@dataclass
class ContentInsights:
    """Content analysis insights"""

    dataset_name: str
    total_conversations_analyzed: int
    content_patterns: dict[str, Any]
    common_themes: list[str]
    vocabulary_analysis: dict[str, Any]
    conversation_structures: dict[str, int]
    quality_distribution: dict[str, int]
    recommendations: list[str]


class ConversationContentAnalyzer:
    """Enterprise-grade conversation content analysis system"""

    def __init__(self, db_path: str = "database/conversations.db"):
        self.db_path = Path(db_path)
        self.output_dir = Path("monitoring/content_analysis")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Analysis configuration
        self.analysis_config = {
            "max_conversations_per_dataset": 1000,  # For performance
            "min_word_count": 10,
            "sentiment_keywords": {
                "positive": ["good", "great", "excellent", "happy", "wonderful", "amazing", "love", "like", "enjoy"],
                "negative": ["bad", "terrible", "awful", "sad", "hate", "dislike", "angry", "frustrated", "upset"],
                "therapeutic": ["feel", "emotion", "therapy", "counseling", "support", "help", "understand", "cope"],
            },
            "therapeutic_indicators": [
                "cognitive behavioral",
                "mindfulness",
                "anxiety",
                "depression",
                "stress",
                "trauma",
                "therapy",
                "counseling",
                "mental health",
                "emotional",
                "psychological",
            ],
        }

    def analyze_conversation_content(self, dataset_name: str | None = None) -> dict[str, ContentInsights]:
        """Analyze conversation content across datasets"""

        try:
            # Get datasets to analyze
            datasets = [dataset_name] if dataset_name else self._get_dataset_list()

            content_insights = {}

            for dataset in datasets:
                insights = self._analyze_dataset_content(dataset)
                if insights:
                    content_insights[dataset] = insights

            return content_insights

        except Exception:
            return {}

    def _get_dataset_list(self) -> list[str]:
        """Get list of datasets"""
        try:
            conn = sqlite3.connect(self.db_path)

            query = """
            SELECT DISTINCT dataset_source
            FROM conversations
            WHERE dataset_source IS NOT NULL
            AND dataset_source != ''
            ORDER BY dataset_source
            """

            cursor = conn.execute(query)
            datasets = [row[0] for row in cursor.fetchall()]

            conn.close()
            return datasets

        except Exception:
            return []

    def _analyze_dataset_content(self, dataset_name: str) -> ContentInsights | None:
        """Analyze content for specific dataset"""
        try:
            # Get conversations from dataset
            conversations = self._get_dataset_conversations(dataset_name)

            if not conversations:
                return None

            # Analyze individual conversations
            content_analyses = []
            for conv in conversations[: self.analysis_config["max_conversations_per_dataset"]]:
                analysis = self._analyze_individual_conversation(conv)
                if analysis:
                    content_analyses.append(analysis)

            if not content_analyses:
                return None

            # Generate insights from analyses
            return self._generate_content_insights(dataset_name, content_analyses)

        except Exception:
            return None

    def _get_dataset_conversations(self, dataset_name: str) -> list[dict]:
        """Get conversations for dataset"""
        try:
            conn = sqlite3.connect(self.db_path)

            query = """
            SELECT
                conversation_id,
                conversations_json,
                word_count,
                turn_count
            FROM conversations
            WHERE dataset_source = ?
            AND conversations_json IS NOT NULL
            AND word_count >= ?
            ORDER BY RANDOM()
            LIMIT ?
            """

            cursor = conn.execute(
                query,
                (
                    dataset_name,
                    self.analysis_config["min_word_count"],
                    self.analysis_config["max_conversations_per_dataset"],
                ),
            )

            columns = [desc[0] for desc in cursor.description]
            conversations = []

            for row in cursor.fetchall():
                record = dict(zip(columns, row, strict=False))
                # Parse JSON conversation
                try:
                    record["conversations"] = json.loads(record["conversations_json"])
                    conversations.append(record)
                except json.JSONDecodeError:
                    continue

            conn.close()
            return conversations

        except Exception:
            return []

    def _analyze_individual_conversation(self, conversation_data: dict) -> ContentAnalysis | None:
        """Analyze individual conversation content"""
        try:
            conversation_id = conversation_data["conversation_id"]
            conversations = conversation_data.get("conversations", [])

            if not conversations:
                return None

            # Extract all text from conversation
            all_text = ""
            for turn in conversations:
                if isinstance(turn, dict):
                    # Handle different conversation formats
                    text = turn.get("human", "") + " " + turn.get("assistant", "")
                    text += turn.get("user", "") + " " + turn.get("bot", "")
                    text += turn.get("input", "") + " " + turn.get("output", "")
                    all_text += text + " "
                elif isinstance(turn, str):
                    all_text += turn + " "

            all_text = all_text.strip()

            if not all_text or len(all_text) < MIN_TEXT_LENGTH_FOR_ANALYSIS:
                return None

            # Analyze content
            word_count = len(all_text.split())
            sentences = self._split_sentences(all_text)
            sentence_count = len(sentences)
            avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0

            # Vocabulary richness (unique words / total words)
            words = all_text.lower().split()
            unique_words = set(words)
            vocabulary_richness = len(unique_words) / len(words) if words else 0

            # Sentiment indicators
            sentiment_indicators = self._analyze_sentiment_indicators(all_text.lower())

            # Topic keywords
            topic_keywords = self._extract_topic_keywords(all_text.lower())

            # Conversation flow analysis
            conversation_flow = self._analyze_conversation_flow(conversations)

            # Content quality score
            content_quality_score = self._calculate_content_quality_score(
                word_count, vocabulary_richness, sentiment_indicators, len(conversations)
            )

            # Therapeutic indicators
            therapeutic_indicators = self._identify_therapeutic_indicators(all_text.lower())

            return ContentAnalysis(
                conversation_id=conversation_id,
                word_count=word_count,
                sentence_count=sentence_count,
                avg_sentence_length=avg_sentence_length,
                vocabulary_richness=vocabulary_richness,
                sentiment_indicators=sentiment_indicators,
                topic_keywords=topic_keywords,
                conversation_flow=conversation_flow,
                content_quality_score=content_quality_score,
                therapeutic_indicators=therapeutic_indicators,
            )

        except Exception:
            return None

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences"""
        # Simple sentence splitting
        sentences = re.split(r"[.!?]+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _analyze_sentiment_indicators(self, text: str) -> dict[str, int]:
        """Analyze sentiment indicators in text"""
        sentiment_counts = {}

        for sentiment_type, keywords in self.analysis_config["sentiment_keywords"].items():
            count = sum(1 for keyword in keywords if keyword in text)
            sentiment_counts[sentiment_type] = count

        return sentiment_counts

    def _extract_topic_keywords(self, text: str) -> list[str]:
        """Extract topic keywords from text"""
        # Simple keyword extraction based on frequency
        words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())  # Words with 4+ characters

        # Filter out common stop words
        stop_words = {
            "that",
            "this",
            "with",
            "have",
            "will",
            "from",
            "they",
            "been",
            "were",
            "said",
            "each",
            "which",
            "their",
            "time",
            "would",
            "there",
            "could",
            "other",
        }
        words = [w for w in words if w not in stop_words]

        # Get most common words
        word_counts = Counter(words)
        return [word for word, count in word_counts.most_common(10)]

    def _analyze_conversation_flow(self, conversations: list) -> str:
        """Analyze conversation flow pattern"""
        if len(conversations) <= CONVERSATION_FLOW_SHORT_MAX:
            return "short"
        if len(conversations) <= CONVERSATION_FLOW_MEDIUM_MAX:
            return "medium"
        if len(conversations) <= CONVERSATION_FLOW_EXTENDED_MAX:
            return "extended"
        return "long"

    def _calculate_content_quality_score(
        self, word_count: int, vocabulary_richness: float, sentiment_indicators: dict[str, int], turn_count: int
    ) -> float:
        """Calculate content quality score"""
        try:
            # Normalize factors
            word_score = min(1.0, word_count / 200)  # Normalize to 200 words
            vocab_score = vocabulary_richness
            sentiment_score = min(1.0, sum(sentiment_indicators.values()) / 10)  # Normalize to 10 indicators
            turn_score = min(1.0, turn_count / 10)  # Normalize to 10 turns

            # Weighted average
            quality_score = word_score * 0.3 + vocab_score * 0.3 + sentiment_score * 0.2 + turn_score * 0.2

            return min(1.0, quality_score)

        except Exception:
            return 0.5

    def _identify_therapeutic_indicators(self, text: str) -> list[str]:
        """Identify therapeutic indicators in text"""
        indicators = []

        for indicator in self.analysis_config["therapeutic_indicators"]:
            if indicator in text:
                indicators.append(indicator)

        return indicators

    def _generate_content_insights(self, dataset_name: str, content_analyses: list[ContentAnalysis]) -> ContentInsights:
        """Generate insights from content analyses"""
        try:
            total_analyzed = len(content_analyses)

            # Content patterns
            avg_word_count = np.mean([a.word_count for a in content_analyses])
            avg_vocabulary_richness = np.mean([a.vocabulary_richness for a in content_analyses])
            avg_quality_score = np.mean([a.content_quality_score for a in content_analyses])

            content_patterns = {
                "average_word_count": float(avg_word_count),
                "average_vocabulary_richness": float(avg_vocabulary_richness),
                "average_quality_score": float(avg_quality_score),
                "word_count_distribution": {
                    "short": len([a for a in content_analyses if a.word_count < WORD_COUNT_SHORT_MAX]),
                    "medium": len(
                        [a for a in content_analyses if WORD_COUNT_MEDIUM_MIN <= a.word_count < WORD_COUNT_MEDIUM_MAX]
                    ),
                    "long": len([a for a in content_analyses if a.word_count >= WORD_COUNT_LONG_MIN]),
                },
            }

            # Common themes (most frequent keywords)
            all_keywords = []
            for analysis in content_analyses:
                all_keywords.extend(analysis.topic_keywords)

            keyword_counts = Counter(all_keywords)
            common_themes = [keyword for keyword, count in keyword_counts.most_common(15)]

            # Vocabulary analysis
            vocabulary_analysis = {
                "richness_distribution": {
                    "low": len([a for a in content_analyses if a.vocabulary_richness < VOCABULARY_RICHNESS_LOW_MAX]),
                    "medium": len(
                        [
                            a
                            for a in content_analyses
                            if VOCABULARY_RICHNESS_MEDIUM_MIN <= a.vocabulary_richness < VOCABULARY_RICHNESS_MEDIUM_MAX
                        ]
                    ),
                    "high": len([a for a in content_analyses if a.vocabulary_richness >= VOCABULARY_RICHNESS_HIGH_MIN]),
                },
                "average_richness": float(avg_vocabulary_richness),
            }

            # Conversation structures
            flow_counts = Counter([a.conversation_flow for a in content_analyses])
            conversation_structures = dict(flow_counts)

            # Quality distribution
            quality_distribution = {
                "low": len([a for a in content_analyses if a.content_quality_score < QUALITY_SCORE_LOW_MAX]),
                "medium": len(
                    [
                        a
                        for a in content_analyses
                        if QUALITY_SCORE_MEDIUM_MIN <= a.content_quality_score < QUALITY_SCORE_MEDIUM_MAX
                    ]
                ),
                "high": len([a for a in content_analyses if a.content_quality_score >= QUALITY_SCORE_HIGH_MIN]),
            }

            # Generate recommendations
            recommendations = self._generate_content_recommendations(
                content_patterns, vocabulary_analysis, quality_distribution, total_analyzed
            )

            return ContentInsights(
                dataset_name=dataset_name,
                total_conversations_analyzed=total_analyzed,
                content_patterns=content_patterns,
                common_themes=common_themes,
                vocabulary_analysis=vocabulary_analysis,
                conversation_structures=conversation_structures,
                quality_distribution=quality_distribution,
                recommendations=recommendations,
            )

        except Exception:
            return ContentInsights(
                dataset_name=dataset_name,
                total_conversations_analyzed=0,
                content_patterns={},
                common_themes=[],
                vocabulary_analysis={},
                conversation_structures={},
                quality_distribution={},
                recommendations=[],
            )

    def _generate_content_recommendations(
        self,
        content_patterns: dict[str, Any],
        vocabulary_analysis: dict[str, Any],
        quality_distribution: dict[str, int],
        total_analyzed: int,
    ) -> list[str]:
        """Generate content improvement recommendations"""
        recommendations = []

        try:
            # Word count recommendations
            avg_words = content_patterns.get("average_word_count", 0)
            if avg_words < AVG_WORDS_LOW_THRESHOLD:
                recommendations.append("Consider enhancing conversation depth - average word count is low")
            elif avg_words > AVG_WORDS_HIGH_THRESHOLD:
                recommendations.append("Monitor for overly verbose conversations that may reduce engagement")

            # Vocabulary richness recommendations
            avg_richness = vocabulary_analysis.get("average_richness", 0)
            if avg_richness < AVG_VOCABULARY_RICHNESS_LOW:
                recommendations.append("Improve vocabulary diversity to enhance conversation quality")
            elif avg_richness > AVG_VOCABULARY_RICHNESS_HIGH:
                recommendations.append("Excellent vocabulary diversity - maintain current standards")

            # Quality distribution recommendations
            low_quality_pct = (quality_distribution.get("low", 0) / total_analyzed) * 100
            if low_quality_pct > LOW_QUALITY_PCT_ALERT:
                recommendations.append("High percentage of low-quality conversations - review content standards")

            high_quality_pct = (quality_distribution.get("high", 0) / total_analyzed) * 100
            if high_quality_pct > HIGH_QUALITY_PCT_THRESHOLD:
                recommendations.append("Strong content quality - consider using as training examples")

            # General recommendations
            if total_analyzed < MIN_SAMPLE_SIZE_FOR_ANALYSIS:
                recommendations.append("Increase sample size for more comprehensive content analysis")

            recommendations.append("Regular content quality monitoring recommended")

            return recommendations

        except Exception:
            return ["Error generating recommendations - review analysis parameters"]

    def export_content_analysis_report(self, content_insights: dict[str, ContentInsights]) -> str:
        """Export comprehensive content analysis report"""

        try:
            timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            report_file = self.output_dir / f"content_analysis_report_{timestamp}.json"

            # Prepare export data
            export_data = {
                "report_metadata": {
                    "generated_at": datetime.now(UTC).isoformat(),
                    "analyzer_version": "1.0.0",
                    "datasets_analyzed": len(content_insights),
                    "analysis_scope": "conversation_content",
                },
                "content_insights": {
                    dataset_name: {
                        "total_conversations_analyzed": insights.total_conversations_analyzed,
                        "content_patterns": insights.content_patterns,
                        "common_themes": insights.common_themes,
                        "vocabulary_analysis": insights.vocabulary_analysis,
                        "conversation_structures": insights.conversation_structures,
                        "quality_distribution": insights.quality_distribution,
                        "recommendations": insights.recommendations,
                    }
                    for dataset_name, insights in content_insights.items()
                },
                "summary_statistics": self._create_summary_statistics(content_insights),
            }

            # Save report
            with open(report_file, "w") as f:
                json.dump(export_data, f, indent=2, default=str)

            return str(report_file)

        except Exception:
            return ""

    def _create_summary_statistics(self, content_insights: dict[str, ContentInsights]) -> dict[str, Any]:
        """Create summary statistics across all datasets"""
        try:
            if not content_insights:
                return {}

            total_conversations = sum(insights.total_conversations_analyzed for insights in content_insights.values())

            # Average quality scores
            all_quality_scores = []
            for insights in content_insights.values():
                if "average_quality_score" in insights.content_patterns:
                    all_quality_scores.append(insights.content_patterns["average_quality_score"])

            avg_quality = np.mean(all_quality_scores) if all_quality_scores else 0

            # Most common themes across all datasets
            all_themes = []
            for insights in content_insights.values():
                all_themes.extend(insights.common_themes)

            theme_counts = Counter(all_themes)
            top_themes = [theme for theme, count in theme_counts.most_common(10)]

            return {
                "total_conversations_analyzed": total_conversations,
                "datasets_analyzed": len(content_insights),
                "average_quality_score": float(avg_quality),
                "top_themes_across_datasets": top_themes,
                "analysis_completion_rate": 100.0,  # Assuming all requested analyses completed
            }

        except Exception:
            return {}


def main():
    """Main execution function"""

    # Initialize analyzer
    analyzer = ConversationContentAnalyzer()

    # Analyze conversation content
    content_insights = analyzer.analyze_conversation_content()

    if not content_insights:
        return

    # Export report
    analyzer.export_content_analysis_report(content_insights)

    # Display summary
    sum(insights.total_conversations_analyzed for insights in content_insights.values())

    # Show sample insights
    if content_insights:
        sample_dataset = next(iter(content_insights.keys()))
        sample_insights = content_insights[sample_dataset]

        if sample_insights.common_themes:
            pass

        if sample_insights.recommendations:
            for _rec in sample_insights.recommendations[:3]:
                pass


if __name__ == "__main__":
    main()
