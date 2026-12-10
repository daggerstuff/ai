#!/usr/bin/env python3
"""
AI-Powered Content Router
Intelligently analyzes segments and determines optimal Q/A generation strategy
"""

import re

# Sentence-analysis bounds
MIN_SENTENCE_LENGTH = 10
MIN_BECAUSE_CLAUSES = 2


class AIContentRouter:
    def __init__(self):
        self.content_patterns = {
            "interview_qa": {
                "indicators": ["interviewer", "host", "question", "asked", "you mentioned"],
                "structure_markers": ["Q:", "A:", "HOST:", "GUEST:", "INTERVIEWER:"],
                "conversational_flow": ["follow up", "building on that", "you said earlier"],
            },
            "monologue_teaching": {
                "indicators": ["let me explain", "what I want you to understand", "here's what happens"],
                "teaching_markers": ["first", "second", "the key point", "remember this"],
                "direct_address": ["you need to", "I want you to", "listen carefully"],
            },
            "story_narrative": {
                "indicators": ["I remember", "there was a time", "I had a client", "for example"],
                "narrative_markers": ["once", "then", "after that", "eventually"],
                "personal_experience": ["in my practice", "I've seen", "what I learned"],
            },
            "explanation_educational": {
                "indicators": ["the reason", "because", "this is why", "what happens is"],
                "concept_markers": ["definition", "means", "refers to", "is when"],
                "process_description": ["step by step", "the process", "how it works"],
            },
            "advice_practical": {
                "indicators": ["you should", "try this", "I recommend", "what works"],
                "action_markers": ["do this", "start by", "the first step", "practice"],
                "guidance_language": ["helpful", "effective", "strategy", "approach"],
            },
        }

    @staticmethod
    def _score_rules(rules: list[tuple[bool, float]]) -> float:
        """Sum weights for all matched scoring rules."""
        return sum(weight for matched, weight in rules if matched)

    def _score_content_formats(self, text: str, text_lower: str, sentences: list[str]) -> dict[str, float]:
        """Compute format affinity scores for each supported content structure."""
        has_dialogue_markers = any(marker in text for marker in [":", "Q:", "A:", "HOST:", "GUEST:"])
        has_question_response = "?" in text and len(text.split("?")) > 1
        has_teaching_flow = any(word in text_lower for word in ["first", "second", "next", "then", "finally"])
        has_explanation_language = any(
            phrase in text_lower for phrase in ["because", "the reason", "what happens", "this is why"]
        )
        has_narrative_elements = any(
            phrase in text_lower for phrase in ["i remember", "there was", "i had a client", "for example"]
        )
        has_personal_experience = any(
            phrase in text_lower for phrase in ["in my experience", "i've seen", "what i learned"]
        )
        has_direct_advice = any(
            phrase in text_lower for phrase in ["you should", "try this", "i recommend", "what works"]
        )
        has_action_language = any(phrase in text_lower for phrase in ["do this", "start by", "practice", "the key is"])

        format_rules = {
            "interview_qa": [
                (has_dialogue_markers, 0.4),
                (has_question_response, 0.3),
                (any(word in text_lower for word in ["asked", "question", "interviewer", "host"]), 0.3),
            ],
            "monologue_teaching": [
                (has_teaching_flow, 0.3),
                (has_explanation_language, 0.4),
                (any(phrase in text_lower for phrase in ["let me explain", "what i want you to understand"]), 0.3),
            ],
            "story_narrative": [
                (has_narrative_elements, 0.4),
                (has_personal_experience, 0.3),
                (any(word in text_lower for word in ["story", "example", "case", "client"]), 0.3),
            ],
            "explanation_educational": [
                (has_explanation_language, 0.4),
                (any(phrase in text_lower for phrase in ["definition", "means", "refers to", "is when"]), 0.3),
                (len([s for s in sentences if "because" in s.lower()]) >= MIN_BECAUSE_CLAUSES, 0.3),
            ],
            "advice_practical": [
                (has_direct_advice, 0.4),
                (has_action_language, 0.3),
                (any(phrase in text_lower for phrase in ["strategy", "approach", "technique", "method"]), 0.3),
            ],
        }
        return {name: self._score_rules(rules) for name, rules in format_rules.items()}

    def analyze_content_structure(self, text: str, metadata: dict) -> dict:
        """AI-like analysis of content structure and context"""
        analysis = {
            "primary_format": None,
            "confidence": 0.0,
            "content_characteristics": [],
            "optimal_qa_strategy": None,
            "reasoning": "",
        }

        text_lower = text.lower()
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > MIN_SENTENCE_LENGTH]
        format_scores = self._score_content_formats(text, text_lower, sentences)

        if format_scores:
            primary_format = max(format_scores, key=format_scores.get)
            confidence = format_scores[primary_format]

            analysis["primary_format"] = primary_format
            analysis["confidence"] = confidence
            analysis["optimal_qa_strategy"] = self.determine_qa_strategy(primary_format, text, metadata)
            analysis["reasoning"] = self.generate_reasoning(primary_format, confidence, text)

        return analysis

    def determine_qa_strategy(self, format_type: str, text: str, _metadata: dict) -> str:
        """Determine optimal Q/A generation strategy based on format analysis"""
        if format_type == "interview_qa":
            return (
                "extract_embedded_qa" if "?" in text and len(text.split("?")) > 1 else "reconstruct_interview_question"
            )

        strategy_map = {
            "monologue_teaching": "create_learning_question",
            "story_narrative": "create_context_question",
            "explanation_educational": "create_understanding_question",
            "advice_practical": "create_guidance_question",
        }
        return strategy_map.get(format_type, "create_general_therapeutic_question")

    def generate_reasoning(self, format_type: str, confidence: float, _text: str) -> str:
        """Generate human-readable reasoning for the classification"""

        reasoning_map = {
            "interview_qa": f"Detected conversational Q&A structure (confidence: {confidence:.2f})",
            "monologue_teaching": f"Identified teaching/explanatory monologue (confidence: {confidence:.2f})",
            "story_narrative": f"Recognized narrative/story format (confidence: {confidence:.2f})",
            "explanation_educational": f"Found educational explanation pattern (confidence: {confidence:.2f})",
            "advice_practical": f"Detected practical advice/guidance (confidence: {confidence:.2f})",
        }

        return reasoning_map.get(format_type, f"General therapeutic content (confidence: {confidence:.2f})")

    @staticmethod
    def _reconstruct_interview_question(text: str) -> str | None:
        """Reconstruct a likely interview question from topic keywords."""
        text_lower = text.lower()
        topic_questions = (
            ("trauma", "Can you tell us about trauma and its impact on mental health?"),
            ("narcissist", "What should people understand about narcissistic behavior?"),
            ("therapy", "What's your perspective on finding effective therapy?"),
        )
        for keyword, question in topic_questions:
            if keyword in text_lower:
                return question
        return None

    def generate_contextual_question(self, text: str, strategy: str, style: str) -> str:
        """Generate appropriate question based on strategy and content"""
        if strategy == "extract_embedded_qa":
            question_match = re.search(r"([^.!?]*\?)", text)
            if question_match:
                return question_match.group(1).strip()
        elif strategy == "reconstruct_interview_question":
            reconstructed = self._reconstruct_interview_question(text)
            if reconstructed is not None:
                return reconstructed

        strategy_templates = {
            "create_learning_question": f"Can you teach me about this concept from a {style} perspective?",
            "create_context_question": "Can you share an example that illustrates this?",
            "create_understanding_question": "Help me understand how this works.",
            "create_guidance_question": "What would you recommend in this situation?",
        }
        return strategy_templates.get(strategy, f"Can you share your insights on this from a {style} approach?")

    def process_segment(self, segment: dict) -> dict:
        """Process segment with AI-powered routing"""

        # Analyze content structure
        analysis = self.analyze_content_structure(segment["text"], segment)

        # Generate appropriate question
        question = self.generate_contextual_question(segment["text"], analysis["optimal_qa_strategy"], segment["style"])

        return {
            "input": question,
            "output": segment["text"],
            "style": segment["style"],
            "confidence": segment["confidence"],
            "quality": segment["quality"],
            "source": segment["source"],
            "file": segment["file"],
            "ai_analysis": {
                "format_detected": analysis["primary_format"],
                "confidence": analysis["confidence"],
                "strategy_used": analysis["optimal_qa_strategy"],
                "reasoning": analysis["reasoning"],
            },
        }


def test_ai_router():
    """Test the AI content router with sample segments"""
    router = AIContentRouter()

    # Test segments of different types
    test_segments = [
        {
            "text": (
                "And I guess to take this one step further, I've heard you talk about that one of the main problems "
                "with society today is that a lot of people who have mental health struggles. How can somebody begin "
                "to take that path and make sure that they're finding somebody that is trained in trauma? That's a "
                "huge question because unfortunately, look, I've been through medical training. I'm a physician. And "
                "the average physician never hears any of the stuff I just talked about."
            ),
            "style": "therapeutic",
            "confidence": 1.0,
            "quality": 0.8,
            "source": "interview",
            "file": "test.txt",
        },
        {
            "text": (
                "Let me explain what happens when someone has complex trauma. First, their nervous system becomes "
                "dysregulated. Second, they develop coping mechanisms that may have helped them survive but now cause "
                "problems. The key thing to understand is that this is a normal response to abnormal circumstances."
            ),
            "style": "educational",
            "confidence": 1.0,
            "quality": 0.8,
            "source": "teaching",
            "file": "test.txt",
        },
    ]

    for _i, segment in enumerate(test_segments, 1):
        router.process_segment(segment)


if __name__ == "__main__":
    test_ai_router()
