#!/usr/bin/env python3
"""
Intelligent Q/A Extractor - Finds embedded questions or creates contextually appropriate ones
"""

import re

# Extraction bounds
MIN_ANSWER_LENGTH = 100
FIRST_SENTENCE_WORD_LIMIT = 20


class IntelligentQAExtractor:
    def __init__(self):
        pass

    def extract_embedded_qa(self, text: str) -> tuple[str, str] | None:
        """Extract embedded question and answer from text"""

        # Look for explicit question patterns
        question_patterns = [
            r"(.+?)[\?\.].*?[,\s]+(.*)",  # Question followed by answer
            r"(.+how can.+?\?)\s*(.+)",  # "How can" questions
            r"(.+what should.+?\?)\s*(.+)",  # "What should" questions
            r"(.+why do.+?\?)\s*(.+)",  # "Why do" questions
            r"(.+when.+?\?)\s*(.+)",  # "When" questions
        ]

        for pattern in question_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                potential_q = match.group(1).strip()
                potential_a = match.group(2).strip()

                # Validate it's actually a question
                if (
                    "?" in potential_q
                    or any(
                        word in potential_q.lower()
                        for word in ["how", "what", "why", "when", "where", "can you", "should i"]
                    )
                ) and len(potential_a) > MIN_ANSWER_LENGTH:
                    return potential_q, potential_a

        return None

    @staticmethod
    def _match_topic_question(text_lower: str, style: str) -> str | None:
        """Match specific therapeutic topics and return a tailored question."""
        if re.search(r"narcissist.*manipulat", text_lower):
            if style == "therapeutic":
                return "Why do narcissists become manipulative, and what drives this behavior?"
            return "Can you explain how narcissists use manipulation?"

        if re.search(r"trauma.*therap", text_lower):
            if style == "therapeutic":
                return "How can someone find proper trauma therapy, and what should they look for?"
            return "What should I know about finding trauma-informed therapy?"

        simple_topic_patterns = (
            (r"shame.*acknowledg", "What happens when someone has unacknowledged shame?"),
            (r"crisis.*training", "What should someone do when they're in crisis?"),
            (r"heal.*core", "What's the difference between treating symptoms and healing at the core?"),
        )
        for pattern, question in simple_topic_patterns:
            if re.search(pattern, text_lower):
                return question
        return None

    @staticmethod
    def _match_structural_question(text: str, text_lower: str) -> str | None:
        """Match explanatory, process, or advice structure in text."""
        if re.search(r"because.*reason", text_lower):
            sentences = re.split(r"[.!?]+", text)
            first_sentence = sentences[0].strip() if sentences else ""
            if len(first_sentence) > FIRST_SENTENCE_WORD_LIMIT:
                return f"Can you explain why {first_sentence.lower()}?"
        elif re.search(r"when.*happens|the process", text_lower):
            return "Can you walk me through how this process works?"
        elif re.search(r"you should|try|recommend", text_lower):
            return "What would you recommend in this situation?"
        return None

    def create_contextual_question(self, text: str, style: str) -> str:
        """Create a contextual question based on what the text actually discusses"""
        text_lower = text.lower()
        matched = self._match_topic_question(text_lower, style) or self._match_structural_question(text, text_lower)
        if matched is not None:
            return matched

        style_defaults = {
            "therapeutic": "Can you help me understand this from a therapeutic perspective?",
            "educational": "Can you explain this concept to me?",
            "empathetic": "I'm struggling with this. Can you help me understand?",
        }
        return style_defaults.get(style, "What should I know about this?")

    def process_segment(self, segment: dict) -> dict:
        """Process segment to create proper Q/A pair"""
        text = segment["text"]
        style = segment["style"]

        # First try to extract embedded Q/A
        embedded_qa = self.extract_embedded_qa(text)

        if embedded_qa:
            question, answer = embedded_qa
            # Clean up the question
            question = re.sub(r"^[^A-Z]*", "", question)  # Remove leading fragments
            question = question.strip()
            if not question.endswith("?"):
                question += "?"
        else:
            # Create contextual question
            question = self.create_contextual_question(text, style)
            answer = text

        return {
            "input": question,
            "output": answer,
            "style": segment["style"],
            "confidence": segment["confidence"],
            "quality": segment["quality"],
            "source": segment["source"],
            "file": segment["file"],
        }


def test_intelligent_extraction():
    """Test the intelligent Q/A extractor"""
    extractor = IntelligentQAExtractor()

    # Test with the problematic segment
    test_segment = {
        "text": (
            "And I guess to take this one step further, I've heard you talk about that one of the main problems with "
            "society today is that a lot of people who have mental health struggles and they're struggling with "
            "situations this where they feel stuck and they can't get out of their own way at times. They feel people "
            "are against them. They're dealing with trauma. And then they might go see somebody who's not trained in "
            "trauma. They don't have the experience. How can somebody begin to take that path and make sure that "
            "they're finding somebody that is trained in that and then also that they're able to self-regulate "
            "themselves. When needed. , that's a huge question because unfortunately, look, I've been through medical "
            "training. I'm a physician. And the average physician never hears any of the stuff I just talked about. "
            "The average psychiatrist doesn't get any training in trauma."
        ),
        "style": "therapeutic",
        "confidence": 3.0,
        "quality": 0.7,
        "source": "test",
        "file": "test.txt",
    }

    extractor.process_segment(test_segment)


if __name__ == "__main__":
    test_intelligent_extraction()
