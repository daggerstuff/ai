"""
Multimodal Processing for Pixel Therapeutic Conversations.

Enables real-time processing of audio and text modalities with emotion fusion.

Modules:
  - speech_recognition: Audio-to-text conversion (Whisper, Wav2Vec2)
  - audio_emotion_recognition: Emotion detection from speech (valence/arousal)
  - multimodal_fusion: Combine text and audio signals for enhanced understanding
  - text_to_speech: Generate speech with emotional prosody (future)

Usage:
    >>> from ai.multimodal import SpeechRecognizer, AudioEmotionRecognizer
    >>>
    >>> # Speech recognition
    >>> recognizer = SpeechRecognizer(model_name="base")
    >>> transcript = await recognizer.transcribe_audio("session_001", "audio.wav")
    >>>
    >>> # Audio emotion
    >>> emotion_recognizer = AudioEmotionRecognizer()
    >>> emotions = await emotion_recognizer.detect_emotions("session_001", "audio.wav")
    >>>
    >>> # Multimodal fusion
    >>> from ai.multimodal import MultimodalFusion
    >>> fusion = MultimodalFusion(text_weight=0.6, audio_weight=0.4)
    >>> fused = fusion.fuse_emotions(
    ...     text_emotion=pixel_output,
    ...     audio_emotion=emotions.overall_emotion.__dict__
    ... )
"""

# audio_emotion_recognition moved to models/artifacts/; re-exported here so
# `from ai.multimodal import AudioEmotionRecognizer` stays a valid public path.
from ai.models.artifacts.audio_emotion_recognition import (
    AudioEmotionRecognizer,
    AudioEmotionResult,
    EmotionalState,
    EmotionTrajectory,
)
from ai.multimodal.multimodal_fusion import (
    FusedEmotionalState,
    ModalityWeights,
    MultimodalFusion,
    MultimodalResponseGenerator,
    TextToSpeechGenerator,
)
from ai.multimodal.speech_recognition import (
    AudioPreprocessor as SpeechAudioPreprocessor,
    SpeechRecognizer,
    TranscriptionResult,
    TranscriptionSegment,
)

__all__ = [
    # Audio emotion recognition
    "AudioEmotionRecognizer",
    "AudioEmotionResult",
    "AudioPreprocessor",
    "EmotionTrajectory",
    "EmotionalState",
    "FusedEmotionalState",
    "ModalityWeights",
    # Multimodal fusion
    "MultimodalFusion",
    "MultimodalResponseGenerator",
    "SpeechAudioPreprocessor",
    # Speech recognition
    "SpeechRecognizer",
    "TextToSpeechGenerator",
    "TranscriptionResult",
    "TranscriptionSegment",
]

__version__ = "0.1.0"
__author__ = "Pixelated Empathy"
