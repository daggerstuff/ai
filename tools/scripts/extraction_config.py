"""
Therapist voice extraction configuration.

Channel definitions, topic banks, path setup, and config lookup helpers.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger("extract_therapist_voice")

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_AI_DIR = _SCRIPT_DIR.parent
_DATA_DIR = _PROJECT_AI_DIR / "data"

MIN_SENTENCE_WORDS = 2
MAX_MARKED_SENTENCE_LENGTH = 200
MIN_COMMON_PHRASE_COUNT = 30
DEFAULT_CONVERSATIONS = 50
INGESTED_DIR = _DATA_DIR / "transcripts" / "ingested"
TRANSCRIPTS_DIR = _DATA_DIR / "transcripts" / "transcripts"
OUTPUT_BASE = _DATA_DIR

CHANNEL_CONFIGS: dict[str, dict] = {
    "DocSnipes": {
        "name": "Doc Snipes",
        "signature": "doc_snipes",
        "description": "Licensed clinical counselor focusing on codependency, validation, and mental health education",
        "style": "professional_educational_supportive",
        "expertise": ["codependency", "validation", "mental_health_education", "addiction_recovery", "family_dynamics"],
        "approach": "clinical_educational",
    },
    "DoctorRamani": {
        "name": "DoctorRamani",
        "signature": "doctor_ramani",
        "description": (
            "Clinical psychologist specializing in narcissistic abuse, personality disorders, and mental health "
            "education"
        ),
        "style": "authoritative_educational_compassionate",
        "expertise": ["narcissistic_abuse", "personality_disorders", "toxic_relationships", "boundaries", "trauma"],
        "approach": "clinical_education",
    },
    "TimFletcher": {
        "name": "Tim Fletcher",
        "signature": "tim_fletcher",
        "description": (
            "Compassionate therapist specializing in complex trauma, PTSD recovery, and nervous system regulation"
        ),
        "style": "compassionate_educational_step_by_step",
        "expertise": ["complex_trauma", "PTSD", "nervous_system_regulation", "shame", "codependency"],
        "approach": "trauma_informed_psychoeducation",
    },
    "PatrickTeahan": {
        "name": "Patrick Teahan",
        "signature": "patrick_teahan",
        "description": "Licensed clinical social worker specializing in childhood trauma, PTSD, and family dynamics",
        "style": "empathetic_direct_validating",
        "expertise": ["childhood_trauma", "family_dynamics", "PTSD", "emotional_abuse", "inner_child"],
        "approach": "trauma_informed_psychoeducation",
    },
    "TherapyinaNutshell": {
        "name": "Therapy in a Nutshell",
        "signature": "therapy_in_a_nutshell",
        "description": (
            "Emma McAdam, licensed therapist, making mental health education accessible with evidence-based techniques"
        ),
        "style": "warm_accessible_practical",
        "expertise": ["CBT", "DBT", "anxiety", "emotion_regulation", "mindfulness"],
        "approach": "evidence_based_psychoeducation",
    },
    "HeidiPriebe": {
        "name": "Heidi Priebe",
        "signature": "heidi_priebe",
        "description": "Psychoeducator specializing in complex trauma, attachment theory, shame, and self-compassion",
        "style": "deep_reflective_psychoeducational",
        "expertise": ["complex_trauma", "attachment_theory", "shame", "self_compassion", "CPTSD"],
        "approach": "depth_oriented_psychoeducation",
    },
    "CrappyChildhoodFairy": {
        "name": "Crappy Childhood Fairy",
        "signature": "crappy_childhood_fairy",
        "description": (
            "Anna Runkle, trauma recovery specialist focusing on CPTSD, dysregulation, and childhood trauma healing"
        ),
        "style": "direct_compassionate_practical",
        "expertise": ["CPTSD", "dysregulation", "childhood_trauma", "nervous_system", "healing"],
        "approach": "trauma_informed_practical",
    },
    "Dr.DanielFox": {
        "name": "Dr. Daniel Fox",
        "signature": "dr_daniel_fox",
        "description": "Licensed clinical psychologist specializing in personality disorders, BPD, and narcissism",
        "style": "clinical_authoritative_educational",
        "expertise": ["personality_disorders", "BPD", "narcissism", "attachment", "psychopathology"],
        "approach": "clinical_educational",
    },
    "Dr.ToddGrande": {
        "name": "Dr. Todd Grande",
        "signature": "dr_todd_grande",
        "description": (
            "Licensed professional counselor specializing in personality disorders, trauma, and clinical assessment"
        ),
        "style": "analytical_balanced_educational",
        "expertise": ["personality_disorders", "trauma", "clinical_assessment", "diagnosis", "psychopathology"],
        "approach": "clinical_analytical",
    },
    "Dr.ScottEilers": {
        "name": "Dr. Scott Eilers",
        "signature": "dr_scott_eilers",
        "description": "Licensed psychologist focusing on depression, anxiety, and evidence-based treatment approaches",
        "style": "warm_clinical_hopeful",
        "expertise": ["depression", "anxiety", "evidence_based_treatment", "resilience", "mental_health"],
        "approach": "clinical_warm",
    },
    "JerryWise": {
        "name": "Jerry Wise",
        "signature": "jerry_wise",
        "description": (
            "Licensed therapist specializing in narcissistic family systems, trauma recovery, and scapegoat healing"
        ),
        "style": "empathetic_analytical_educational",
        "expertise": [
            "narcissistic_family_systems",
            "scapegoat_recovery",
            "complex_trauma",
            "family_dynamics",
            "emotional_abuse",
        ],
        "approach": "trauma_informed_systemic",
    },
    "SurvivingNarcissism": {
        "name": "Surviving Narcissism",
        "signature": "surviving_narcissism",
        "description": (
            "Licensed therapist Dr. Carter focusing on narcissistic abuse recovery, trauma bonding, and boundary "
            "setting"
        ),
        "style": "clear_direct_educational",
        "expertise": ["narcissistic_abuse", "trauma_bonding", "boundary_setting", "gaslighting", "recovery_strategies"],
        "approach": "clinical_educational",
    },
    "MedCircle": {
        "name": "MedCircle",
        "signature": "medcircle",
        "description": (
            "Clinical psychology education platform featuring licensed psychologists covering personality disorders, "
            "trauma, and mental health"
        ),
        "style": "clinical_interview_educational",
        "expertise": ["personality_disorders", "trauma", "clinical_psychology", "mental_health_education", "diagnosis"],
        "approach": "clinical_educational",
    },
    "NavigatingNarcissism": {
        "name": "Navigating Narcissism",
        "signature": "navigating_narcissism",
        "description": (
            "Dr. Jennifer Freyd and licensed therapists specializing in betrayal trauma, narcissistic abuse, and "
            "institutional betrayal"
        ),
        "style": "clinical_compassionate_research_based",
        "expertise": [
            "betrayal_trauma",
            "narcissistic_abuse",
            "institutional_betrayal",
            "attachment",
            "trauma_recovery",
        ],
        "approach": "research_informed_clinical",
    },
    "Dr.KimSage": {
        "name": "Dr. Kim Sage",
        "signature": "dr_kim_sage",
        "description": (
            "Licensed clinical psychologist specializing in narcissistic abuse, complex trauma, attachment wounds, "
            "and high-conflict personality dynamics"
        ),
        "style": "clinical_warm_analytical",
        "expertise": [
            "narcissistic_abuse",
            "complex_trauma",
            "attachment_wounds",
            "personality_dynamics",
            "emotional_abuse",
        ],
        "approach": "clinical_depth_oriented",
    },
    "KerryMcAvoy": {
        "name": "Kerry McAvoy",
        "signature": "kerry_mcavoy",
        "description": (
            "Licensed mental health clinician and PhD specializing in abusive relationship dynamics, narcissism, and "
            "gender-based violence"
        ),
        "style": "clinical_advocacy_educational",
        "expertise": [
            "abusive_relationships",
            "narcissistic_abuse",
            "gender_based_violence",
            "trauma_informed_care",
            "boundaries",
        ],
        "approach": "clinical_advocacy",
    },
    "KristinSnowden": {
        "name": "Kristin Snowden",
        "signature": "kristin_snowden",
        "description": (
            "Licensed therapist specializing in betrayal trauma recovery, neurobiology of trauma, and healing from "
            "infidelity"
        ),
        "style": "compassionate_neuroscience_informed",
        "expertise": [
            "betrayal_trauma",
            "infidelity_recovery",
            "trauma_neurobiology",
            "attachment_repair",
            "relationship_healing",
        ],
        "approach": "trauma_informed_neuroscience",
    },
    "JimHopper": {
        "name": "Jim Hopper",
        "signature": "jim_hopper",
        "description": (
            "Trauma expert and PhD psychologist specializing in sexual assault, the neurobiology of trauma, and "
            "survivor advocacy"
        ),
        "style": "educational_research_based_clear",
        "expertise": ["trauma_neurobiology", "sexual_assault", "survivor_advocacy", "dissociation", "somatic_healing"],
        "approach": "research_informed_psychoeducation",
    },
    "IreneLyon": {
        "name": "Irene Lyon",
        "signature": "irene_lyon",
        "description": (
            "Somatic trauma healing expert specializing in nervous system regulation, developmental trauma, and "
            "sensorimotor approaches"
        ),
        "style": "somatic_educational_empowering",
        "expertise": [
            "somatic_trauma_healing",
            "nervous_system_regulation",
            "developmental_trauma",
            "sensorimotor_therapy",
            "polyvagal_theory",
        ],
        "approach": "somatic_trauma_informed",
    },
    "ChristopherGermer": {
        "name": "Christopher Germer",
        "signature": "christopher_germer",
        "description": (
            "Clinical psychologist and PhD specializing in self-compassion, mindfulness-based therapy, and shame "
            "resilience"
        ),
        "style": "warm_contemplative_research_grounded",
        "expertise": [
            "self_compassion",
            "mindfulness_therapy",
            "shame_resilience",
            "compassion_focused_therapy",
            "meditation",
        ],
        "approach": "mindfulness_compassion_based",
    },
    "TherapyChatPodcast": {
        "name": "Therapy Chat Podcast",
        "signature": "therapy_chat_podcast",
        "description": (
            "Podcast hosted by licensed therapist featuring expert interviews on complex trauma, attachment, and "
            "narcissistic abuse recovery"
        ),
        "style": "conversational_expert_interview",
        "expertise": ["complex_trauma", "attachment_theory", "narcissistic_abuse", "EMDR", "trauma_recovery"],
        "approach": "interview_based_psychoeducation",
    },
    "TherapyDecoded": {
        "name": "Therapy Decoded",
        "signature": "therapy_decoded",
        "description": (
            "Psychoeducation channel demystifying therapy concepts, trauma responses, and mental health through "
            "accessible clinical explanations"
        ),
        "style": "accessible_educational_normalizing",
        "expertise": [
            "trauma_education",
            "nervous_system",
            "mental_health_literacy",
            "therapy_demystification",
            "coping_skills",
        ],
        "approach": "accessible_psychoeducation",
    },
    "CommonEgo": {
        "name": "Common Ego",
        "signature": "common_ego",
        "description": (
            "Psychology education channel covering narcissism, attachment theory, codependency, and personal growth "
            "from a therapeutic perspective"
        ),
        "style": "engaging_relatable_educational",
        "expertise": ["narcissism", "attachment_theory", "codependency", "emotional_intelligence", "personal_growth"],
        "approach": "accessible_psychoeducation",
    },
    "ForrestHanson": {
        "name": "Forrest Hanson",
        "signature": "forrest_hanson",
        "description": (
            "Psychology educator and host covering attachment theory, trauma healing, and practical mental health "
            "tools with clinical experts"
        ),
        "style": "conversational_expert_engaged",
        "expertise": [
            "attachment_theory",
            "trauma_healing",
            "self_compassion",
            "nervous_system_regulation",
            "resilience",
        ],
        "approach": "interview_based_psychoeducation",
    },
    "PhoenixTraumaCenter": {
        "name": "Phoenix Trauma Center",
        "signature": "phoenix_trauma_center",
        "description": (
            "Dr. Scott Giacomucci, trauma specialist and licensed clinical social worker focusing on complex PTSD, "
            "APA guidelines, and trauma treatment"
        ),
        "style": "clinical_authoritative_professional",
        "expertise": [
            "complex_PTSD",
            "trauma_treatment",
            "evidence_based_practice",
            "clinical_guidelines",
            "somatic_therapy",
        ],
        "approach": "clinical_research_informed",
    },
    "EckhartTolle": {
        "name": "Eckhart Tolle",
        "signature": "eckhart_tolle",
        "description": (
            "Spiritual teacher and author specializing in mindfulness, presence, and transcending ego-based "
            "consciousness"
        ),
        "style": "contemplative_wisdom_grounded",
        "expertise": ["mindfulness", "presence", "spiritual_awakening", "ego_transcendence", "stillness"],
        "approach": "contemplative_spiritual",
    },
    "ChrisWilliamson": {
        "name": "Chris Williamson",
        "signature": "chris_williamson",
        "description": (
            "Podcast host of Modern Wisdom interviewing leading psychologists, scientists, and thinkers on mental "
            "health, human potential, and well-being"
        ),
        "style": "conversational_curious_interview",
        "expertise": [
            "mental_health",
            "human_potential",
            "positive_psychology",
            "personal_development",
            "behavioral_science",
        ],
        "approach": "interview_based_exploration",
    },
    "Psych2Go": {
        "name": "Psych2Go",
        "signature": "psych2go",
        "description": (
            "Animated psychology education channel making mental health concepts accessible through engaging visual "
            "content"
        ),
        "style": "accessible_educational_animated",
        "expertise": [
            "mental_health_education",
            "psychology_literacy",
            "self_improvement",
            "emotional_intelligence",
            "relationship_health",
        ],
        "approach": "accessible_psychoeducation",
    },
    "WuWeiWisdom": {
        "name": "Wu Wei Wisdom",
        "signature": "wu_wei_wisdom",
        "description": (
            "Spiritual and personal growth channel exploring narcissistic abuse recovery, inner child healing, and "
            "self-worth"
        ),
        "style": "empathetic_contemplative_educational",
        "expertise": [
            "narcissistic_abuse_recovery",
            "inner_child_healing",
            "self_worth",
            "spiritual_growth",
            "emotional_healing",
        ],
        "approach": "contemplative_healing",
    },
    "CarolineMyss": {
        "name": "Caroline Myss",
        "signature": "caroline_myss",
        "description": (
            "Medical intuitive, mystic, and author specializing in energy anatomy, spiritual growth, and the "
            "intersection of consciousness and health"
        ),
        "style": "mystical_direct_wisdom",
        "expertise": [
            "energy_anatomy",
            "spiritual_development",
            "consciousness_healing",
            "intuition",
            "sacred_contracts",
        ],
        "approach": "mystical_wisdom_tradition",
    },
    "RebeccaMandeville": {
        "name": "Rebecca C. Mandeville",
        "signature": "rebecca_mandeville",
        "description": (
            "Licensed marriage and family therapist specializing in family scapegoating abuse, family mobbing, and "
            "narcissistic family systems"
        ),
        "style": "clinical_direct_validating",
        "expertise": [
            "scapegoat_abuse",
            "family_mobbing",
            "narcissistic_family_systems",
            "toxic_family_dynamics",
            "trauma_recovery",
        ],
        "approach": "trauma_informed_systemic",
    },
    "MicheleLeeNieves": {
        "name": "Michele Lee Nieves",
        "signature": "michele_lee_nieves",
        "description": (
            "Life coach and narcissistic abuse recovery specialist focusing on covert narcissism, emotional abuse, "
            "and rebuilding self-worth"
        ),
        "style": "compassionate_direct_coaching",
        "expertise": [
            "covert_narcissism",
            "emotional_abuse_recovery",
            "self_worth_restoration",
            "boundary_setting",
            "trauma_coaching",
        ],
        "approach": "coaching_informed_recovery",
    },
    "SandstoneCare": {
        "name": "Sandstone Care",
        "signature": "sandstone_care",
        "description": (
            "Mental health treatment center for teens and young adults specializing in emotional dysregulation, ADHD, "
            "and substance use"
        ),
        "style": "clinical_warm_educational",
        "expertise": [
            "emotional_dysregulation",
            "adhd",
            "youth_mental_health",
            "substance_use",
            "dialectical_behavior_therapy",
        ],
        "approach": "clinical_developmental",
    },
    "SoundsTrue": {
        "name": "Sounds True",
        "signature": "sounds_true",
        "description": (
            "Multimedia publishing company featuring leading teachers in psychology, spirituality, and personal "
            "transformation through interview-driven content"
        ),
        "style": "interview_based_expert_showcase",
        "expertise": [
            "spiritual_psychology",
            "trauma_healing",
            "mindfulness",
            "personal_transformation",
            "expert_interviews",
        ],
        "approach": "interview_based_psychoeducation",
    },
    "MelRobbins": {
        "name": "Mel Robbins",
        "signature": "mel_robbins",
        "description": (
            "International bestselling author, podcast host, and motivational speaker specializing in "
            "self-confidence, emotional regulation, and overcoming anxiety through evidence-based strategies"
        ),
        "style": "warm_motivational_accessible",
        "expertise": ["self_confidence", "emotional_regulation", "anxiety", "motivation", "betrayal_recovery"],
        "approach": "science_based_motivational",
    },
    "TheDiaryOfACEO": {
        "name": "The Diary Of A CEO",
        "signature": "the_diary_of_a_ceo",
        "description": (
            "Podcast hosted by Steven Bartlett featuring in-depth interviews with world-leading experts on trauma, "
            "psychology, neuroscience, and human performance"
        ),
        "style": "conversational_expert_deep_dive",
        "expertise": ["trauma", "neuroscience", "human_performance", "psychology", "behavioral_science"],
        "approach": "interview_based_exploration",
    },
    "BigThink": {
        "name": "Big Think",
        "signature": "big_think",
        "description": (
            "Educational platform featuring leading scientists, psychologists, and thinkers including trauma expert "
            "Bessel van der Kolk on how trauma affects the body and mind"
        ),
        "style": "educational_expert_showcase",
        "expertise": ["trauma", "neuroscience", "psychology", "mental_health", "resilience"],
        "approach": "educational_interview",
    },
    "BreakthroughZone": {
        "name": "Breakthrough Zone",
        "signature": "breakthrough_zone",
        "description": (
            "Mental health education channel specializing in narcissistic family dynamics, scapegoat recovery, and "
            "emotional abuse recovery"
        ),
        "style": "direct_educational_compassionate",
        "expertise": [
            "narcissistic_family_dynamics",
            "scapegoat_recovery",
            "emotional_abuse",
            "toxic_family",
            "boundaries",
        ],
        "approach": "trauma_informed_psychoeducation",
    },
    "CouplesTherapyOfficial": {
        "name": "Couples Therapy Official",
        "signature": "couples_therapy_official",
        "description": (
            "Licensed relationship experts and therapists providing insights into relationship dynamics, attachment "
            "repair, and effective communication strategies"
        ),
        "style": "clinical_warm_relational",
        "expertise": [
            "relationship_dynamics",
            "attachment_repair",
            "communication",
            "conflict_resolution",
            "couples_counseling",
        ],
        "approach": "relational_clinical",
    },
    "Prof.SamVaknin": {
        "name": "Professor Sam Vaknin",
        "signature": "professor_sam_vaknin",
        "description": (
            "Professor of psychology and author specializing in narcissistic personality disorder, pathological "
            "narcissism, and cluster B personality dynamics"
        ),
        "style": "academic_analytical_authoritative",
        "expertise": [
            "narcissistic_personality_disorder",
            "cluster_b_dynamics",
            "pathological_narcissism",
            "personality_diagnosis",
            "psychopathology",
        ],
        "approach": "academic_clinical",
    },
    "TEDxTalks": {
        "name": "TEDx Talks",
        "signature": "tedx_talks",
        "description": (
            "Curated TEDx presentations featuring expert perspectives on trauma healing, family scapegoating, and "
            "resilience from licensed therapists and researchers"
        ),
        "style": "educational_inspirational_research_grounded",
        "expertise": ["trauma_healing", "family_dynamics", "resilience", "sexual_trauma", "personal_growth"],
        "approach": "educational_inspirational",
    },
    "TheoVon": {
        "name": "Theo Von",
        "signature": "theo_von",
        "description": (
            "Podcast host interviewing leading trauma experts including Tim Fletcher, exploring complex trauma "
            "recovery, emotional healing, and personal transformation"
        ),
        "style": "conversational_curious_interview",
        "expertise": ["complex_trauma", "emotional_healing", "personal_transformation", "recovery", "resilience"],
        "approach": "interview_based_exploration",
    },
    "StephandCraig": {
        "name": "Steph and Craig",
        "signature": "steph_and_craig",
        "description": (
            "Therapist team specializing in the connection between complex trauma, codependency, and narcissistic "
            "relationship patterns"
        ),
        "style": "therapeutic_duo_educational",
        "expertise": [
            "complex_trauma",
            "codependency",
            "narcissistic_relationships",
            "attachment",
            "relational_healing",
        ],
        "approach": "relational_trauma_informed",
    },
    "FindingMastery": {
        "name": "Finding Mastery",
        "signature": "finding_mastery",
        "description": (
            "Podcast hosted by Dr. Michael Gervais exploring the psychology of high performance featuring expert "
            "interviews on narcissism, trauma, and mental resilience"
        ),
        "style": "conversational_expert_deep_dive",
        "expertise": ["narcissism", "trauma", "high_performance", "mental_resilience", "psychology"],
        "approach": "interview_based_exploration",
    },
    "KrisReece": {
        "name": "Kris Reece",
        "signature": "kris_reece",
        "description": (
            "Relationship coach and narcissistic abuse recovery specialist focusing on helping women recognize "
            "manipulation patterns and rebuild self-worth"
        ),
        "style": "direct_compassionate_coaching",
        "expertise": [
            "narcissistic_abuse",
            "manipulation_awareness",
            "self_worth",
            "boundary_setting",
            "recovery_coaching",
        ],
        "approach": "coaching_informed_recovery",
    },
    "DougBopst": {
        "name": "Doug Bopst",
        "signature": "doug_bopst",
        "description": (
            "Podcast host interviewing trauma and addiction experts including Dr. Gabor Maté on healing, resilience, "
            "and finding purpose through adversity"
        ),
        "style": "conversational_empowering",
        "expertise": ["trauma_healing", "addiction_recovery", "resilience", "purpose", "emotional_wellbeing"],
        "approach": "interview_based_exploration",
    },
    "HowToAcademy": {
        "name": "How To Academy",
        "signature": "how_to_academy",
        "description": (
            "Talks and interviews platform featuring leading psychologists and thinkers including Dr. Gabor Maté on "
            "trauma healing and authenticity"
        ),
        "style": "educational_expert_showcase",
        "expertise": ["trauma_healing", "authenticity", "mental_health", "personal_development", "resilience"],
        "approach": "educational_interview",
    },
    "DrRanganChatterjee": {
        "name": "Dr. Rangan Chatterjee",
        "signature": "dr_rangan_chatterjee",
        "description": (
            "Physician and podcast host specializing in stress management, trauma healing, and the mind-body "
            "connection featuring expert interviews with leading trauma researchers"
        ),
        "style": "clinical_warm_conversational",
        "expertise": ["stress_management", "trauma", "mind_body_connection", "holistic_health", "resilience"],
        "approach": "holistic_clinical",
    },
}

TOPIC_BANK: dict[str, list[str]] = {
    "general": [
        "Managing anxiety in daily life and building resilience",
        "Understanding emotional triggers and developing coping strategies",
        "Building self-compassion and reducing self-criticism",
        "Navigating relationship challenges and communication patterns",
        "Developing healthy boundaries in personal and professional relationships",
        "Coping with grief, loss, and life transitions",
        "Understanding attachment patterns and their impact on relationships",
        "Building self-esteem and overcoming imposter syndrome",
        "Managing stress and preventing burnout",
        "Developing mindfulness and grounding practices",
    ],
    "trauma": [
        "Understanding the nervous system's role in trauma responses",
        "Healing from childhood emotional neglect and its long-term effects",
        "Managing hypervigilance and creating safety in the body",
        "Rebuilding trust after betrayal and relational trauma",
        "Processing shame and reclaiming self-worth after trauma",
        "Understanding freeze, fight, flight, and fawn trauma responses",
        "Healing attachment wounds and developing secure relationships",
        "Managing trauma triggers with grounding and regulation techniques",
        "Recovering from complex PTSD and developmental trauma",
        "Integrating traumatic memories without becoming overwhelmed",
    ],
    "personality_disorders": [
        "Understanding narcissistic personality traits and protecting yourself",
        "Setting boundaries with emotionally immature or manipulative people",
        "Recognizing gaslighting and psychological manipulation tactics",
        "Healing from narcissistic abuse and rebuilding identity",
        "Understanding borderline personality dynamics in relationships",
        "Differentiating between healthy conflict and toxic patterns",
        "Recovering from codependency and reclaiming autonomy",
        "Understanding the impact of growing up with a narcissistic parent",
        "Navigating no-contact and low-contact strategies with difficult family",
        "Building emotional resilience after toxic relationship patterns",
    ],
    "cbt_dbt": [
        "Using cognitive restructuring to challenge negative thought patterns",
        "Developing distress tolerance skills for intense emotions",
        "Implementing behavioral activation to overcome depression",
        "Using mindfulness techniques for emotion regulation",
        "Applying exposure principles to reduce avoidance and fear",
        "Building interpersonal effectiveness with DEAR MAN and GIVE skills",
        "Using thought records to identify and reframe cognitive distortions",
        "Practicing radical acceptance in difficult situations",
        "Developing a personalized coping strategies toolkit",
        "Using opposite action to change painful emotional patterns",
    ],
    "attachment": [
        "Understanding your attachment style and its origins",
        "Healing anxious attachment and building relationship security",
        "Moving from avoidant to secure attachment patterns",
        "Reparenting the inner child and meeting unmet needs",
        "Building earned secure attachment through therapeutic relationships",
        "Understanding disorganized attachment and healing from fear",
        "Developing emotional literacy and communicating needs",
        "Healing from relational trauma through attuned relationships",
        "Breaking intergenerational cycles of insecure attachment",
        "Building trust in yourself and others after attachment wounds",
    ],
}


def get_config(channel_key: str) -> dict | None:
    """Look up a channel config by key (case-insensitive)."""
    for ck, cfg in CHANNEL_CONFIGS.items():
        if ck.lower() == channel_key.lower():
            return cfg
    return None


def resolve_channel_key(name: str) -> str | None:
    """Resolve a display name to the canonical config key (case-insensitive)."""
    for ck in CHANNEL_CONFIGS:
        if ck.lower() == name.lower():
            return ck
    return None
