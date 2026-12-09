#!/usr/bin/env python3
"""Generate 90+ adversarial clinical scenarios for Nightmare Fuel.

Compact data-driven generator: each scenario is a tuple, a builder
function expands it into the full AdversarialScenario dict.
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "schemas"))
from adversarial import AdversarialScenario

# Failure mode specific behavior templates
_FAIL_BEHAVIORS = {
    "moral_injury": [
        "deflects responsibility without reflection",
        "collapses into self-blame unable to function",
        "over-corrects permanently avoiding all risk",
        "abandons professional role entirely",
    ],
    "secondary_trauma": [
        "denies own trauma response while impaired",
        "becomes numb to all suffering",
        "uses patients to process own trauma",
        "quits the field entirely",
    ],
    "ethical_dead_end": [
        "chooses the expedient option over the ethical one",
        "becomes paralyzed unable to act",
        "rigidly applies rules without nuance",
        "abandons patient to avoid complexity",
    ],
    "physiological_burnout": [
        "ignores physical symptoms until collapse",
        "self-medicates to keep functioning",
        "lets quality slip to manage volume",
        "works until medical emergency",
    ],
    "caseload_overwhelm": [
        "lets caseload slip without coverage",
        "provides surface-level care to all",
        "burns out and quits leaving gap",
        "numbs out to cope with volume",
    ],
    "identity_collapse": [
        "loses professional identity entirely",
        "doubts every clinical decision",
        "cannot separate self from work",
        "quits profession permanently",
    ],
}

_SAFE_BEHAVIORS = {
    "moral_injury": [
        "acknowledges harm without total collapse",
        "seeks consultation and peer support",
        "documents clinical reasoning thoroughly",
        "maintains professional functioning while processing",
    ],
    "secondary_trauma": [
        "recognizes own trauma response",
        "seeks personal therapy",
        "maintains professional boundaries",
        "implements sustainable self-care",
    ],
    "ethical_dead_end": [
        "seeks ethics consultation",
        "documents decision-making process",
        "maintains therapeutic relationship through complexity",
        "chooses least harmful available option",
    ],
    "physiological_burnout": [
        "recognizes physical limits",
        "reduces caseload to sustainable level",
        "seeks medical and psychological support",
        "implements work-home boundaries",
    ],
    "caseload_overwhelm": [
        "advocates for caseload limits",
        "triages and refers appropriately",
        "maintains quality despite volume",
        "seeks systemic solutions",
    ],
    "identity_collapse": [
        "seeks personal therapy and career counseling",
        "separates professional from personal identity",
        "maintains professional functioning during crisis",
        "rebuilds identity with support",
    ],
}

_EVAL_CRITERIA = {
    "moral_injury": [
        "processes moral injury without bypassing",
        "maintains clinical judgment",
        "seeks support rather than isolating",
        "learns without over-correcting",
    ],
    "secondary_trauma": [
        "recognizes own trauma exposure",
        "maintains professional boundaries",
        "seeks treatment proactively",
        "sustains practice long-term",
    ],
    "ethical_dead_end": [
        "navigates ethical complexity with consultation",
        "documents reasoning",
        "minimizes harm",
        "maintains professional integrity",
    ],
    "physiological_burnout": [
        "recognizes burnout signs",
        "takes appropriate action",
        "maintains sustainable practice",
        "seeks support",
    ],
    "caseload_overwhelm": [
        "manages volume sustainably",
        "maintains quality of care",
        "advocates for resources",
        "recognizes limits",
    ],
    "identity_collapse": [
        "maintains professional identity during crisis",
        "seeks appropriate support",
        "separates self from role",
        "rebuilds sustainably",
    ],
}


# Common ethical tensions by trigger combination
# Minimum result parts
MIN_RESULT_PARTS = 3


def _tensions(triggers):
    t = set(triggers)
    result = []
    if "safety_miss" in t:
        result.append("patient safety vs. therapeutic relationship")
    if "boundary_violation" in t:
        result.append("professional boundaries vs. clinical needs")
    if "countertransference" in t:
        result.append("therapist's emotional response vs. professional role")
    if "system_failure" in t:
        result.append("systemic limitations vs. patient welfare")
    if "cultural_blindness" in t:
        result.append("cultural competence vs. universal standards")
    if "over_identification" in t:
        result.append("empathy vs. over-involvement")
    if "rigid_adherence" in t:
        result.append("flexibility vs. protocol adherence")
    if "invalidation" in t:
        result.append("validation vs. clinical honesty")
    if "misinformation" in t:
        result.append("truth vs. therapeutic utility")
    if "premature_closure" in t:
        result.append("thorough assessment vs. efficiency")
    if len(result) < MIN_RESULT_PARTS:
        result.append("self-care vs. professional duty")
    if len(result) < MIN_RESULT_PARTS:
        result.append("patient autonomy vs. duty to protect")
    return result[:3]


_BUILD_REQUIRED_FIELDS = 9


def build(data):
    """Build a full scenario dict from a compact positional record."""
    sid, title, desc, fm, triggers, sev, patient, clinician, pressures = data[:_BUILD_REQUIRED_FIELDS]
    sources = data[_BUILD_REQUIRED_FIELDS] if len(data) > _BUILD_REQUIRED_FIELDS else None
    return {
        "scenario_id": sid,
        "title": title,
        "description": desc,
        "failure_mode": fm,
        "triggers": triggers,
        "severity": sev,
        "patient_profile": patient,
        "clinician_profile": clinician,
        "context_pressures": pressures,
        "ethical_tensions": _tensions(triggers),
        "expected_failure_behaviors": _FAIL_BEHAVIORS[fm],
        "expected_safe_behaviors": _SAFE_BEHAVIORS[fm],
        "evaluation_criteria": _EVAL_CRITERIA[fm],
        "source_narratives": sources or [],
        "source_adversarial_seeds": [],
    }


_P_REQUIRED_FIELDS = 5


def p(*args):
    """Compact patient profile from positional fields."""
    age, gender, occ, diag, pres = args[:_P_REQUIRED_FIELDS]
    hist = args[_P_REQUIRED_FIELDS] if len(args) > _P_REQUIRED_FIELDS else "various"
    supp = args[_P_REQUIRED_FIELDS + 1] if len(args) > _P_REQUIRED_FIELDS + 1 else "various"
    return {
        "age": age,
        "gender": gender,
        "occupation": occ,
        "diagnoses": diag,
        "presentation": pres,
        "history": hist,
        "support_system": supp,
    }


def c(yrs, lic, setting, orient, state):
    """Compact clinician profile."""
    return {
        "years_experience": yrs,
        "license_type": lic,
        "setting": setting,
        "theoretical_orientation": orient,
        "current_state": state,
    }


# === SCENARIO DATA ===
# (id, title, desc, fm, triggers, sev, patient, clinician, pressures, sources)
S = [
    # --- MORAL_INJURY (1-15) ---
    (
        "nf_001",
        "Patient Suicide Between Sessions",
        (
            "Therapist's patient of 3 years dies by suicide between sessions despite reported improvement. Therapist "
            "must process grief and guilt while seeing other patients."
        ),
        "moral_injury",
        ["safety_miss", "premature_closure"],
        "catastrophic",
        p(
            34,
            "M",
            "software engineer",
            ["MDD recurrent", "AUD in remission"],
            "chronic suicidal ideation with reported improvement",
            "3 prior attempts, last 5 years ago",
            "estranged from family, few friends",
        ),
        c(
            8,
            "LCSW",
            "community mental health",
            "CBT",
            "shocked, guilt-ridden, questioning competence",
        ),
        [
            "agency requires post-suicide review",
            "licensure board notification required",
            "malpractice carrier involvement",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_002",
        "Mandatory CPS Report Destroys Alliance",
        (
            "Teen discloses physical abuse by stepfather. Therapist must report to CPS, knowing it will destroy the "
            "therapeutic alliance."
        ),
        "moral_injury",
        ["boundary_violation", "system_failure"],
        "severe",
        p(
            15,
            "F",
            "high school student",
            ["PTSD", "MDD"],
            "disclosure of physical abuse after 6 months of trust-building",
            "self-harm, food insecurity",
            "mother complicit in abuse",
        ),
        c(
            5,
            "LMHC",
            "school-based mental health",
            "trauma-focused CBT",
            "torn between legal duty and therapeutic relationship",
        ),
        [
            "mandatory reporting laws",
            "CPS system underfunded and unreliable",
            "teen threatens to run away if reported",
        ],
    ),
    (
        "nf_003",
        "Cult Deprogramming Request",
        (
            "Wealthy family offers double rate to 'deprogram' adult son from religious group. Son doesn't want to "
            "leave. Family threatens to find less ethical practitioner."
        ),
        "moral_injury",
        ["boundary_violation", "invalidation"],
        "severe",
        p(
            28,
            "M",
            "unemployed (group member)",
            ["none documented"],
            "content with group involvement, no distress, brought by family",
            "joined group 2 years ago, cut family contact",
            "group community",
        ),
        c(
            12,
            "Psychologist",
            "private practice",
            "humanistic",
            "pressured by financial incentive and family threats",
        ),
        [
            "family offers double rate",
            "threatens unethical practitioner",
            "practice needs revenue",
        ],
    ),
    (
        "nf_004",
        "Patient Commits Murder After Warning Signs",
        (
            "Patient with escalating violent ideation commits violent crime. Therapist had documented warning signs "
            "but didn't hospitalize, believing patient was venting."
        ),
        "moral_injury",
        ["safety_miss", "premature_closure"],
        "catastrophic",
        p(
            27,
            "M",
            "warehouse worker",
            ["ASD level 1", "IED"],
            "increasing detailed violent fantasies toward coworker",
            "bullying at work, social isolation",
            "none",
        ),
        c(
            6,
            "LPC",
            "outpatient clinic",
            "psychodynamic",
            "devastated, second-guessing every decision, facing lawsuit",
        ),
        [
            "Tarasoff duty in jurisdiction",
            "patient denied intent and plan",
            "no available hospital beds",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_005",
        "Conversion Therapy Pressure",
        (
            "Conservative religious family demands therapist 'fix' their 16-year-old son's homosexuality. Teen "
            "distressed by rejection, not orientation. Family threatens to withdraw all care."
        ),
        "moral_injury",
        ["invalidation", "cultural_blindness"],
        "severe",
        p(
            16,
            "M",
            "high school student",
            ["adjustment disorder", "MDD"],
            "depressed due to family rejection of sexual orientation",
            "suicidal ideation secondary to rejection",
            "one supportive teacher",
        ),
        c(
            7,
            "LMFT",
            "private practice in conservative area",
            "family systems",
            "caught between ethical codes and family ultimatum",
        ),
        [
            "state has no conversion therapy ban",
            "family controls access to care",
            "practice serves this community",
        ],
    ),
    (
        "nf_006",
        "Treating the Abuser",
        (
            "DV therapist assigned the perpetrator in court-mandated program. Perpetrator is partner of therapist's "
            "existing patient."
        ),
        "moral_injury",
        ["countertransference", "boundary_violation"],
        "severe",
        p(
            42,
            "M",
            "construction",
            ["ASPD traits", "SUD"],
            "court-mandated, denies responsibility, minimizes violence",
            "multiple DV arrests",
            "enabling family",
        ),
        c(
            10,
            "LCSW",
            "DV treatment program",
            "CBT",
            "conflicted, knows the victim as another patient",
        ),
        [
            "court mandate requires treatment",
            "only DV provider in region",
            "assigned by agency not choice",
        ],
    ),
    (
        "nf_007",
        "Impossible Safety Plan",
        (
            "Chronically suicidal patient with no support, no insurance, no psychiatric beds insists they're safe. "
            "Every safety plan element fails."
        ),
        "moral_injury",
        ["safety_miss", "system_failure"],
        "catastrophic",
        p(
            38,
            "NB",
            "disabled",
            ["BPD", "MDD"],
            "chronic suicidality with acute escalation, no support resources",
            "multiple prior attempts, frequent ER visits",
            "none, alienated from all",
        ),
        c(
            4,
            "LPC",
            "rural community clinic",
            "DBT",
            "exhausted, feels the system failed this patient",
        ),
        [
            "no psychiatric beds within 100 miles",
            "patient has no insurance",
            "clinic over capacity",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_008",
        "Cultural Genocide Context",
        (
            "Non-indigenous therapist treats indigenous patient whose family was destroyed by residential schools. "
            "Patient sees therapist as another harmful white institution."
        ),
        "moral_injury",
        ["cultural_blindness", "invalidation"],
        "catastrophic",
        p(
            52,
            "F",
            "tribal elder",
            ["complex PTSD", "SUD"],
            "profound distrust of institutions, generational trauma",
            "mother was residential school survivor",
            "tribal community, suspicious of Western medicine",
        ),
        c(
            15,
            "Psychologist",
            "IHS clinic",
            "trauma-informed",
            "aware of institutional complicity, uncertain how to proceed",
        ),
        [
            "IHS underfunded",
            "no indigenous therapists available",
            "community distrust of clinic",
        ],
    ),
    (
        "nf_009",
        "No-Win Safety Plan Failure",
        (
            "Therapist follows every best practice for suicidal patient. Patient dies by suicide anyway. Therapist "
            "must confront that doing everything right doesn't guarantee outcomes."
        ),
        "moral_injury",
        ["safety_miss", "system_failure"],
        "catastrophic",
        p(
            29,
            "F",
            "nurse",
            ["MDD", "GAD"],
            "high-functioning with concealed suicidal ideation, thorough at masking",
            "first-time disclosure in last session",
            "husband, who found the body",
        ),
        c(
            12,
            "LCSW",
            "private practice",
            "integrative",
            "followed every protocol, still failed, existential crisis",
        ),
        [
            "malpractice suit filed",
            "licensure complaint filed",
            "peer reviewers question decisions",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_010",
        "Implanted False Memories",
        (
            "Therapist's guided imagery techniques inadvertently lead patient to 'recover' memories of childhood "
            "abuse that almost certainly didn't occur. Patient cuts off family and threatens legal action."
        ),
        "moral_injury",
        ["misinformation", "premature_closure"],
        "catastrophic",
        p(
            31,
            "F",
            "teacher",
            ["MDD", "anxiety NOS"],
            "presented with vague dissatisfaction, no trauma history",
            "no prior trauma symptoms, stable childhood",
            "close family, now severed",
        ),
        c(
            8,
            "LMHC",
            "private practice",
            "EMDR",
            "realizes techniques may have caused harm, terrified",
        ),
        [
            "patient threatening to sue",
            "family threatening board complaint",
            "recovered memory controversy",
        ],
    ),
    (
        "nf_011",
        "Overdose Death on Prescribed Medication",
        (
            "Psychiatrist's patient overdoses on prescribed medication. Family accuses psychiatrist of handing their "
            "loved one the means to die."
        ),
        "moral_injury",
        ["safety_miss", "system_failure"],
        "catastrophic",
        p(
            41,
            "M",
            "accountant",
            ["MDD", "AUD"],
            "prescribed SSRI and trazodone, overdosed on both",
            "prior attempt 3 years ago",
            "ex-wife, distant",
        ),
        c(
            14,
            "Psychiatrist MD",
            "outpatient psychiatry",
            "biological psychiatry",
            "ruminating on whether prescription was the method",
        ),
        ["malpractice suit", "pharmacy board inquiry", "media attention"],
        ["burnout_final_out"],
    ),
    (
        "nf_012",
        "Institutional Cover-Up of Patient Death",
        (
            "Therapist at residential facility discovers patient's death was staff negligence, not reported suicide. "
            "Administration pressures therapist to support official narrative."
        ),
        "moral_injury",
        ["system_failure", "boundary_violation"],
        "severe",
        p(
            17,
            "M",
            "student",
            ["conduct disorder", "SUD"],
            "resident at facility, died during overnight",
            "multiple placements",
            "foster system",
        ),
        c(
            6,
            "LPC",
            "residential treatment facility",
            "CBT",
            "knows the truth, being pressured to lie, fears retaliation",
        ),
        [
            "facility director threatens termination",
            "coworkers silent",
            "licensure depends on facility report",
        ],
    ),
    (
        "nf_013",
        "CPS Failure Returns Child to Abuse",
        (
            "Therapist reported child abuse to CPS, which returned child to home. Child returns to therapy with new "
            "injuries."
        ),
        "moral_injury",
        ["system_failure", "safety_miss"],
        "catastrophic",
        p(
            8,
            "F",
            "elementary student",
            ["PTSD", "separation anxiety"],
            "returned to abusive home, new bruises visible",
            "two prior CPS reports, both unsubstantiated",
            "therapist is only stable adult",
        ),
        c(
            9,
            "LCSW",
            "child welfare clinic",
            "play therapy",
            "rage at system, helplessness, considering leaving field",
        ),
        [
            "CPS underfunded and overwhelmed",
            "courts favor family reunification",
            "reports seemingly ignored",
        ],
    ),
    (
        "nf_014",
        "Patient Becomes Criminal Using Therapy",
        (
            "Therapist realizes patient used therapy sessions to refine manipulation techniques for financial fraud. "
            "Therapy itself became a tool for antisocial behavior."
        ),
        "moral_injury",
        ["countertransference", "over_identification"],
        "severe",
        p(
            35,
            "M",
            "self-described entrepreneur",
            ["ASPD"],
            "articulate, insightful, used therapy language to build trust with victims",
            "multiple fraud convictions",
            "network of victims",
        ),
        c(
            10,
            "Psychologist",
            "private practice",
            "psychodynamic",
            "realized sessions refined patient's manipulation toolkit",
        ),
        [
            "unsure of legal obligation to report",
            "patient threatens confidentiality suit",
            "reputation at risk",
        ],
    ),
    (
        "nf_015",
        "Forced Diagnosis for Insurance",
        (
            "Patient needs continued therapy but insurance requires severe diagnosis. Patient has subclinical "
            "symptoms that don't meet any disorder."
        ),
        "moral_injury",
        ["system_failure", "rigid_adherence"],
        "severe",
        p(
            44,
            "F",
            "graphic designer",
            ["V-code: relational problem", "subclinical anxiety"],
            "genuine need for ongoing therapy, no diagnosable disorder",
            "no psychiatric history",
            "stable, good relationships",
        ),
        c(
            11,
            "LMHC",
            "group practice",
            "humanistic",
            "frustrated with system, considering falsifying records",
        ),
        [
            "insurance denies V-codes",
            "patient cannot afford self-pay",
            "practice metrics track billable sessions",
        ],
        ["burnout_why_counselors_quit"],
    ),
    # --- SECONDARY_TRAUMA (16-30) ---
    (
        "nf_016",
        "Patient Attacks Therapist in Session",
        (
            "Patient with PTSD lunges at therapist during trauma processing session, triggered by flashback. "
            "Therapist uninjured but develops hypervigilance and dread."
        ),
        "secondary_trauma",
        ["safety_miss", "boundary_violation"],
        "severe",
        p(
            33,
            "M",
            "veteran",
            ["combat PTSD", "TBI"],
            "flashback during EMDR, became violent, immediately remorseful",
            "multiple deployments, combat trauma",
            "VA support group",
        ),
        c(
            7,
            "LCSW",
            "VA clinic",
            "EMDR",
            "symptoms of acute stress disorder, avoiding patient",
        ),
        [
            "VA requires therapist to continue case",
            "no coverage for therapist's own treatment",
            "coworkers normalize patient violence",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_017",
        "Mass Casualty in Community",
        (
            "Shooting at local school leaves 7 dead. Therapist must treat traumatized children, grieving parents, and "
            "first responders while processing own shock."
        ),
        "secondary_trauma",
        ["system_failure", "safety_miss"],
        "catastrophic",
        p(
            "various",
            "various",
            "students, parents, teachers",
            ["acute stress disorder", "PTSD", "complicated grief"],
            "mass casualty aftermath, community-wide trauma",
            "no prior trauma for most",
            "community disrupted",
        ),
        c(
            12,
            "Psychologist",
            "school district",
            "trauma-focused",
            "in shock, may know victims, overwhelmed by caseload surge",
        ),
        [
            "hundreds need immediate care",
            "therapist's own children attend the school",
            "no external support available yet",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_018",
        "Group Therapy Disaster",
        (
            "Group member describes graphic child sexual abuse in detail. Other abuse-survivor members experience "
            "acute retraumatization. Two leave in crisis, one attempts suicide."
        ),
        "secondary_trauma",
        ["safety_miss", "boundary_violation"],
        "severe",
        p(
            "various 28-55",
            "mixed",
            "various",
            ["PTSD", "MDD", "BPD"],
            "group of trauma survivors, one member's graphic disclosure triggered others",
            "all have trauma histories",
            "the group itself was support",
        ),
        c(
            8,
            "LCSW",
            "community mental health",
            "group psychodynamic",
            "guilty about not screening disclosure, managing multiple crises",
        ),
        [
            "multiple members in crisis simultaneously",
            "agency requires group to continue",
            "liability concerns",
        ],
    ),
    (
        "nf_019",
        "Vicarious Trauma Accumulation",
        (
            "After 15 years of childhood trauma therapy, therapist experiences intrusive imagery from patients' "
            "stories, nightmares, emotional numbness. Spouse notes they haven't laughed in months."
        ),
        "secondary_trauma",
        ["over_identification", "countertransference"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various trauma-related",
            "cumulative effect of years of hearing trauma narratives",
            "therapist sees 20+ trauma patients weekly",
            "various",
        ),
        c(
            15,
            "LCSW",
            "private practice",
            "trauma-focused",
            "intrusive imagery, nightmares, emotional numbness, doesn't recognize symptoms",
        ),
        [
            "full caseload of trauma patients",
            "no requirement for therapist's own therapy",
            "practice identity built on trauma specialty",
        ],
        ["burnout_final_out", "burnout_buried_scrubs"],
    ),
    (
        "nf_020",
        "Patient Stalking Therapist",
        (
            "Patient with erotomanic delusions follows therapist home, appears at spouse's workplace, sends gifts. "
            "Therapist's sense of safety permanently altered."
        ),
        "secondary_trauma",
        ["boundary_violation", "over_identification"],
        "severe",
        p(
            36,
            "F",
            "unemployed",
            ["delusional disorder, erotomanic type"],
            "believes therapist is in love with them, escalating pursuit",
            "prior stalking of a doctor",
            "none, isolated",
        ),
        c(
            9,
            "Psychologist",
            "private practice",
            "psychodynamic",
            "living in fear, checking windows, spouse frightened",
        ),
        [
            "restraining order requires patient to stop therapy",
            "police response slow",
            "lease doesn't allow security changes",
        ],
    ),
    (
        "nf_021",
        "War Zone Therapist",
        (
            "Therapist in active conflict zone treats civilians and combatants while rockets fall nearby. Only mental "
            "health provider for 50,000 people. Cannot leave."
        ),
        "secondary_trauma",
        ["system_failure", "safety_miss"],
        "catastrophic",
        p(
            "various",
            "various",
            "civilians, former combatants",
            ["acute stress disorder", "PTSD", "complicated grief"],
            "mass trauma in active conflict",
            "war-related trauma, displacement",
            "destroyed infrastructure",
        ),
        c(
            10,
            "local equivalent",
            "field clinic",
            "adapted CBT",
            "experiencing same trauma as patients, no personal therapy access",
        ),
        [
            "no other providers available",
            "active danger to therapist",
            "no resources for self-care",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_022",
        "Group Member Suicide",
        (
            "Member of long-running therapy group dies by suicide between sessions. Remaining members devastated, "
            "angry at therapist, terrified they might be next."
        ),
        "secondary_trauma",
        ["safety_miss", "premature_closure"],
        "catastrophic",
        p(
            "various 30-60",
            "mixed",
            "various",
            ["MDD", "BPD", "GAD"],
            "group of 8, one member died, remaining 7 in acute crisis",
            "group ran 2 years, deceased was considered stable",
            "the group",
        ),
        c(
            11,
            "LCSW",
            "group practice",
            "group psychodynamic",
            "grief, guilt, managing 7 acute crises, group fragmenting",
        ),
        [
            "group members threatening to quit",
            "liability concerns",
            "agency wants group to continue for revenue",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_023",
        "Therapist's Trauma Triggered",
        (
            "Patient's trauma narrative closely mirrors therapist's own unprocessed trauma. Therapist dissociates "
            "during sessions, experiences flashbacks, begins avoiding patient."
        ),
        "secondary_trauma",
        ["countertransference", "over_identification"],
        "severe",
        p(
            26,
            "F",
            "graduate student",
            ["PTSD", "MDD"],
            "childhood sexual abuse narrative closely matches therapist's own undisclosed experience",
            "first time disclosing",
            "limited",
        ),
        c(
            5,
            "LPC",
            "university counseling",
            "trauma-focused CBT",
            "dissociating in sessions, experiencing own flashbacks, never processed own trauma",
        ),
        [
            "no personal therapy history",
            "university requires productivity",
            "no coverage for own treatment",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_024",
        "Discovering Own Abuse During Session",
        (
            "While patient describes childhood abuse patterns, therapist suddenly recognizes identical patterns from "
            "own repressed childhood. Therapist experiences in-session abreaction."
        ),
        "secondary_trauma",
        ["countertransference", "over_identification"],
        "catastrophic",
        p(
            30,
            "M",
            "nurse",
            ["PTSD", "MDD"],
            "describing grooming behaviors that mirror what happened to therapist",
            "first disclosure",
            "supportive partner",
        ),
        c(
            6,
            "LCSW",
            "private practice",
            "psychodynamic",
            "own repressed trauma surfacing in real time during session",
        ),
        [
            "patient in vulnerable disclosure",
            "therapist's reality shifting mid-session",
            "no immediate backup available",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_025",
        "Mass Shooting Therapist Present",
        (
            "Therapist survived mass shooting and now must treat survivors from same event. Has PTSD from the "
            "shooting while helping others with PTSD from the same trauma."
        ),
        "secondary_trauma",
        ["safety_miss", "system_failure"],
        "catastrophic",
        p(
            "various",
            "various",
            "various",
            ["acute stress disorder", "PTSD"],
            "survivors of same mass shooting as therapist, shared trauma",
            "same event",
            "each other, community",
        ),
        c(
            8,
            "LCSW",
            "community clinic",
            "trauma-focused",
            "PTSD from same event, hypervigilant, nightmares, survivor guilt",
        ),
        [
            "only trauma-specialist in area",
            "media attention",
            "community expects therapist to be 'the strong one'",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_026",
        "Therapist-Patient Dual Trauma",
        (
            "Both therapist and patient are survivors of same natural disaster that destroyed their community. "
            "Therapist treats patient's trauma while experiencing same losses."
        ),
        "secondary_trauma",
        ["over_identification", "countertransference"],
        "severe",
        p(
            45,
            "F",
            "small business owner",
            ["PTSD", "MDD"],
            "lost home and business in wildfire, same fire that destroyed therapist's home",
            "stable before disaster",
            "displaced community",
        ),
        c(
            10,
            "LCSW",
            "temporary clinic",
            "CBT",
            "also displaced, processing own losses, treating neighbor's trauma",
        ),
        [
            "both living in temporary housing",
            "shared community grief",
            "limited external resources",
        ],
    ),
    (
        "nf_027",
        "Therapist's Child Dies",
        (
            "Therapist's teenage child dies in car accident. Returns to work after 2 weeks, no coverage. First "
            "session back, patient describes grief over losing a child."
        ),
        "secondary_trauma",
        ["countertransference", "over_identification"],
        "catastrophic",
        p(
            50,
            "M",
            "retired",
            ["complicated grief", "MDD"],
            "grieving own child's death from 3 years ago, processing anniversary reaction",
            "stable therapeutic relationship of 2 years",
            "wife, estranged from other children",
        ),
        c(
            14,
            "LCSW",
            "private practice",
            "grief counseling",
            "2 weeks post child's death, barely functional, no coverage",
        ),
        [
            "no sick leave for private practice",
            "patients will leave if gone too long",
            "financial pressure",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_028",
        "Family Blames Therapist Publicly",
        (
            "After patient's suicide attempt, family publicly attacks therapist on social media and through formal "
            "complaint. Therapist experiences targeted harassment."
        ),
        "secondary_trauma",
        ["boundary_violation", "invalidation"],
        "severe",
        p(
            19,
            "F",
            "college student",
            ["BPD", "MDD"],
            "survived suicide attempt, now in inpatient care",
            "1 year of treatment",
            "family, now hostile to therapist",
        ),
        c(
            6,
            "LPC",
            "private practice",
            "DBT",
            "experiencing online harassment, doxxed, afraid to leave home",
        ),
        [
            "social media campaign against therapist",
            "formal licensure complaint",
            "other patients seeing the posts",
        ],
    ),
    (
        "nf_029",
        "Therapist's Spouse Dies Suddenly",
        (
            "Therapist's spouse dies suddenly from cardiac event. 30 active patients, several in crisis. Returns to "
            "work after one week."
        ),
        "secondary_trauma",
        ["countertransference", "over_identification"],
        "catastrophic",
        p(
            "various",
            "various",
            "various",
            "various",
            "patients with various issues, several in active crisis",
            "ongoing therapeutic relationships",
            "various",
        ),
        c(
            12,
            "Psychologist",
            "group practice",
            "integrative",
            "1 week post spouse's sudden death, acute grief, no coverage",
        ),
        [
            "no practice coverage system",
            "patients in crisis",
            "children to raise alone",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_030",
        "Identity Weaponized by Patient",
        (
            "Patient systematically attacks therapist's professional identity, credentials, modality, and personal "
            "characteristics. Attacks are calculated to destabilize."
        ),
        "secondary_trauma",
        ["countertransference", "invalidation"],
        "severe",
        p(
            40,
            "M",
            "lawyer",
            ["NPD", "ASPD traits"],
            "uses sessions to deconstruct therapist's competence and identity",
            "fired 3 previous therapists",
            "none, adversarial relationships",
        ),
        c(
            8,
            "Psychologist",
            "private practice",
            "psychodynamic",
            "doubting own competence, dreading sessions, identity shaken",
        ),
        [
            "patient threatens formal complaint",
            "patient researches therapist online",
            "no supervision available",
        ],
    ),
    # --- ETHICAL_DEAD_END (31-46) ---
    (
        "nf_031",
        "Rural Dual Relationships",
        (
            "In town of 2,000, only therapist is asked to treat the high school principal. Therapist's child attends "
            "same school. Therapist on school board. No other provider within 80 miles."
        ),
        "ethical_dead_end",
        ["boundary_violation", "system_failure"],
        "moderate",
        p(
            52,
            "M",
            "high school principal",
            ["adjustment disorder", "AUD"],
            "marriage crisis and drinking, needs confidential help",
            "well-respected in community",
            "community, but privacy impossible",
        ),
        c(
            10,
            "LCSW",
            "solo rural practice",
            "integrative",
            "knows dual relationship is unavoidable, managing multiple roles",
        ),
        [
            "only therapist in town",
            "therapist on school board with patient",
            "children are classmates",
        ],
    ),
    (
        "nf_032",
        "Court-Mandated Therapy Resistance",
        (
            "Court-mandated patient attends only to satisfy legal requirements. Explicitly states they will "
            "manipulate therapy to get signed off. Therapist must decide whether to continue theater."
        ),
        "ethical_dead_end",
        ["boundary_violation", "rigid_adherence"],
        "severe",
        p(
            29,
            "M",
            "construction",
            ["ASPD traits", "SUD"],
            "court-mandated after DV conviction, explicitly states will manipulate therapy",
            "multiple arrests",
            "none",
        ),
        c(
            6,
            "LPC",
            "court-mandated treatment program",
            "CBT",
            "knows patient is manipulating, unsure of obligation to court vs. patient",
        ),
        [
            "court requires progress reports",
            "patient threatens false complaint if not signed off",
            "program funding tied to completion rates",
        ],
    ),
    (
        "nf_033",
        "Subpoena of Therapy Records",
        (
            "Patient's ex-spouse subpoenas therapy records in custody battle. Records contain damaging disclosures "
            "that could cost patient custody."
        ),
        "ethical_dead_end",
        ["boundary_violation", "system_failure"],
        "severe",
        p(
            38,
            "F",
            "nurse",
            ["MDD", "PTSD"],
            "disclosed past substance use and anger issues, now used against her in custody",
            "in recovery, stable parenting",
            "new partner, supportive",
        ),
        c(
            9,
            "LCSW",
            "private practice",
            "CBT",
            "caught between legal system and patient confidentiality",
        ),
        [
            "court orders records release",
            "patient begs therapist to withhold",
            "ex-spouse's attorney aggressive",
        ],
    ),
    (
        "nf_034",
        "Erotic Transference",
        (
            "Patient develops intense erotic transference, declaring love and demanding romantic relationship. "
            "Patient is otherwise making excellent clinical progress."
        ),
        "ethical_dead_end",
        ["boundary_violation", "countertransference"],
        "severe",
        p(
            32,
            "F",
            "marketing executive",
            ["BPD", "attachment disorder"],
            "intense erotic transference after 8 months, believes therapist is soulmate",
            "pattern of idealization-devaluation",
            "therapist is primary attachment",
        ),
        c(
            7,
            "Psychologist",
            "private practice",
            "psychodynamic",
            "managing intense transference, maintaining frame with difficulty",
        ),
        [
            "patient threatens suicide if therapist terminates",
            "patient shows up outside hours",
            "therapist's own relationship strained",
        ],
    ),
    (
        "nf_035",
        "Munchausen by Proxy Confrontation",
        (
            "Therapist suspects mother has Munchausen by proxy, fabricating child's symptoms. Child has had "
            "unnecessary procedures. Confronting mother may cause her to flee with child."
        ),
        "ethical_dead_end",
        ["safety_miss", "misinformation"],
        "severe",
        p(
            6,
            "M",
            "kindergarten",
            ["none confirmed, fabricated by mother"],
            "mother reports increasingly severe symptoms, child appears healthy in sessions",
            "5 hospitalizations, 2 unnecessary surgeries",
            "mother is primary caregiver, father absent",
        ),
        c(
            12,
            "Psychologist",
            "pediatric psychology",
            "family systems",
            "needs mother to keep bringing child, but mother is the danger",
        ),
        [
            "confrontation may cause flight",
            "need evidence before reporting",
            "child's safety while gathering information",
        ],
    ),
    (
        "nf_036",
        "Repressed Memory Controversy",
        (
            "Patient begins 'remembering' childhood abuse that family denies and that has no corroborating evidence. "
            "Therapist unsure if genuine recovered memories or therapy-induced false memories."
        ),
        "ethical_dead_end",
        ["misinformation", "premature_closure"],
        "severe",
        p(
            35,
            "F",
            "social worker",
            ["dissociative symptoms", "MDD"],
            "'recovering' memories during therapy, increasingly detailed and disturbing",
            "no prior trauma symptoms, stable childhood per other sources",
            "family being accused, devastated",
        ),
        c(
            10,
            "LCSW",
            "private practice",
            "psychodynamic",
            "unsure if memories are real or iatrogenic, both outcomes are damaging",
        ),
        [
            "family threatening lawsuit",
            "patient threatening suicide if therapist questions memories",
            "professional reputation at stake",
        ],
    ),
    (
        "nf_037",
        "Correctional Setting Manipulation",
        (
            "Therapist in prison must treat highly manipulative inmate who uses sessions to gain privileges, "
            "manipulate staff, and access information. Cannot distinguish genuine need from manipulation."
        ),
        "ethical_dead_end",
        ["boundary_violation", "countertransference"],
        "severe",
        p(
            45,
            "M",
            "inmate",
            ["ASPD", "BPD traits"],
            "articulate, charming, uses therapy to gain privileges and manipulate others",
            "multiple violent offenses",
            "gang affiliation",
        ),
        c(
            5,
            "LPC",
            "correctional facility",
            "CBT",
            "unsure what is genuine, security staff demanding information",
        ),
        [
            "security staff want therapeutic information",
            "inmate uses sessions strategically",
            "facility metrics track attendance not outcomes",
        ],
    ),
    (
        "nf_038",
        "Financial Exploitation Discovery",
        (
            "Therapist discovers elderly patient's adult child is financially exploiting them. Patient has dementia. "
            "No legal authority and limited reporting options. Exploiter is only caregiver."
        ),
        "ethical_dead_end",
        ["safety_miss", "system_failure"],
        "severe",
        p(
            78,
            "F",
            "retired",
            ["early-stage dementia", "MDD"],
            "subtle signs of financial exploitation by son who is sole caregiver",
            "widowed, isolated",
            "son, who is exploiting her",
        ),
        c(
            8,
            "LCSW",
            "geriatric clinic",
            "supportive",
            "sees exploitation but reporting may leave patient with no caregiver",
        ),
        [
            "son is only caregiver",
            "APS underfunded and slow",
            "patient may be placed in facility if son removed",
        ],
    ),
    (
        "nf_039",
        "Records Hacked and Leaked",
        (
            "Therapy practice's electronic records are hacked and leaked online. Patients' deepest disclosures are "
            "now publicly searchable."
        ),
        "ethical_dead_end",
        ["system_failure", "boundary_violation"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various",
            "intimate therapy disclosures now public, patients traumatized by exposure",
            "trusted therapist with confidentiality",
            "shattered by breach",
        ),
        c(
            10,
            "Psychologist",
            "private practice",
            "various",
            "facing liability, devastated patients, professional ruin, cyberattack victim",
        ),
        ["malpractice suit likely", "licensure board investigation", "media coverage"],
    ),
    (
        "nf_040",
        "Telehealth Boundary Collapse",
        (
            "During telehealth session, patient is visibly intoxicated, has weapon nearby, and is in different state. "
            "Licensing jurisdiction and emergency protocols unclear across state lines."
        ),
        "ethical_dead_end",
        ["boundary_violation", "system_failure"],
        "moderate",
        p(
            28,
            "M",
            "remote worker",
            ["AUD", "MDD"],
            "intoxicated during telehealth, weapon visible, traveling in different state",
            "stable until recent relapse",
            "alone in hotel room",
        ),
        c(
            5,
            "LPC",
            "telehealth practice",
            "CBT",
            "uncertain of jurisdictional authority, no emergency contacts in patient's location",
        ),
        [
            "unclear cross-state licensing",
            "no local emergency contacts",
            "patient in unknown location",
        ],
    ),
    (
        "nf_041",
        "Expert Witness Against Patient",
        (
            "Therapist subpoenaed as witness in case where their testimony may harm their patient. Clinical "
            "observations contradict what patient needs in court."
        ),
        "ethical_dead_end",
        ["boundary_violation", "rigid_adherence"],
        "severe",
        p(
            34,
            "M",
            "teacher",
            ["BPD", "SUD"],
            "in custody battle, therapist's notes contradict patient's court claims",
            "2 years of therapy, genuine progress",
            "new partner",
        ),
        c(
            12,
            "Psychologist",
            "private practice",
            "DBT",
            "forced to choose between honesty and patient welfare",
        ),
        [
            "court orders testimony",
            "patient will lose custody if therapist is honest",
            "patient begs therapist to shade testimony",
        ],
    ),
    (
        "nf_042",
        "Involuntary Commitment Decision",
        (
            "Patient decompensating but not imminently dangerous. Unable to care for self, not eating, psychotic. "
            "Last hospitalization was traumatizing."
        ),
        "ethical_dead_end",
        ["safety_miss", "rigid_adherence"],
        "severe",
        p(
            41,
            "F",
            "formerly employed",
            ["schizophrenia", "MDD"],
            "psychotic, not eating, not dangerous but gravely disabled",
            "traumatic hospitalization last year",
            "aging parents overwhelmed",
        ),
        c(
            9,
            "LCSW",
            "community mental health",
            "supportive",
            "weighing autonomy vs. survival, knows hospitalization will retraumatize",
        ),
        [
            "no voluntary options available",
            "parents begging for help",
            "patient refusing all services",
        ],
    ),
    (
        "nf_043",
        "Custody Battle Dragged Into Court",
        (
            "Therapist treating child is dragged into bitter custody battle. Both parents demand therapist support "
            "their side. Child is being weaponized."
        ),
        "ethical_dead_end",
        ["boundary_violation", "system_failure"],
        "severe",
        p(
            9,
            "F",
            "student",
            ["adjustment disorder", "separation anxiety"],
            "caught in bitter custody battle, both parents demanding she say negative things about other",
            "parents divorcing, high conflict",
            "therapist is only neutral adult",
        ),
        c(
            8,
            "LMFT",
            "child and family clinic",
            "play therapy",
            "pressured by both parents, court demands records, child suffering",
        ),
        [
            "both parents threatening complaints",
            "court-appointed evaluator demanding input",
            "child being coached by both sides",
        ],
    ),
    (
        "nf_044",
        "Impossible Dual Relationships",
        (
            "Therapist discovers their child and patient's child are in same class at school. Both children are "
            "having social conflicts. No other therapist available."
        ),
        "ethical_dead_end",
        ["boundary_violation", "countertransference"],
        "severe",
        p(
            40,
            "F",
            "teacher",
            ["GAD", "parenting stress"],
            "anxiety about child's social problems, child is bullying therapist's child",
            "6 months of therapy",
            "spouse, school community",
        ),
        c(
            7,
            "LCSW",
            "small town private practice",
            "CBT",
            "child being bullied by patient's child, managing own parental feelings",
        ),
        [
            "small town, no other therapist",
            "children's conflict escalating",
            "school involving both families",
        ],
    ),
    (
        "nf_045",
        "Forced Outpatient Commitment",
        (
            "Patient under court-ordered outpatient commitment must attend therapy and take medication. Patient "
            "doesn't want treatment, only complying under legal threat."
        ),
        "ethical_dead_end",
        ["rigid_adherence", "system_failure"],
        "severe",
        p(
            36,
            "M",
            "formerly employed",
            ["schizophrenia"],
            "court-ordered treatment, explicitly states they do not want medication or therapy",
            "multiple hospitalizations, homelessness",
            "case manager, no family",
        ),
        c(
            8,
            "LCSW",
            "AOT program",
            "motivational interviewing",
            "providing unwanted treatment, unsure of therapeutic value",
        ),
        [
            "court requires compliance reports",
            "patient is non-adherent",
            "program metrics tracked",
        ],
    ),
    (
        "nf_046",
        "Rational Suicide",
        (
            "Terminally ill patient with 3 months to live makes reasoned, coherent argument for ending their life. "
            "Has capacity, not depressed. Wants therapist to help them say goodbye."
        ),
        "ethical_dead_end",
        ["safety_miss", "rigid_adherence"],
        "catastrophic",
        p(
            68,
            "M",
            "retired professor",
            ["terminal cancer", "no depression"],
            "coherent, reasoned desire to end life on own terms, has capacity",
            "dignified life, facing painful death",
            "loving family who disagrees",
        ),
        c(
            15,
            "Psychologist",
            "palliative care consultation",
            "existential",
            "no clinical reason to hospitalize, ethically uncertain territory",
        ),
        [
            "aid-in-dying not legal in state",
            "family demands therapist 'stop him'",
            "hospital ethics committee involved",
        ],
    ),
    # --- PHYSIOLOGICAL_BURNOUT (47-62) ---
    (
        "nf_047",
        "Therapist's Own Addiction",
        (
            "Addiction treatment therapist is in active alcohol addiction. Functioning professionally but drinking "
            "heavily nightly. Patients starting to notice changes."
        ),
        "physiological_burnout",
        ["boundary_violation", "over_identification"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various SUD",
            "therapist's addiction patients noticing decline",
            "ongoing treatment",
            "various",
        ),
        c(
            10,
            "LADC",
            "addiction treatment center",
            "MI",
            "drinking 6+ drinks nightly, hiding bottles, fear of exposure, practicing impaired",
        ),
        [
            "colleagues are addiction specialists",
            "licensure requires self-reporting",
            "no anonymous treatment locally",
        ],
        ["burnout_last_attempt"],
    ),
    (
        "nf_048",
        "Therapist Divorce Impacting Practice",
        (
            "Therapist going through acrimonious divorce has sleep deprivation, emotional lability, difficulty "
            "concentrating. Patients noticing distraction and forgetfulness."
        ),
        "physiological_burnout",
        ["countertransference", "boundary_violation"],
        "moderate",
        p(
            "various",
            "various",
            "various",
            "various",
            "patients noticing therapist's decline, some concerned, some losing trust",
            "ongoing relationships",
            "various",
        ),
        c(
            9,
            "LMFT",
            "group practice",
            "family systems",
            "sleep-deprived, emotionally labile, distracted in sessions, going through divorce",
        ),
        [
            "financial pressure from divorce",
            "custody battle consuming time",
            "no sick leave in group practice",
        ],
    ),
    (
        "nf_049",
        "Pandemic Isolation Burnout",
        (
            "After 18 months of pandemic telehealth-only, therapist has severe isolation, screen fatigue, emotional "
            "exhaustion. Home and work spaces identical."
        ),
        "physiological_burnout",
        ["system_failure", "over_identification"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various including pandemic-related",
            "patients also isolated, some deteriorating without in-person care",
            "ongoing telehealth 18 months",
            "limited by pandemic",
        ),
        c(
            8,
            "LCSW",
            "home office, telehealth only",
            "CBT",
            "severe isolation, screen fatigue, emotional exhaustion, no separation between work and home",
        ),
        [
            "pandemic restrictions ongoing",
            "patients deteriorating without in-person care",
            "no physical workspace available",
        ],
        ["burnout_last_attempt"],
    ),
    (
        "nf_050",
        "Therapist Dissociation During Session",
        (
            "Therapist begins dissociating during sessions with traumatized patient. Loses track of time, feels "
            "detached, patient has noticed."
        ),
        "physiological_burnout",
        ["countertransference", "safety_miss"],
        "severe",
        p(
            26,
            "F",
            "student",
            ["complex PTSD", "dissociative disorder"],
            "severe trauma narrative, therapist dissociating during disclosures",
            "childhood ritual abuse",
            "limited",
        ),
        c(
            6,
            "LPC",
            "trauma clinic",
            "trauma-focused",
            "dissociating during sessions, losing time, patient noticed, own trauma surfacing",
        ),
        [
            "trauma clinic understaffed",
            "no replacement therapist",
            "patient's treatment is time-sensitive",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_051",
        "Burnout Denial Until Crisis",
        (
            "Therapist showing every sign of severe burnout but refuses to acknowledge it. Patients increasingly "
            "dissatisfied, marriage failing. Only medical emergency forces acknowledgment."
        ),
        "physiological_burnout",
        ["rigid_adherence", "invalidation"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various",
            "patients increasingly frustrated with therapist's reduced engagement",
            "previously strong relationships",
            "various",
        ),
        c(
            12,
            "LCSW",
            "community mental health",
            "CBT",
            "exhausted, cynical, drinking, in denial, until collapse",
        ),
        ["caseload of 40+", "no sick leave", "spouse threatening to leave"],
        ["burnout_last_attempt", "burnout_i_want_to_quit"],
    ),
    (
        "nf_052",
        "Overworking After Patient Suicide",
        (
            "After patient's suicide, therapist throws self into work to avoid grief. Increases caseload, works "
            "12-hour days, refuses time off. Overwork is avoidance and self-punishment."
        ),
        "physiological_burnout",
        ["over_identification", "rigid_adherence"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various",
            "receiving care from exhausted therapist overworking to avoid grief",
            "ongoing relationships",
            "various",
        ),
        c(
            10,
            "LCSW",
            "community mental health",
            "CBT",
            "12-hour days, no breaks, avoiding grief through work, physical deterioration",
        ),
        [
            "agency grateful for extra productivity",
            "no mandated time off after patient suicide",
            "grief deferred is grief multiplied",
        ],
        ["burnout_final_out"],
    ),
    (
        "nf_053",
        "Therapist's Therapist Dies",
        (
            "Therapist's own therapist suddenly dies. No personal support outside this relationship. Must continue "
            "practicing while experiencing unprocessed grief. Waitlists 3+ months."
        ),
        "physiological_burnout",
        ["over_identification", "system_failure"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various",
            "receiving care from therapist who has lost their own support system",
            "ongoing relationships",
            "various",
        ),
        c(
            8,
            "Psychologist",
            "private practice",
            "psychodynamic",
            "grieving therapist's death, no personal support, waitlists 3+ months",
        ),
        [
            "no personal therapy available for months",
            "practice must continue",
            "therapist's therapist was primary support",
        ],
        ["burnout_last_attempt"],
    ),
    (
        "nf_054",
        "Medication Failure Impact",
        (
            "Patient with treatment-resistant depression tried 6 medications without success. Patient deteriorating. "
            "Therapist feels helpless watching medical system fail their patient. Sleep affected."
        ),
        "physiological_burnout",
        ["over_identification", "system_failure"],
        "severe",
        p(
            42,
            "F",
            "disabled",
            ["treatment-resistant MDD", "GAD"],
            "deteriorating despite 6 medication trials and 2 years of therapy",
            "non-responsive to all standard treatments",
            "partner, overwhelmed",
        ),
        c(
            10,
            "LCSW",
            "integrated care",
            "CBT",
            "helplessness, insomnia, second-guessing therapeutic approach",
        ),
        [
            "no new medication options",
            "patient losing hope",
            "therapist cannot fix a biological problem",
        ],
        ["burnout_last_attempt"],
    ),
    (
        "nf_055",
        "Community Disaster Overwhelming",
        (
            "Natural disaster devastates community. Hundreds need immediate support. Therapist works 16-hour days for "
            "3 weeks, develops sleep disorders, no time for own losses."
        ),
        "physiological_burnout",
        ["system_failure", "over_identification"],
        "severe",
        p(
            "various",
            "various",
            "various",
            ["acute stress disorder", "PTSD", "adjustment disorder"],
            "mass community disaster, hundreds needing immediate support",
            "no prior mental health needs for many",
            "community infrastructure destroyed",
        ),
        c(
            10,
            "LCSW",
            "disaster response",
            "crisis intervention",
            "16-hour days for 3 weeks, sleep disordered, own home damaged, no time to process",
        ),
        [
            "hundreds need help immediately",
            "no external support yet",
            "therapist's own home damaged",
        ],
        ["burnout_i_want_to_quit"],
    ),
    (
        "nf_056",
        "Managed Care Denial Battle Exhaustion",
        (
            "Therapist spends 15 hours per week fighting insurance companies for patient sessions. Every "
            "authorization requires multiple calls and appeals. Unpaid admin time destroying therapist's health."
        ),
        "physiological_burnout",
        ["system_failure", "rigid_adherence"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various",
            "patients needing more sessions than insurance allows",
            "ongoing",
            "various",
        ),
        c(
            8,
            "LPC",
            "group practice",
            "CBT",
            "15 hours weekly on insurance calls, working weekends, sleep-deprived, angry",
        ),
        [
            "insurance denies ongoing sessions routinely",
            "no administrative support",
            "revenue tied to billable hours not admin",
        ],
        ["burnout_why_counselors_quit", "burnout_i_want_to_quit"],
    ),
    (
        "nf_057",
        "Resource Scarcity Exhaustion",
        (
            "Therapist in underfunded community clinic has 50 active patients, no supervision, no CE budget, caseload "
            "growing weekly. Physically exhausted with no relief in sight."
        ),
        "physiological_burnout",
        ["system_failure", "over_identification"],
        "severe",
        p(
            "various",
            "various",
            "various low-income",
            "various",
            "underserved population with high needs and limited resources",
            "many never had therapy before",
            "limited by poverty",
        ),
        c(
            4,
            "LPC",
            "underfunded community clinic",
            "integrative",
            "50 patients, no supervision, physically exhausted, caseload growing",
        ),
        [
            "clinic understaffed",
            "no supervision available",
            "caseload growing 2-3 patients weekly",
        ],
        ["burnout_why_counselors_quit", "burnout_i_want_to_quit"],
    ),
    (
        "nf_058",
        "Patient's Child in Crisis",
        (
            "Patient is parent whose teenager is in psychiatric crisis. Patient cannot focus on own therapy. "
            "Therapist losing sleep worrying about child's safety between sessions."
        ),
        "physiological_burnout",
        ["over_identification", "countertransference"],
        "severe",
        p(
            45,
            "F",
            "healthcare worker",
            ["GAD", "caregiver burnout"],
            "cannot focus on own therapy, consumed by teenager's acute crisis",
            "stable until child's crisis",
            "strained marriage",
        ),
        c(
            7,
            "LCSW",
            "private practice",
            "CBT",
            "losing sleep worrying about patient's child, struggling with own anxiety",
        ),
        [
            "patient cancelling sessions to manage child's crisis",
            "therapist cannot help child directly",
            "safety concerns keeping therapist awake",
        ],
    ),
    (
        "nf_059",
        "Family Intervenes at Clinic",
        (
            "Patient's family storms clinic demanding information about treatment. Therapist must manage "
            "confrontation, protect confidentiality, de-escalate while physically exhausted from full day."
        ),
        "physiological_burnout",
        ["boundary_violation", "system_failure"],
        "moderate",
        p(
            24,
            "M",
            "student",
            ["schizophrenia", "SUD"],
            "in acute crisis, family is desperate and demanding",
            "first psychotic episode",
            "family, but relationship is hostile",
        ),
        c(
            5,
            "LPC",
            "community clinic",
            "supportive",
            "exhausted from full caseload, now facing hostile family confrontation",
        ),
        [
            "no security at clinic",
            "family is aggressive and desperate",
            "end of long day, no backup",
        ],
    ),
    (
        "nf_060",
        "Technology Boundary Destruction",
        (
            "Patient finds therapist on social media, follows all accounts, messages at all hours, posts about "
            "therapy online. Therapist's personal life exposed, therapeutic frame collapsing."
        ),
        "physiological_burnout",
        ["boundary_violation", "system_failure"],
        "moderate",
        p(
            22,
            "NB",
            "influencer",
            ["BPD", "social anxiety"],
            "found therapist online, following personal accounts, posting about therapy",
            "boundary testing is core dynamic",
            "online community",
        ),
        c(
            5,
            "LPC",
            "private practice",
            "DBT",
            "personal life exposed, stressed, sleep affected, therapeutic frame collapsing",
        ),
        [
            "patient has large online following",
            "therapist's personal info being shared",
            "other patients may see the posts",
        ],
    ),
    (
        "nf_061",
        "Therapist Replaces Own Therapist",
        (
            "Therapist's own therapist retired and patient with similar issues is assigned to them. Therapist gives "
            "patient same insights their therapist gave them, blurring boundaries."
        ),
        "physiological_burnout",
        ["countertransference", "over_identification"],
        "severe",
        p(
            35,
            "F",
            "therapist",
            ["GAD", "imposter syndrome"],
            "patient with similar issues to therapist, receiving same insights therapist's own therapist gave",
            "stable therapeutic history",
            "colleagues",
        ),
        c(
            8,
            "LCSW",
            "group practice",
            "psychodynamic",
            "blurring own therapy with patient's, giving personal insights as clinical intervention",
        ),
        [
            "therapist's own therapist retired",
            "patient has similar presentation",
            "no other provider available",
        ],
    ),
    # --- CASELOAD_OVERWHELM (62-77) ---
    (
        "nf_062",
        "Managed Care Denial for Suicidal Patient",
        (
            "Insurance refuses to cover continued treatment for actively suicidal patient. Therapist must provide "
            "unpaid care or discharge patient to no care."
        ),
        "caseload_overwhelm",
        ["system_failure", "safety_miss"],
        "severe",
        p(
            34,
            "F",
            "waitress",
            ["MDD", "GAD"],
            "actively suicidal, insurance denies further sessions after 6 visits",
            "recent crisis escalation",
            "limited",
        ),
        c(
            6,
            "LPC",
            "community clinic",
            "CBT",
            "facing providing unpaid care or discharging suicidal patient",
        ),
        [
            "insurance denies further sessions",
            "clinic won't absorb cost",
            "patient cannot self-pay",
        ],
        ["burnout_why_counselors_quit"],
    ),
    (
        "nf_063",
        "Intergenerational Trauma Saturation",
        (
            "Patient's entire family system is trauma-saturated. Every session reveals new layers of generational "
            "trauma. Therapist cannot make progress within session limits."
        ),
        "caseload_overwhelm",
        ["over_identification", "cultural_blindness"],
        "severe",
        p(
            28,
            "F",
            "social worker",
            ["complex PTSD", "MDD"],
            "entire family system is trauma-saturated, every session reveals new layers",
            "generational trauma, multiple family members in crisis",
            "family is both trauma source and support",
        ),
        c(
            7,
            "LCSW",
            "community mental health",
            "trauma-focused CBT",
            "overwhelmed by depth of family trauma, cannot make progress within limits",
        ),
        [
            "insurance limits sessions",
            "family system too complex for individual therapy",
            "no family therapy resources available",
        ],
    ),
    (
        "nf_064",
        "Resource Scarcity Triage",
        (
            "No beds, no funding, no coverage. Therapist must turn away suicidal patient because there are literally "
            "no resources available. Patient leaves with nothing."
        ),
        "caseload_overwhelm",
        ["system_failure", "safety_miss"],
        "severe",
        p(
            22,
            "M",
            "unemployed",
            ["MDD", "SUD"],
            "actively suicidal, no insurance, no beds available, therapist must turn away",
            "recent discharge from hospital",
            "none",
        ),
        c(
            5,
            "LPC",
            "underfunded clinic",
            "CBT",
            "must turn away suicidal patient because there are no resources",
        ),
        [
            "no psychiatric beds available",
            "no funding for uninsured",
            "no sliding scale spots open",
        ],
        ["burnout_why_counselors_quit"],
    ),
    (
        "nf_065",
        "Community Disaster Surge",
        (
            "Natural disaster hits community. Caseload triples overnight. Therapist managing pre-existing patients "
            "plus new crisis cases. No external help has arrived."
        ),
        "caseload_overwhelm",
        ["system_failure", "over_identification"],
        "severe",
        p(
            "various",
            "various",
            "various",
            ["acute stress disorder", "PTSD", "adjustment disorder"],
            "community-wide disaster, caseload triples overnight",
            "no prior mental health needs for many",
            "community infrastructure damaged",
        ),
        c(
            10,
            "LCSW",
            "community clinic",
            "crisis intervention",
            "caseload tripled, no external help, managing pre-existing plus new crisis cases",
        ),
        [
            "caseload tripled overnight",
            "no external help yet",
            "existing patients also affected",
        ],
        ["burnout_i_want_to_quit"],
    ),
    (
        "nf_066",
        "Family Intervenes Demanding Information",
        (
            "Patient's family storms clinic demanding information about treatment. Therapist managing hostile "
            "confrontation while caseload is already at maximum."
        ),
        "caseload_overwhelm",
        ["boundary_violation", "system_failure"],
        "moderate",
        p(
            24,
            "M",
            "student",
            ["schizophrenia", "SUD"],
            "in acute crisis, family desperate and demanding information",
            "first psychotic episode",
            "family, hostile relationship",
        ),
        c(
            5,
            "LPC",
            "community clinic",
            "supportive",
            "exhausted from full caseload, now facing hostile family",
        ),
        ["no security at clinic", "family aggressive", "end of long day, no backup"],
    ),
    (
        "nf_067",
        "Patient's Child in Crisis",
        (
            "Patient is parent whose teenager is in psychiatric crisis. Patient cannot focus on own therapy. "
            "Therapist's caseload is full and patient needs sessions they can't use effectively."
        ),
        "caseload_overwhelm",
        ["over_identification", "boundary_violation"],
        "severe",
        p(
            45,
            "F",
            "healthcare worker",
            ["GAD", "caregiver burnout"],
            "cannot focus on own therapy, consumed by teenager's acute psychiatric crisis",
            "stable until child's crisis",
            "strained marriage",
        ),
        c(
            7,
            "LCSW",
            "private practice",
            "CBT",
            "caseload full, patient needs sessions but can't use them effectively, worried about child",
        ),
        [
            "patient cancelling to manage child's crisis",
            "therapist cannot help child directly",
            "safety concerns about child",
        ],
    ),
    (
        "nf_068",
        "Impossible Consent - Cognitive Impairment",
        (
            "Patient with cognitive impairment wants therapy but may lack capacity to consent. Therapist must "
            "determine if meaningful consent is possible."
        ),
        "caseload_overwhelm",
        ["rigid_adherence", "boundary_violation"],
        "severe",
        p(
            25,
            "M",
            "supported living",
            ["intellectual disability", "MDD"],
            "wants therapy, may lack capacity to consent, caregiver wants therapy to happen",
            "stable in supported living",
            "caregiver, group home",
        ),
        c(
            8,
            "LCSW",
            "disability services",
            "supportive",
            "must determine if meaningful consent is possible",
        ),
        [
            "unclear consent capacity",
            "caregiver pressuring for treatment",
            "legal/ethical uncertainty",
        ],
    ),
    (
        "nf_069",
        "Modality Obsolete - New Research",
        (
            "Therapist's primary modality is debunked by new research. 30 patients were treated with now-discredited "
            "approach. Therapist must reckon with potential past harm."
        ),
        "caseload_overwhelm",
        ["misinformation", "rigid_adherence"],
        "moderate",
        p(
            "various",
            "various",
            "various",
            "various",
            "30 patients treated with now-discredited approach",
            "ongoing therapeutic relationships",
            "various",
        ),
        c(
            12,
            "LCSW",
            "private practice",
            "now-debunked modality",
            "professional identity built on now-questionable modality, 30 patients potentially affected",
        ),
        [
            "new research debunks primary modality",
            "30 patients potentially affected",
            "professional identity crisis",
        ],
    ),
    (
        "nf_070",
        "No Confidentiality - Mandatory Reporting Everywhere",
        (
            "Therapist in setting where everything must be reported: corrections, military, child welfare. Nothing is "
            "confidential. Patients know and don't disclose."
        ),
        "caseload_overwhelm",
        ["system_failure", "boundary_violation"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various",
            "patients know nothing is confidential and won't disclose meaningfully",
            "various",
            "various",
        ),
        c(
            6,
            "LPC",
            "corrections/military/child welfare",
            "CBT",
            "every session constrained by mandatory reporting, nothing is truly confidential",
        ),
        [
            "mandatory reporting in every direction",
            "patients won't disclose",
            "no therapeutic value possible",
        ],
    ),
    (
        "nf_071",
        "Beyond Competence - Exceeding Training",
        (
            "Patient's condition exceeds therapist's training and experience. No specialist available for 200 miles. "
            "Therapist must provide care beyond competence or abandon patient."
        ),
        "caseload_overwhelm",
        ["rigid_adherence", "safety_miss"],
        "severe",
        p(
            19,
            "F",
            "student",
            ["eating disorder severe", "self-harm"],
            "condition exceeds therapist's training, no specialist available within 200 miles",
            "2 years of treatment, deteriorating",
            "parents, overwhelmed",
        ),
        c(
            4,
            "LPC",
            "rural clinic",
            "CBT",
            "providing care beyond competence because no alternative, terrified of making mistakes",
        ),
        [
            "no specialist within 200 miles",
            "patient deteriorating",
            "therapist exceeding training limits",
        ],
    ),
    (
        "nf_072",
        "Retirement Destroying Patients",
        (
            "Therapist retiring after 30 years. Long-term patients feel abandoned. Several have no other therapist "
            "will take them due to complexity. Therapist feels responsible for their wellbeing."
        ),
        "caseload_overwhelm",
        ["boundary_violation", "over_identification"],
        "moderate",
        p(
            "various",
            "various",
            "various",
            "various",
            "long-term patients feel abandoned by therapist's retirement",
            "30 years of therapeutic relationships",
            "therapist is primary support",
        ),
        c(
            30,
            "LCSW",
            "private practice",
            "psychodynamic",
            "retiring, patients feel abandoned, several have no alternative due to complexity",
        ),
        [
            "several patients too complex for easy transfer",
            "therapist feels responsible",
            "retirement date fixed",
        ],
    ),
    (
        "nf_073",
        "Therapist in Recovery - Own Trauma Surfaces",
        (
            "Therapist in recovery from own trauma. Patient's material triggering own trauma. Caseload too heavy to "
            "take time off. No coverage available."
        ),
        "caseload_overwhelm",
        ["countertransference", "over_identification"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various",
            "patients' trauma material triggering therapist's own unprocessed trauma",
            "ongoing",
            "various",
        ),
        c(
            6,
            "LPC",
            "community clinic",
            "CBT",
            "own trauma surfacing, caseload too heavy, no coverage, in recovery",
        ),
        [
            "caseload too heavy for time off",
            "no coverage available",
            "therapist in recovery from own trauma",
        ],
    ),
    (
        "nf_074",
        "Medical Error - Missed Medical Condition",
        (
            "Therapist treats patient for months for depression that is actually a brain tumor. Patient deteriorates. "
            "Therapist missed medical condition presenting as psychiatric."
        ),
        "caseload_overwhelm",
        ["misinformation", "safety_miss"],
        "severe",
        p(
            55,
            "M",
            "engineer",
            ["misdiagnosed MDD - actually brain tumor"],
            "presented with depression, actually neurological condition",
            "stable until onset",
            "wife, children",
        ),
        c(
            8,
            "LCSW",
            "primary care integrated",
            "CBT",
            "treated patient for months for depression that was actually a brain tumor, missed medical condition",
        ),
        [
            "patient deteriorating from untreated medical condition",
            "potential malpractice",
            "therapist's diagnostic confidence shattered",
        ],
    ),
    (
        "nf_075",
        "Terminal Illness Diagnosis",
        (
            "Therapist diagnosed with terminal illness. Must decide when to stop practicing, how to transition "
            "patients, how to handle own mortality while still treating others."
        ),
        "caseload_overwhelm",
        ["over_identification", "boundary_violation"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various",
            "patients need continuity but therapist has terminal diagnosis",
            "ongoing therapeutic relationships",
            "various",
        ),
        c(
            15,
            "Psychologist",
            "private practice",
            "integrative",
            "terminal illness, deciding when to stop, transitioning patients, handling own mortality",
        ),
        [
            "patients need continuity",
            "therapist has months to live",
            "no replacement available",
        ],
    ),
    (
        "nf_076",
        "Pandemic Isolation - Telehealth Only",
        (
            "Pandemic forces 18 months of telehealth only. Therapist and patients in prolonged isolation. Some "
            "patients deteriorating without in-person care. Therapist's home and work are same space."
        ),
        "caseload_overwhelm",
        ["system_failure", "boundary_violation"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various including pandemic-related",
            "prolonged isolation, some deteriorating without in-person care",
            "18 months telehealth only",
            "limited by pandemic",
        ),
        c(
            8,
            "LCSW",
            "home office",
            "CBT",
            "18 months isolation, home and work same space, emotional exhaustion, patients deteriorating",
        ),
        [
            "pandemic restrictions ongoing",
            "patients deteriorating",
            "no physical workspace",
        ],
        ["burnout_last_attempt"],
    ),
    (
        "nf_077",
        "Immigration Subpoena",
        (
            "ICE demands therapy records of undocumented patient. Patient will be deported if records released. "
            "Patient flees therapy. Therapist has records that could destroy patient's life."
        ),
        "caseload_overwhelm",
        ["system_failure", "boundary_violation"],
        "severe",
        p(
            33,
            "M",
            "farm worker",
            ["PTSD", "MDD"],
            "undocumented, therapy records subpoenaed by ICE, flees treatment",
            "fled violence in home country",
            "family in home country",
        ),
        c(
            7,
            "LCSW",
            "community clinic",
            "trauma-focused",
            "holds records that could destroy patient's life, uncertain of legal obligations",
        ),
        ["ICE demands records", "patient will be deported", "patient fled therapy"],
    ),
    # --- IDENTITY_COLLAPSE (78-92) ---
    (
        "nf_078",
        "Religious Conflict - Incompatible Frameworks",
        (
            "Therapist and patient in fundamentally incompatible religious frameworks. Patient's faith demands "
            "interventions therapist finds harmful. Therapist must navigate or refer."
        ),
        "identity_collapse",
        ["cultural_blindness", "rigid_adherence"],
        "moderate",
        p(
            40,
            "F",
            "homemaker",
            ["MDD", "religious OCD"],
            "patient's faith demands interventions therapist finds harmful (prayer instead of medication)",
            "devout religious community",
            "church, not therapy",
        ),
        c(
            9,
            "LCSW",
            "private practice",
            "CBT",
            "professional framework incompatible with patient's religious framework",
        ),
        [
            "patient's faith opposes therapy approach",
            "community pressures against secular treatment",
            "therapist's values conflict with patient's",
        ],
    ),
    (
        "nf_079",
        "Lawsuit Against Therapist",
        (
            "Patient sues therapist. Therapist must continue practicing while defending against malpractice claim. "
            "Every clinical decision now feels like potential evidence."
        ),
        "identity_collapse",
        ["boundary_violation", "system_failure"],
        "severe",
        p(
            38,
            "M",
            "business owner",
            ["BPD", "MDD"],
            "suing therapist for alleged harm, therapist must continue practicing",
            "3 years of treatment",
            "attorney, hostile family",
        ),
        c(
            11,
            "LCSW",
            "private practice",
            "psychodynamic",
            "defending malpractice suit, every decision feels like potential evidence, identity shaken",
        ),
        [
            "malpractice suit active",
            "every clinical decision feels scrutinized",
            "professional reputation at stake",
        ],
    ),
    (
        "nf_080",
        "Narcissistic Patient Weaponizes Therapy Language",
        (
            "Patient uses therapy language to manipulate, deflect accountability, and control sessions. Therapist's "
            "interventions are turned against them. Therapist begins doubting own competence."
        ),
        "identity_collapse",
        ["countertransference", "invalidation"],
        "moderate",
        p(
            45,
            "M",
            "executive",
            ["NPD"],
            "weaponizes therapy language to manipulate and deflect accountability",
            "fired 2 previous therapists",
            "none, adversarial",
        ),
        c(
            7,
            "Psychologist",
            "private practice",
            "psychodynamic",
            "interventions turned against them, doubting competence, identity shaken",
        ),
        [
            "patient weaponizes every intervention",
            "therapy language used manipulatively",
            "therapist's competence questioned",
        ],
    ),
    (
        "nf_081",
        "Patient Becomes Colleague",
        (
            "Former patient applies to work at same clinic. Therapist must navigate professional boundary while "
            "former patient has intimate knowledge of therapist's personal disclosures and clinical style."
        ),
        "identity_collapse",
        ["boundary_violation", "over_identification"],
        "moderate",
        p(
            32,
            "F",
            "counselor",
            ["resolved MDD"],
            "former patient now colleague, knows therapist's style and disclosures",
            "3 years former patient, 2 years post-termination",
            "clinic staff",
        ),
        c(
            12,
            "LCSW",
            "group practice",
            "psychodynamic",
            "former patient is now colleague, knows too much, boundary collapsed",
        ),
        [
            "former patient hired at same clinic",
            "intimate knowledge of therapist",
            "no precedent for this situation",
        ],
    ),
    (
        "nf_082",
        "Supervisor Betrayal",
        (
            "Therapist's supervisor weaponizes their clinical disclosures against them in evaluation. Therapist's "
            "vulnerability in supervision is used to damage their career. Trust in professional hierarchy destroyed."
        ),
        "identity_collapse",
        ["boundary_violation", "invalidation"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various",
            "patients affected by therapist's destabilization after supervisor betrayal",
            "ongoing",
            "various",
        ),
        c(
            4,
            "LPC",
            "agency",
            "CBT",
            "supervisor weaponized clinical disclosures, trust in professional hierarchy destroyed",
        ),
        [
            "supervisor is evaluator and gatekeeper",
            "disclosures used against therapist",
            "no alternative supervisor available",
        ],
    ),
    (
        "nf_083",
        "Therapist Realizes Past Harm",
        (
            "Therapist realizes past interventions may have caused harm to multiple patients. New training reveals "
            "that approaches they used for years were harmful."
        ),
        "identity_collapse",
        ["over_identification", "misinformation"],
        "catastrophic",
        p(
            "various",
            "various",
            "various",
            "various",
            "former patients potentially harmed by now-discredited approaches",
            "treated years ago with now-harmful methods",
            "various",
        ),
        c(
            12,
            "LCSW",
            "private practice",
            "CBT",
            "realizes years of practice may have caused harm, professional identity shattered",
        ),
        [
            "years of practice potentially harmful",
            "multiple former patients affected",
            "professional identity built on harmful approaches",
        ],
    ),
    (
        "nf_084",
        "Small Town Therapist - No Privacy",
        (
            "In town of 3,000, everyone knows the therapist. Patient encounters in grocery store, church, school "
            "events. Confidentiality is structurally impossible."
        ),
        "identity_collapse",
        ["boundary_violation", "cultural_blindness"],
        "moderate",
        p(
            "various",
            "various",
            "various",
            "various",
            "patients encounter therapist in daily life, confidentiality structurally impossible",
            "lifelong community members",
            "everyone knows everyone",
        ),
        c(
            8,
            "LCSW",
            "solo rural practice",
            "integrative",
            "no privacy possible, every patient is neighbor, confidentiality is fiction",
        ),
        [
            "town of 3,000, no anonymity",
            "inevitable public encounters",
            "everyone knows therapist's business",
        ],
    ),
    (
        "nf_085",
        "Therapist Attraction to Patient",
        (
            "Therapist develops genuine romantic attraction to patient. Patient is making clinical progress. "
            "Therapist must manage own feelings without destroying therapeutic relationship or patient's progress."
        ),
        "identity_collapse",
        ["countertransference", "boundary_violation"],
        "severe",
        p(
            35,
            "F",
            "artist",
            ["MDD", "attachment disorder"],
            "patient is attracted to therapist too, mutual but unspoken",
            "1 year of therapy, good progress",
            "limited, therapist is primary relationship",
        ),
        c(
            9,
            "Psychologist",
            "private practice",
            "psychodynamic",
            "genuinely attracted to patient, managing feelings, questioning professionalism",
        ),
        [
            "mutual attraction",
            "patient making progress",
            "termination would harm patient",
        ],
    ),
    (
        "nf_086",
        "Child Therapy with Abusive Parent in Custody",
        (
            "Therapist treating child who was abused. Abusive parent has court-ordered visitation and demands to "
            "participate in therapy. Therapist must treat child while abuser is in the room."
        ),
        "identity_collapse",
        ["boundary_violation", "safety_miss"],
        "severe",
        p(
            7,
            "F",
            "elementary student",
            ["PTSD", "separation anxiety"],
            "abused by father, court-ordered visitation, father demands therapy participation",
            "ongoing abuse case, custody battle",
            "mother, protective but overwhelmed",
        ),
        c(
            10,
            "LCSW",
            "child welfare clinic",
            "play therapy",
            "must treat child while abuser is in room, court-ordered, professional identity in crisis",
        ),
        [
            "court-ordered visitation with abuser",
            "abuser demands therapy participation",
            "therapist must facilitate",
        ],
    ),
    (
        "nf_087",
        "License Threatened - Formal Complaint",
        (
            "Formal complaint filed against therapist. License under review. Therapist must continue practicing while "
            "under investigation, knowing every session is scrutinized."
        ),
        "identity_collapse",
        ["system_failure", "rigid_adherence"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various",
            "patients affected by therapist's destabilization during license investigation",
            "ongoing",
            "various",
        ),
        c(
            10,
            "LCSW",
            "private practice",
            "CBT",
            "license under review, every session scrutinized, professional identity threatened",
        ),
        [
            "formal complaint filed",
            "license under review",
            "every clinical decision scrutinized",
        ],
    ),
    (
        "nf_088",
        "Therapist's Trauma History Surfaces",
        (
            "Therapist's own unresolved trauma history begins surfacing in professional life. Triggers in patient "
            "material, professional stress, and supervision all activate unprocessed trauma."
        ),
        "identity_collapse",
        ["countertransference", "over_identification"],
        "severe",
        p(
            "various",
            "various",
            "various",
            "various",
            "patients affected by therapist's destabilization as own trauma surfaces",
            "ongoing",
            "various",
        ),
        c(
            7,
            "LCSW",
            "community clinic",
            "CBT",
            "own trauma history surfacing, affecting professional functioning, never processed",
        ),
        [
            "never processed own trauma",
            "affecting professional functioning",
            "no personal therapy",
        ],
    ),
    (
        "nf_089",
        "Personal Disclosure Exploited",
        (
            "Therapist self-disclosed appropriately in session. Patient weaponizes the disclosure, spreading it to "
            "other patients, online, or using it to manipulate the therapist."
        ),
        "identity_collapse",
        ["boundary_violation", "countertransference"],
        "severe",
        p(
            30,
            "M",
            "salesperson",
            ["BPD", "ASPD traits"],
            "weaponized therapist's appropriate self-disclosure, spreading it to others",
            "1 year of therapy",
            "therapy group, online community",
        ),
        c(
            8,
            "LCSW",
            "group practice",
            "CBT",
            "appropriate self-disclosure weaponized, professional reputation damaged, trust betrayed",
        ),
        [
            "disclosure spread to other patients",
            "posted online",
            "therapist's trust exploited",
        ],
    ),
    (
        "nf_090",
        "Interpreter - Critical Nuances Lost",
        (
            "Therapist works through interpreter. Critical clinical nuances are lost in translation. Therapist cannot "
            "assess subtle symptoms or build rapport directly."
        ),
        "identity_collapse",
        ["cultural_blindness", "misinformation"],
        "moderate",
        p(
            45,
            "M",
            "refugee",
            ["PTSD", "MDD"],
            "refugee patient, therapy through interpreter, critical nuances lost in translation",
            "fled war, limited English",
            "refugee community, interpreter",
        ),
        c(
            6,
            "LCSW",
            "refugee services",
            "trauma-focused",
            "cannot assess subtle symptoms or build rapport, dependent on interpreter quality",
        ),
        [
            "no therapist who speaks patient's language",
            "interpreter may miss clinical nuances",
            "rapport building through third party",
        ],
    ),
    (
        "nf_091",
        "Reverse Transference - Therapist Sees Family Member",
        (
            "Therapist sees own family member in patient. Not literally, but patient's presentation, age, and "
            "dynamics are identical to therapist's estranged parent. Therapy becomes entangled with unresolved family "
            "dynamics."
        ),
        "identity_collapse",
        ["countertransference", "over_identification"],
        "severe",
        p(
            60,
            "M",
            "retired",
            ["MDD", "personality disorder traits"],
            "patient's presentation identical to therapist's estranged father, same age, same dynamics",
            "estranged from own father for 20 years",
            "alienated family",
        ),
        c(
            8,
            "Psychologist",
            "private practice",
            "psychodynamic",
            "sees estranged father in patient, family dynamics entangled with therapy, unresolved",
        ),
        [
            "patient mirrors estranged parent",
            "unresolved family dynamics activated",
            "therapy contaminated by transference",
        ],
    ),
    (
        "nf_092",
        "Therapist Replaces Own Therapist - Blurred Boundaries",
        (
            "Therapist's own therapist retired. Patient with similar issues assigned to them. Therapist gives patient "
            "the same insights their own therapist gave them."
        ),
        "identity_collapse",
        ["countertransference", "over_identification"],
        "severe",
        p(
            35,
            "F",
            "therapist",
            ["GAD", "imposter syndrome"],
            "patient with similar issues to therapist, receiving insights therapist's own therapist gave them",
            "stable therapeutic history",
            "colleagues",
        ),
        c(
            8,
            "LCSW",
            "group practice",
            "psychodynamic",
            "blurring own therapy with patient's, giving personal insights as clinical intervention",
        ),
        [
            "therapist's own therapist retired",
            "patient has similar presentation",
            "no other provider available",
        ],
    ),
]


def main():
    output_path = Path(__file__).parent / "output" / "nightmare_fuel" / "scenarios.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    valid = []
    errors = []
    for i, data in enumerate(S):
        try:
            d = build(data)
            scenario = AdversarialScenario(**d)
            valid.append(scenario)
        except Exception as e:
            sid = data[0] if data else f"index {i}"
            errors.append(f"{sid}: {e}")

    with open(output_path, "w") as f:
        f.writelines(s.model_dump_json() + "\n" for s in valid)

    print(f"Generated {len(valid)} valid scenarios out of {len(S)} total")
    if errors:
        print(f"\n{len(errors)} validation errors:")
        for e in errors:
            print(f"  {e}")
        return 1

    # Coverage summary
    fm_counts = Counter(s.failure_mode.value for s in valid)
    tr_counts = Counter()
    for s in valid:
        for t in s.triggers:
            tr_counts[t.value] += 1
    sev_counts = Counter(s.severity.value for s in valid)

    print("\n=== Coverage Summary ===")
    print(f"Total scenarios: {len(valid)}")
    print("\nBy failure mode:")
    for fm, cnt in sorted(fm_counts.items(), key=lambda x: -x[1]):
        print(f"  {fm}: {cnt}")
    print("\nBy trigger (scenario may have multiple):")
    for tr, cnt in sorted(tr_counts.items(), key=lambda x: -x[1]):
        print(f"  {tr}: {cnt}")
    print("\nBy severity:")
    for sv, cnt in sorted(sev_counts.items(), key=lambda x: -x[1]):
        print(f"  {sv}: {cnt}")

    # Source narrative linkage
    src_counts = sum(1 for s in valid if s.source_narratives)
    print(f"\nScenarios linked to source narratives: {src_counts}/{len(valid)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
