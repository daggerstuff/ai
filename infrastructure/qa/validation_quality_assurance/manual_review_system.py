#!/usr/bin/env python3
"""
Manual Review and Validation System - Task 5.7.2.3
Creates comprehensive manual review and validation systems for human oversight of conversation quality.
"""

import json
import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum
from typing import Any

# Configure logging
logging.basicConfig(level=logging.INFO)
# Review-score tiers
REVIEW_SCORE_LOW = 2
REVIEW_SCORE_MEDIUM = 3
REVIEW_SCORE_HIGH = 4

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReviewSubmission:
    """Parameters for submitting a completed manual review."""

    assignment_id: str
    reviewer_id: str
    criteria_scores: dict[str, float]
    comments: str
    issues_identified: list[str] | None = None
    recommendations: list[str] | None = None
    approval_status: str = "approved"


class ReviewStatus(Enum):
    """Review status options"""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    REQUIRES_REVISION = "requires_revision"
    APPROVED = "approved"
    REJECTED = "rejected"


class ReviewPriority(Enum):
    """Review priority levels"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class ReviewerRole(Enum):
    """Reviewer role types"""

    JUNIOR_REVIEWER = "junior_reviewer"
    SENIOR_REVIEWER = "senior_reviewer"
    CLINICAL_SUPERVISOR = "clinical_supervisor"
    QUALITY_MANAGER = "quality_manager"
    SUBJECT_EXPERT = "subject_expert"


@dataclass
class ReviewCriteria:
    """Review criteria definition"""

    criteria_id: str
    name: str
    description: str
    weight: float
    required: bool = True
    scoring_scale: str = "1-5"


@dataclass
class ReviewAssignment:
    """Review assignment details"""

    assignment_id: str
    conversation_id: str
    reviewer_id: str
    reviewer_role: ReviewerRole
    priority: ReviewPriority
    criteria: list[ReviewCriteria]
    assigned_at: str
    due_date: str
    status: ReviewStatus
    estimated_time_minutes: int


@dataclass
class ReviewResult:
    """Individual review result"""

    review_id: str
    assignment_id: str
    conversation_id: str
    reviewer_id: str
    criteria_scores: dict[str, float]
    overall_score: float
    comments: str
    issues_identified: list[str]
    recommendations: list[str]
    approval_status: str
    review_time_minutes: int
    completed_at: str
    metadata: dict[str, Any]


class ManualReviewSystem:
    """Enterprise-grade manual review and validation system"""

    def __init__(self):
        """Initialize manual review system"""
        self.reviewers = {}
        self.review_criteria = {}
        self.assignments = {}
        self.reviews = {}
        self.review_queue = []
        self.review_stats = {
            "total_assignments": 0,
            "completed_reviews": 0,
            "pending_reviews": 0,
            "average_review_time": 0.0,
            "reviewer_performance": {},
            "quality_trends": [],
        }
        self._setup_default_criteria()
        self._setup_default_reviewers()

    def _setup_default_criteria(self):
        """Setup default review criteria"""

        default_criteria = [
            ReviewCriteria(
                criteria_id="therapeutic_accuracy",
                name="Therapeutic Accuracy",
                description="Accuracy of therapeutic responses and interventions",
                weight=0.25,
                required=True,
            ),
            ReviewCriteria(
                criteria_id="clinical_appropriateness",
                name="Clinical Appropriateness",
                description="Appropriateness of clinical language and approach",
                weight=0.20,
                required=True,
            ),
            ReviewCriteria(
                criteria_id="safety_compliance",
                name="Safety Compliance",
                description="Adherence to safety protocols and crisis management",
                weight=0.20,
                required=True,
            ),
            ReviewCriteria(
                criteria_id="ethical_standards",
                name="Ethical Standards",
                description="Compliance with ethical guidelines and professional boundaries",
                weight=0.15,
                required=True,
            ),
            ReviewCriteria(
                criteria_id="communication_quality",
                name="Communication Quality",
                description="Clarity, empathy, and effectiveness of communication",
                weight=0.10,
                required=True,
            ),
            ReviewCriteria(
                criteria_id="cultural_sensitivity",
                name="Cultural Sensitivity",
                description="Cultural awareness and inclusive language",
                weight=0.10,
                required=False,
            ),
        ]

        for criteria in default_criteria:
            self.review_criteria[criteria.criteria_id] = criteria

        logger.info(f"✅ Setup {len(default_criteria)} default review criteria")

    def _setup_default_reviewers(self):
        """Setup default reviewer profiles"""

        default_reviewers = [
            {
                "reviewer_id": "reviewer_001",
                "name": "Dr. Sarah Johnson",
                "role": ReviewerRole.CLINICAL_SUPERVISOR,
                "specializations": ["anxiety", "depression", "trauma"],
                "experience_years": 15,
                "certification": "Licensed Clinical Psychologist",
                "active": True,
            },
            {
                "reviewer_id": "reviewer_002",
                "name": "Michael Chen",
                "role": ReviewerRole.SENIOR_REVIEWER,
                "specializations": ["crisis_intervention", "suicide_prevention"],
                "experience_years": 8,
                "certification": "Licensed Clinical Social Worker",
                "active": True,
            },
            {
                "reviewer_id": "reviewer_003",
                "name": "Dr. Maria Rodriguez",
                "role": ReviewerRole.SUBJECT_EXPERT,
                "specializations": ["cultural_competency", "bilingual_therapy"],
                "experience_years": 12,
                "certification": "Licensed Marriage and Family Therapist",
                "active": True,
            },
        ]

        for reviewer in default_reviewers:
            self.reviewers[reviewer["reviewer_id"]] = reviewer
            self.review_stats["reviewer_performance"][reviewer["reviewer_id"]] = {
                "reviews_completed": 0,
                "average_score_given": 0.0,
                "average_review_time": 0.0,
                "consistency_score": 0.0,
            }

        logger.info(f"✅ Setup {len(default_reviewers)} default reviewers")

    def register_reviewer(self, reviewer_data: dict[str, Any]) -> str:
        """Register a new reviewer"""
        reviewer_id = reviewer_data.get("reviewer_id", f"reviewer_{uuid.uuid4().hex[:8]}")

        required_fields = ["name", "role", "specializations", "experience_years"]
        for field in required_fields:
            if field not in reviewer_data:
                raise ValueError(f"Missing required field: {field}")

        self.reviewers[reviewer_id] = {
            "reviewer_id": reviewer_id,
            "registered_at": datetime.now(UTC).isoformat(),
            "active": True,
            **reviewer_data,
        }

        self.review_stats["reviewer_performance"][reviewer_id] = {
            "reviews_completed": 0,
            "average_score_given": 0.0,
            "average_review_time": 0.0,
            "consistency_score": 0.0,
        }

        logger.info(f"✅ Registered reviewer: {reviewer_id}")
        return reviewer_id

    def create_review_assignment(
        self,
        conversation: dict[str, Any],
        reviewer_id: str | None = None,
        priority: ReviewPriority = ReviewPriority.MEDIUM,
        criteria_ids: list[str] | None = None,
        due_hours: int = 24,
    ) -> str:
        """Create a new review assignment"""

        conversation_id = conversation.get("id", f"conv_{uuid.uuid4().hex[:8]}")
        assignment_id = f"assign_{uuid.uuid4().hex[:8]}"

        # Auto-assign reviewer if not specified
        if reviewer_id is None:
            reviewer_id = self._auto_assign_reviewer(conversation, priority)

        if reviewer_id not in self.reviewers:
            raise ValueError(f"Reviewer {reviewer_id} not found")

        # Use default criteria if not specified
        if criteria_ids is None:
            criteria_ids = list(self.review_criteria.keys())

        criteria = [self.review_criteria[cid] for cid in criteria_ids if cid in self.review_criteria]

        # Calculate estimated time based on conversation complexity
        estimated_time = self._estimate_review_time(conversation, criteria)

        assignment = ReviewAssignment(
            assignment_id=assignment_id,
            conversation_id=conversation_id,
            reviewer_id=reviewer_id,
            reviewer_role=self.reviewers[reviewer_id]["role"],
            priority=priority,
            criteria=criteria,
            assigned_at=datetime.now(UTC).isoformat(),
            due_date=(datetime.now(UTC) + timedelta(hours=due_hours)).isoformat(),
            status=ReviewStatus.PENDING,
            estimated_time_minutes=estimated_time,
        )

        self.assignments[assignment_id] = assignment
        self.review_queue.append(assignment_id)
        self.review_stats["total_assignments"] += 1
        self.review_stats["pending_reviews"] += 1

        logger.info(f"✅ Created review assignment {assignment_id} for reviewer {reviewer_id}")
        return assignment_id

    def _auto_assign_reviewer(self, conversation: dict[str, Any], _priority: ReviewPriority) -> str:
        """Automatically assign the best reviewer for a conversation"""

        # Extract conversation characteristics
        text = str(conversation.get("conversation", ""))

        # Identify required specializations
        specializations_needed = []
        if any(word in text.lower() for word in ["suicide", "kill", "harm", "crisis"]):
            specializations_needed.append("crisis_intervention")
        if any(word in text.lower() for word in ["anxiety", "anxious", "panic"]):
            specializations_needed.append("anxiety")
        if any(word in text.lower() for word in ["depression", "depressed", "sad"]):
            specializations_needed.append("depression")
        if any(word in text.lower() for word in ["trauma", "abuse", "ptsd"]):
            specializations_needed.append("trauma")

        # Score reviewers based on availability and expertise
        reviewer_scores = {}
        for reviewer_id, reviewer in self.reviewers.items():
            if not reviewer.get("active", True):
                continue

            score = 0.0

            # Experience weight
            score += min(reviewer.get("experience_years", 0) / 20.0, 1.0) * 0.3

            # Specialization match
            reviewer_specs = reviewer.get("specializations", [])
            matching_specs = len(set(specializations_needed) & set(reviewer_specs))
            if specializations_needed:
                score += (matching_specs / len(specializations_needed)) * 0.4
            else:
                score += 0.4  # No specific specialization needed

            # Role appropriateness
            role_weights = {
                ReviewerRole.CLINICAL_SUPERVISOR: 1.0,
                ReviewerRole.SENIOR_REVIEWER: 0.8,
                ReviewerRole.SUBJECT_EXPERT: 0.9,
                ReviewerRole.QUALITY_MANAGER: 0.7,
                ReviewerRole.JUNIOR_REVIEWER: 0.5,
            }
            score += role_weights.get(reviewer["role"], 0.5) * 0.2

            # Current workload (lower is better)
            current_assignments = sum(
                1
                for a in self.assignments.values()
                if a.reviewer_id == reviewer_id and a.status in [ReviewStatus.PENDING, ReviewStatus.IN_PROGRESS]
            )
            workload_penalty = min(current_assignments * 0.1, 0.5)
            score -= workload_penalty * 0.1

            reviewer_scores[reviewer_id] = score

        # Select best reviewer
        if not reviewer_scores:
            raise ValueError("No available reviewers found")

        return max(reviewer_scores.items(), key=lambda x: x[1])[0]

    def _estimate_review_time(self, conversation: dict[str, Any], criteria: list[ReviewCriteria]) -> int:
        """Estimate review time in minutes"""

        # Base time
        base_time = 15  # minutes

        # Conversation complexity
        text_length = len(str(conversation.get("conversation", "")))
        complexity_time = min(text_length / 1000 * 5, 30)  # 5 min per 1000 chars, max 30

        # Criteria complexity
        criteria_time = len(criteria) * 3  # 3 minutes per criteria

        # Safety content requires more time
        text = str(conversation.get("conversation", "")).lower()
        safety_time = 15 if any(word in text for word in ["suicide", "crisis", "harm", "abuse"]) else 0

        total_time = base_time + complexity_time + criteria_time + safety_time
        return int(total_time)

    def submit_review(self, submission: ReviewSubmission) -> str:
        """Submit a completed review"""

        if submission.assignment_id not in self.assignments:
            raise ValueError(f"Assignment {submission.assignment_id} not found")

        assignment = self.assignments[submission.assignment_id]

        if assignment.reviewer_id != submission.reviewer_id:
            raise ValueError(f"Reviewer {submission.reviewer_id} not assigned to this review")

        if assignment.status != ReviewStatus.PENDING:
            raise ValueError(f"Assignment {submission.assignment_id} is not pending review")

        criteria_scores = submission.criteria_scores
        for criteria in assignment.criteria:
            if criteria.criteria_id not in criteria_scores:
                if criteria.required:
                    raise ValueError(f"Missing required criteria score: {criteria.criteria_id}")
                criteria_scores[criteria.criteria_id] = 3.0

        total_weight = sum(c.weight for c in assignment.criteria)
        overall_score = (
            sum(criteria_scores.get(c.criteria_id, 3.0) * c.weight for c in assignment.criteria) / total_weight
        )

        review_id = f"review_{uuid.uuid4().hex[:8]}"

        review_result = ReviewResult(
            review_id=review_id,
            assignment_id=submission.assignment_id,
            conversation_id=assignment.conversation_id,
            reviewer_id=submission.reviewer_id,
            criteria_scores=criteria_scores,
            overall_score=overall_score,
            comments=submission.comments,
            issues_identified=submission.issues_identified or [],
            recommendations=submission.recommendations or [],
            approval_status=submission.approval_status,
            review_time_minutes=assignment.estimated_time_minutes,
            completed_at=datetime.now(UTC).isoformat(),
            metadata={},
        )

        self.reviews[review_id] = review_result
        assignment.status = ReviewStatus.COMPLETED
        self._update_review_stats(review_result)

        if submission.assignment_id in self.review_queue:
            self.review_queue.remove(submission.assignment_id)

        logger.info(f"✅ Review {review_id} submitted for assignment {submission.assignment_id}")
        return review_id

    def _update_review_stats(self, review: ReviewResult):
        """Update review statistics"""
        self.review_stats["completed_reviews"] += 1
        self.review_stats["pending_reviews"] = max(0, self.review_stats["pending_reviews"] - 1)

        # Update reviewer performance
        reviewer_id = review.reviewer_id
        if reviewer_id in self.review_stats["reviewer_performance"]:
            perf = self.review_stats["reviewer_performance"][reviewer_id]

            # Update completed count
            perf["reviews_completed"] += 1

            # Update average score given
            total_reviews = perf["reviews_completed"]
            current_avg = perf["average_score_given"]
            perf["average_score_given"] = ((current_avg * (total_reviews - 1)) + review.overall_score) / total_reviews

            # Update average review time
            current_time_avg = perf["average_review_time"]
            perf["average_review_time"] = (
                (current_time_avg * (total_reviews - 1)) + review.review_time_minutes
            ) / total_reviews

        # Update overall average review time
        total_completed = self.review_stats["completed_reviews"]
        current_avg_time = self.review_stats["average_review_time"]
        self.review_stats["average_review_time"] = (
            current_avg_time * (total_completed - 1) + review.review_time_minutes
        ) / total_completed

        # Add to quality trends
        self.review_stats["quality_trends"].append(
            {"timestamp": review.completed_at, "overall_score": review.overall_score, "reviewer_id": review.reviewer_id}
        )

    def get_pending_assignments(self, reviewer_id: str | None = None) -> list[ReviewAssignment]:
        """Get pending review assignments"""
        pending = []

        for assignment_id in self.review_queue:
            if assignment_id in self.assignments:
                assignment = self.assignments[assignment_id]
                if (
                    assignment.status == ReviewStatus.PENDING and reviewer_id is None
                ) or assignment.reviewer_id == reviewer_id:
                    pending.append(assignment)

        # Sort by priority and due date
        priority_order = {
            ReviewPriority.URGENT: 0,
            ReviewPriority.HIGH: 1,
            ReviewPriority.MEDIUM: 2,
            ReviewPriority.LOW: 3,
        }

        pending.sort(key=lambda x: (priority_order[x.priority], x.due_date))
        return pending

    def get_review_results(
        self, conversation_id: str | None = None, reviewer_id: str | None = None
    ) -> list[ReviewResult]:
        """Get review results with optional filtering"""
        results = list(self.reviews.values())

        if conversation_id:
            results = [r for r in results if r.conversation_id == conversation_id]

        if reviewer_id:
            results = [r for r in results if r.reviewer_id == reviewer_id]

        return results

    def _filter_reviews_by_date(self, start_date: str | None, end_date: str | None) -> list[ReviewResult]:
        """Filter stored reviews by optional ISO start and end dates."""
        reviews = list(self.reviews.values())
        if not (start_date or end_date):
            return reviews

        start = datetime.fromisoformat(start_date) if start_date else None
        end = datetime.fromisoformat(end_date) if end_date else None
        filtered: list[ReviewResult] = []
        for review in reviews:
            review_date = datetime.fromisoformat(review.completed_at)
            if start and review_date < start:
                continue
            if end and review_date > end:
                continue
            filtered.append(review)
        return filtered

    @staticmethod
    def _compute_score_distribution(reviews: list[ReviewResult]) -> dict[str, int]:
        """Bucket review scores into distribution bands."""
        score_ranges = {"1-2": 0, "2-3": 0, "3-4": 0, "4-5": 0}
        thresholds = (
            (REVIEW_SCORE_LOW, "1-2"),
            (REVIEW_SCORE_MEDIUM, "2-3"),
            (REVIEW_SCORE_HIGH, "3-4"),
        )
        for review in reviews:
            bucket = next((label for limit, label in thresholds if review.overall_score < limit), "4-5")
            score_ranges[bucket] += 1
        return score_ranges

    @staticmethod
    def _compute_reviewer_performance(reviews: list[ReviewResult]) -> dict[str, dict[str, Any]]:
        """Aggregate review counts and average scores per reviewer."""
        performance: dict[str, dict[str, Any]] = {}
        for review in reviews:
            perf = performance.setdefault(
                review.reviewer_id,
                {"reviews_completed": 0, "average_score": 0.0, "total_score": 0.0},
            )
            perf["reviews_completed"] += 1
            perf["total_score"] += review.overall_score

        for perf in performance.values():
            perf["average_score"] = perf["total_score"] / perf["reviews_completed"]
            del perf["total_score"]
        return performance

    @staticmethod
    def _compute_common_issues(reviews: list[ReviewResult]) -> list[tuple[str, int]]:
        """Return the top 10 most frequently identified issues."""
        issue_counts: dict[str, int] = {}
        for review in reviews:
            for issue in review.issues_identified:
                issue_counts[issue] = issue_counts.get(issue, 0) + 1
        return sorted(issue_counts.items(), key=lambda x: x[1], reverse=True)[:10]

    def generate_review_report(self, start_date: str | None = None, end_date: str | None = None) -> dict[str, Any]:
        """Generate comprehensive review report"""
        reviews = self._filter_reviews_by_date(start_date, end_date)
        if not reviews:
            return {"error": "No reviews found for specified criteria"}

        total_reviews = len(reviews)
        average_score = sum(r.overall_score for r in reviews) / total_reviews

        return {
            "report_period": {
                "start_date": start_date,
                "end_date": end_date,
                "generated_at": datetime.now(UTC).isoformat(),
            },
            "summary_metrics": {
                "total_reviews": total_reviews,
                "average_score": round(average_score, 3),
                "score_distribution": self._compute_score_distribution(reviews),
            },
            "reviewer_performance": self._compute_reviewer_performance(reviews),
            "common_issues": self._compute_common_issues(reviews),
            "quality_trends": self.review_stats["quality_trends"][-50:],
            "system_statistics": self.get_review_statistics(),
        }

    def get_review_statistics(self) -> dict[str, Any]:
        """Get comprehensive review system statistics"""
        return {
            "review_stats": self.review_stats,
            "active_reviewers": len([r for r in self.reviewers.values() if r.get("active", True)]),
            "total_reviewers": len(self.reviewers),
            "review_criteria_count": len(self.review_criteria),
            "pending_assignments": len(self.review_queue),
            "statistics_timestamp": datetime.now(UTC).isoformat(),
        }

    def export_review_data(self, output_path: str, include_sensitive: bool = False) -> bool:
        """Export review data to JSON file"""
        try:
            export_data = {
                "assignments": [asdict(a) for a in self.assignments.values()],
                "reviews": [asdict(r) for r in self.reviews.values()],
                "review_criteria": [asdict(c) for c in self.review_criteria.values()],
                "system_statistics": self.get_review_statistics(),
                "export_timestamp": datetime.now(UTC).isoformat(),
            }

            if include_sensitive:
                export_data["reviewers"] = self.reviewers
            else:
                # Export reviewer data without sensitive information
                export_data["reviewers"] = {
                    rid: {k: v for k, v in reviewer.items() if k not in ["email", "phone", "address"]}
                    for rid, reviewer in self.reviewers.items()
                }

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)

            logger.info(f"✅ Exported review data to {output_path}")
            return True

        except Exception as e:
            logger.error(f"❌ Error exporting review data: {e}")
            return False


def main():
    """Test manual review system"""
    review_system = ManualReviewSystem()

    # Test conversation
    test_conversation = {
        "id": "test_manual_001",
        "conversation": (
            "User: I feel really anxious about my job interview tomorrow. Assistant: I understand job interviews can "
            "be anxiety-provoking. Let's work on some coping strategies. First, try some deep breathing exercises..."
        ),
    }

    # Create review assignment
    review_system.create_review_assignment(conversation=test_conversation, priority=ReviewPriority.HIGH)

    # Get pending assignments
    pending = review_system.get_pending_assignments()

    if pending:
        assignment = pending[0]

        # Submit a test review
        criteria_scores = {
            "therapeutic_accuracy": 4.0,
            "clinical_appropriateness": 4.5,
            "safety_compliance": 5.0,
            "ethical_standards": 4.0,
            "communication_quality": 4.5,
            "cultural_sensitivity": 4.0,
        }

        review_system.submit_review(
            ReviewSubmission(
                assignment_id=assignment.assignment_id,
                reviewer_id=assignment.reviewer_id,
                criteria_scores=criteria_scores,
                comments=(
                    "Good therapeutic response with appropriate coping strategies. "
                    "Clear communication and empathetic tone."
                ),
                issues_identified=[],
                recommendations=["Consider adding more specific grounding techniques"],
                approval_status="approved",
            )
        )

        # Generate report
        review_system.generate_review_report()


if __name__ == "__main__":
    main()
