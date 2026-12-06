"""Human decisions recorded separately from automated analysis reports."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class DecisionOutcome(StrEnum):
    NO_ISSUE = "no_issue"
    NEEDS_CLARIFICATION = "needs_clarification"
    POLICY_VIOLATION = "policy_violation"


@dataclass(frozen=True, slots=True)
class TeacherDecision:
    decision_id: str
    report_id: str
    teacher_id: str
    outcome: DecisionOutcome
    rationale: str
    created_at: datetime

    def __post_init__(self) -> None:
        if self.outcome is DecisionOutcome.POLICY_VIOLATION and not self.rationale.strip():
            raise ValueError("policy_violation requires a nonempty rationale")
