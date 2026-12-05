"""File-backed opaque bearer tokens for the local teaching service."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hmac import compare_digest
from pathlib import Path

from submission_analyzer.core.models import Submission


@dataclass(frozen=True, slots=True)
class Principal:
    role: str
    identifier: str
    assignments: frozenset[str]

    @property
    def key(self) -> str:
        return f"{self.role}:{self.identifier}"

    def can_access(self, submission: Submission) -> bool:
        if self.role == "student":
            return submission.student_id == self.identifier
        return submission.assignment_id in self.assignments


class LocalAuth:
    def __init__(self, path: Path) -> None:
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(records, dict) or not records:
                raise ValueError
            self._principals = {}
            for token, data in records.items():
                role, identifier, assignments = data["role"], data["id"], data.get("assignment_ids", [])
                if (
                    not token or not token.isascii() or any(c.isspace() for c in token)
                    or role not in ("student", "teacher") or not isinstance(identifier, str) or not identifier.strip()
                    or not isinstance(assignments, list)
                    or not all(isinstance(item, str) and item.strip() for item in assignments)
                ):
                    raise ValueError
                self._principals[token] = Principal(role, identifier, frozenset(assignments))
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            raise ValueError("invalid local authentication configuration") from None

    def authenticate(self, authorization: str) -> Principal | None:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token or not token.isascii():
            return None
        return next((principal for value, principal in self._principals.items() if compare_digest(value, token)), None)
