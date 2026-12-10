#!/usr/bin/env python3
"""Dispatch Linear backlog actions from gap-conversion payloads."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _format_payload(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False)


@dataclass(frozen=True)
class LinearDispatcherConfig:
    """Configuration for Linear GraphQL dispatch and retries."""

    linear_api_url: str = "https://api.linear.app/graphql"
    linear_api_key_env: str = "LINEAR_API_KEY"
    linear_team_key: str | None = None
    linear_team_id_env: str = "LINEAR_TEAM_ID"
    linear_project_id_env: str = "LINEAR_PROJECT_ID"
    linear_parent_issue_id_env: str = "LINEAR_PARENT_ISSUE_ID"
    request_timeout: int = 12
    max_retries: int = 3


@dataclass(frozen=True)
class _ActionDispatchState:
    action: dict[str, Any]
    issue_state: dict[str, str]
    record: dict[str, Any]
    result: dict[str, Any]


class LinearBacklogDispatcher:
    """Write actionable Linear artifacts and optionally submit them via GraphQL."""

    def __init__(
        self,
        *,
        queue_path: str = "monitoring/linear_backlog_artifacts/pending_actions.jsonl",
        issue_state_path: str | None = None,
        config: LinearDispatcherConfig | None = None,
    ):
        cfg = config or LinearDispatcherConfig()
        self.queue_path = Path(queue_path)
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        self.linear_api_url = cfg.linear_api_url
        self.linear_api_key = os.getenv(cfg.linear_api_key_env, "").strip()
        self.linear_team_key = cfg.linear_team_key or os.getenv("LINEAR_TEAM_KEY", "").strip()
        self.linear_team_id = os.getenv(cfg.linear_team_id_env, "").strip()
        self.linear_project_id = os.getenv(cfg.linear_project_id_env, "").strip()
        self.linear_parent_issue_id = os.getenv(cfg.linear_parent_issue_id_env, "").strip()
        self.request_timeout = cfg.request_timeout
        self.max_retries = max(1, cfg.max_retries)
        self.state_path = (
            Path(issue_state_path) if issue_state_path else self.queue_path.parent / "linear_backlog_issue_state.json"
        )
        self._cached_team_id = None
        # Circuit breaker settings
        self.failure_threshold = 5
        self.recovery_timeout = 30  # seconds
        self.failure_count = 0
        self.state = "closed"  # closed, open, half-open
        self.last_failure_time = None

    def _load_issue_state(self) -> dict[str, str]:
        if not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError, OSError:
            return {}

    def _save_issue_state(self, state: dict[str, str]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(state, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @property
    def has_linear_credentials(self) -> bool:
        return bool(self.linear_api_key)

    def _post_graphql(self, payload: dict[str, Any]) -> dict[str, Any]:
        request_data = _format_payload(payload).encode("utf-8")
        req = urllib.request.Request(
            self.linear_api_url,
            data=request_data,
            headers={
                "Authorization": f"Bearer {self.linear_api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        last_error: urllib.error.URLError | None = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(req, timeout=self.request_timeout) as response:
                    raw = response.read().decode("utf-8")
                    return json.loads(raw)
            except urllib.error.URLError as exc:
                last_error = exc
                if attempt + 1 >= self.max_retries:
                    raise
                time.sleep(min(2**attempt, 4))
        if last_error is not None:
            raise last_error
        raise RuntimeError("GraphQL request failed without exception")

    def _append_queue_record(self, record: dict[str, Any]) -> str:
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        with self.queue_path.open("a", encoding="utf-8") as queue_file:
            queue_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return str(self.queue_path)

    def _fetch_team_id(self) -> str | None:
        if self._cached_team_id is not None:
            return self._cached_team_id
        if not self.linear_team_key:
            return None
        query = {
            "query": """
                query GetTeamByKey {
                    teams {
                        nodes {
                            id
                            key
                        }
                    }
                }
            """
        }
        payload = {"query": query["query"]}
        response = self._post_graphql(payload)
        teams = response.get("data", {}).get("teams", {}).get("nodes", [])
        for team in teams:
            if team.get("key") == self.linear_team_key:
                self._cached_team_id = team.get("id")
                return self._cached_team_id
        return None

    def _build_linear_issue_input(self, action: dict[str, Any]) -> dict[str, Any]:
        issue_input: dict[str, Any] = {
            "title": action.get("title", "Untitled backlog action"),
            "description": action.get("description", ""),
        }

        team_id = self.linear_team_id or self._fetch_team_id()
        if team_id:
            issue_input["teamId"] = team_id

        if self.linear_project_id:
            issue_input["projectId"] = self.linear_project_id

        if self.linear_parent_issue_id:
            issue_input["parentId"] = self.linear_parent_issue_id

        if action.get("priority"):
            issue_input["priority"] = action["priority"]

        return issue_input

    def _build_linear_issue_update_input(self, action: dict[str, Any], issue_id: str) -> dict[str, Any]:
        update_input: dict[str, Any] = {
            "id": issue_id,
            "title": action.get("title", "Untitled backlog action"),
            "description": action.get("description", ""),
        }
        if action.get("priority"):
            update_input["priority"] = action["priority"]
        return update_input

    def _mutation_create(self, action: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return (
            """
            mutation($input: IssueCreateInput!) {
              issueCreate(input: $input) {
                success
                issue {
                  id
                  title
                }
              }
            }
            """,
            {"input": self._build_linear_issue_input(action)},
        )

    def _mutation_update(self, action: dict[str, Any], issue_id: str) -> tuple[str, dict[str, Any]]:
        return (
            """
            mutation($input: IssueUpdateInput!) {
              issueUpdate(input: $input) {
                success
                issue {
                  id
                  title
                }
              }
            }
            """,
            {"input": self._build_linear_issue_update_input(action, issue_id)},
        )

    def _extract_issue(self, response: dict[str, Any], action: str) -> dict[str, Any] | None:
        payload = response.get("data", {})
        container = payload.get(f"issue{action}", {})
        if container.get("success") and container.get("issue"):
            return container["issue"]
        return None

    def _handle_api_failure(self, action: dict[str, Any], record: dict[str, Any]) -> None:
        error = action.get("error") or action.get("errors") or "Create/update call unsuccessful"
        record["status"] = "failed"
        record["error"] = error

    @staticmethod
    def _is_stale_issue_error(error: str | None) -> bool:
        if not error:
            return False
        normalized = error.lower()
        return "not found" in normalized or "does not exist" in normalized or "cannot find" in normalized

    def _dispatch_update(self, action: dict[str, Any], issue_id: str) -> tuple[str, dict[str, Any] | None, str | None]:
        mutation, variables = self._mutation_update(action, issue_id)
        mutation_payload = {
            "query": mutation,
            "variables": variables,
        }
        response = self._post_graphql(mutation_payload)
        issue = self._extract_issue(response, "Update")
        error = response.get("errors") if isinstance(response, dict) else None
        return (
            "updated" if issue else "failed",
            issue,
            str(error) if error else None,
        )

    def _dispatch_create(self, action: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
        mutation, variables = self._mutation_create(action)
        mutation_payload = {
            "query": mutation,
            "variables": variables,
        }
        response = self._post_graphql(mutation_payload)
        issue = self._extract_issue(response, "Create")
        error = response.get("errors") if isinstance(response, dict) else None
        return (
            "created" if issue else "failed",
            issue,
            str(error) if error else None,
        )

    def _resolve_dispatch_status(
        self,
        action: dict[str, Any],
        issue_state: dict[str, str],
    ) -> tuple[str, dict[str, Any] | None, str | None]:
        existing_issue_id = issue_state.get(action.get("change_id") or "")
        if existing_issue_id:
            status, issue, error = self._dispatch_update(action, existing_issue_id)
            if status == "failed" and self._is_stale_issue_error(error):
                issue_state.pop(action.get("change_id") or "", None)
                return self._dispatch_create(action)
            return status, issue, error
        return self._dispatch_create(action)

    def _is_circuit_open(self) -> bool:
        if self.state != "open":
            return False
        if (
            self.last_failure_time
            and (datetime.now(UTC) - self.last_failure_time).total_seconds() > self.recovery_timeout
        ):
            self.state = "half-open"
            return False
        return True

    @staticmethod
    def _new_action_record(
        index: int, action: dict[str, Any], status: str = "queued", error: str | None = None
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "action_index": index,
            "change_id": action.get("change_id"),
            "title": action.get("title"),
            "status": status,
            "queued_at": datetime.now(UTC).isoformat(),
        }
        if status == "queued" or error is not None:
            record["error"] = error
        return record

    def _record_success_status(
        self,
        status: str,
        issue: dict[str, Any] | None,
        ctx: _ActionDispatchState,
    ) -> None:
        ctx.record["status"] = status
        ctx.record["linear_issue"] = issue or {}
        ctx.result[status] += 1
        if issue is None:
            self._handle_api_failure({"error": f"Issue is None despite {status} status"}, ctx.record)
            self._append_queue_record({**ctx.record, "payload": ctx.action})
            ctx.result["failed"] += 1
            return
        if ctx.action.get("change_id"):
            fallback_id = ctx.issue_state.get(ctx.action["change_id"]) if status == "updated" else ""
            ctx.issue_state[ctx.action["change_id"]] = issue.get("id", fallback_id)
        self.failure_count = 0
        self.state = "closed"

    def _process_action(
        self,
        index: int,
        action: dict[str, Any],
        issue_state: dict[str, str],
        result: dict[str, Any],
    ) -> dict[str, Any]:
        if self._is_circuit_open():
            record = self._new_action_record(index, action, status="failed", error="Circuit breaker is open")
            self._append_queue_record({**record, "payload": action})
            result["failed"] += 1
            return record

        record = self._new_action_record(index, action)
        if not self.has_linear_credentials:
            self._append_queue_record({**record, "payload": action})
            result["queued"] += 1
            return record

        try:
            status, issue, error = self._resolve_dispatch_status(action, issue_state)
            if status in {"updated", "created"}:
                self._record_success_status(
                    status,
                    issue,
                    _ActionDispatchState(action=action, issue_state=issue_state, record=record, result=result),
                )
            else:
                self._handle_api_failure({"error": error, "errors": error}, record)
                self._append_queue_record({**record, "payload": action})
                result["failed"] += 1
        except (urllib.error.URLError, OSError, ValueError, TypeError, KeyError) as exc:
            record["status"] = "failed"
            record["error"] = str(exc)
            self._append_queue_record({**record, "payload": action})
            result["failed"] += 1
            self.failure_count += 1
            self.last_failure_time = datetime.now(UTC)
            if self.failure_count >= self.failure_threshold:
                self.state = "open"
        return record

    def dispatch_backlog_actions(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Persist Linear-ready actions to queue and create issues when credentials exist."""
        actions = payload.get("actions", []) if isinstance(payload, dict) else []
        if not isinstance(actions, list):
            actions = []

        result = {
            "dispatched_at": datetime.now(UTC).isoformat(),
            "attempted": len(actions),
            "created": 0,
            "queued": 0,
            "failed": 0,
            "updated": 0,
            "mode": "create" if self.has_linear_credentials else "queue_only",
            "queue_file": str(self.queue_path),
            "state_file": str(self.state_path),
            "items": [],
        }

        issue_state = self._load_issue_state()
        for index, action in enumerate(actions):
            result["items"].append(self._process_action(index, action, issue_state, result))
        self._save_issue_state(issue_state)

        return result


__all__ = ["LinearBacklogDispatcher", "LinearDispatcherConfig"]
