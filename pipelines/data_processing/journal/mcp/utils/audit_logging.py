"""
Audit logging utilities for MCP Server.

This module provides audit logging functionality to track all security-relevant
events including tool executions, resource access, and authentication/authorization events.
"""

import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from ai.pipelines.data_processing.journal.mcp.config import LoggingConfig

# Get audit logger
audit_logger = logging.getLogger("mcp.audit")


class AuditEventType(Enum):
    """Types of audit events."""

    # Authentication events
    AUTH_SUCCESS = "auth_success"
    AUTH_FAILURE = "auth_failure"
    AUTH_LOGOUT = "auth_logout"

    # Authorization events
    AUTHORIZATION_GRANTED = "authorization_granted"
    AUTHORIZATION_DENIED = "authorization_denied"

    # Tool execution events
    TOOL_EXECUTION_START = "tool_execution_start"
    TOOL_EXECUTION_SUCCESS = "tool_execution_success"
    TOOL_EXECUTION_FAILURE = "tool_execution_failure"

    # Resource access events
    RESOURCE_ACCESS = "resource_access"
    RESOURCE_ACCESS_DENIED = "resource_access_denied"

    # Rate limiting events
    RATE_LIMIT_EXCEEDED = "rate_limit_exceeded"

    # Security events
    SECURITY_VIOLATION = "security_violation"
    INPUT_SANITIZATION = "input_sanitization"


@dataclass
class AuditUser:
    """User context for audit log entries."""

    user_id: str = "unknown"
    role: str = "unknown"


@dataclass
class AuditContext:
    """Request/session context for audit log entries."""

    request_id: str | None = None
    session_id: str | None = None


@dataclass
class AuditEvent:
    """Represents an audit event."""

    event_type: AuditEventType
    timestamp: str
    user_id: str | None = None
    user_role: str | None = None
    resource: str | None = None  # Tool name, resource URI, etc.
    action: str | None = None  # execute, read, etc.
    success: bool = True
    error_message: str | None = None
    metadata: dict[str, Any] | None = None
    request_id: str | None = None
    session_id: str | None = None
    ip_address: str | None = None
    user_agent: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert audit event to dictionary."""
        result = asdict(self)
        result["event_type"] = self.event_type.value
        return result

    def to_json(self) -> str:
        """Convert audit event to JSON string."""
        return json.dumps(self.to_dict(), default=str)


class AuditLogger:
    """Audit logging handler."""

    def __init__(self, config: LoggingConfig) -> None:
        """
        Initialize audit logger.

        Args:
            config: Logging configuration
        """
        self.config = config
        self.enabled = config.enable_audit_logging
        self.logger = audit_logger

    def _log_event(self, event: AuditEvent) -> None:
        """
        Log audit event.

        Args:
            event: Audit event to log
        """
        if not self.enabled:
            return

        # Log as JSON for structured logging
        self.logger.info(event.to_json())

    def log_auth_success(
        self,
        user_id: str,
        user_role: str | None = None,
        metadata: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> None:
        """
        Log successful authentication.

        Args:
            user_id: User identifier
            user_role: User role
            metadata: Optional additional metadata
            request_id: Optional request ID
        """
        event = AuditEvent(
            event_type=AuditEventType.AUTH_SUCCESS,
            timestamp=datetime.now(UTC).isoformat(),
            user_id=user_id,
            user_role=user_role,
            success=True,
            metadata=metadata,
            request_id=request_id,
        )
        self._log_event(event)

    def log_auth_failure(
        self,
        reason: str,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> None:
        """
        Log failed authentication.

        Args:
            reason: Failure reason
            user_id: Optional user identifier (if known)
            metadata: Optional additional metadata
            request_id: Optional request ID
        """
        event = AuditEvent(
            event_type=AuditEventType.AUTH_FAILURE,
            timestamp=datetime.now(UTC).isoformat(),
            user_id=user_id,
            success=False,
            error_message=reason,
            metadata=metadata,
            request_id=request_id,
        )
        self._log_event(event)

    def log_authorization_granted(
        self,
        user_id: str,
        user_role: str,
        resource: str,
        action: str,
        request_id: str | None = None,
    ) -> None:
        """
        Log granted authorization.

        Args:
            user_id: User identifier
            user_role: User role
            resource: Resource identifier
            action: Action performed
            request_id: Optional request ID
        """
        event = AuditEvent(
            event_type=AuditEventType.AUTHORIZATION_GRANTED,
            timestamp=datetime.now(UTC).isoformat(),
            user_id=user_id,
            user_role=user_role,
            resource=resource,
            action=action,
            success=True,
            request_id=request_id,
        )
        self._log_event(event)

    def log_authorization_denied(
        self,
        user: AuditUser,
        resource: str,
        action: str,
        reason: str | None = None,
        context: AuditContext | None = None,
    ) -> None:
        """
        Log denied authorization.

        Args:
            user: Authenticated user metadata
            resource: Resource identifier
            action: Action attempted
            reason: Optional denial reason
            context: Optional request/session context
        """
        ctx = context or AuditContext()
        event = AuditEvent(
            event_type=AuditEventType.AUTHORIZATION_DENIED,
            timestamp=datetime.now(UTC).isoformat(),
            user_id=user.user_id,
            user_role=user.role,
            resource=resource,
            action=action,
            success=False,
            error_message=reason,
            request_id=ctx.request_id,
        )
        self._log_event(event)

    def log_tool_execution_start(
        self,
        user: AuditUser,
        tool_name: str,
        tool_params: dict[str, Any] | None = None,
        context: AuditContext | None = None,
    ) -> None:
        """
        Log tool execution start.

        Args:
            user: Authenticated user metadata
            tool_name: Tool name
            tool_params: Optional tool parameters (may be sanitized)
            context: Optional request/session context
        """
        ctx = context or AuditContext()
        event = AuditEvent(
            event_type=AuditEventType.TOOL_EXECUTION_START,
            timestamp=datetime.now(UTC).isoformat(),
            user_id=user.user_id,
            user_role=user.role,
            resource=tool_name,
            action="execute",
            success=True,
            metadata={"tool_params": tool_params} if tool_params else None,
            request_id=ctx.request_id,
            session_id=ctx.session_id,
        )
        self._log_event(event)

    def log_tool_execution_success(
        self,
        user: AuditUser,
        tool_name: str,
        execution_time_ms: float | None = None,
        context: AuditContext | None = None,
    ) -> None:
        """
        Log successful tool execution.

        Args:
            user: Authenticated user metadata
            tool_name: Tool name
            execution_time_ms: Optional execution time in milliseconds
            context: Optional request/session context
        """
        ctx = context or AuditContext()
        metadata = {}
        if execution_time_ms is not None:
            metadata["execution_time_ms"] = execution_time_ms

        event = AuditEvent(
            event_type=AuditEventType.TOOL_EXECUTION_SUCCESS,
            timestamp=datetime.now(UTC).isoformat(),
            user_id=user.user_id,
            user_role=user.role,
            resource=tool_name,
            action="execute",
            success=True,
            metadata=metadata or None,
            request_id=ctx.request_id,
            session_id=ctx.session_id,
        )
        self._log_event(event)

    def log_tool_execution_failure(
        self,
        user: AuditUser,
        tool_name: str,
        error_message: str,
        context: AuditContext | None = None,
    ) -> None:
        """
        Log failed tool execution.

        Args:
            user: Authenticated user metadata
            tool_name: Tool name
            error_message: Error message
            context: Optional request/session context
        """
        ctx = context or AuditContext()
        event = AuditEvent(
            event_type=AuditEventType.TOOL_EXECUTION_FAILURE,
            timestamp=datetime.now(UTC).isoformat(),
            user_id=user.user_id,
            user_role=user.role,
            resource=tool_name,
            action="execute",
            success=False,
            error_message=error_message,
            request_id=ctx.request_id,
            session_id=ctx.session_id,
        )
        self._log_event(event)

    def log_resource_access(
        self,
        user: AuditUser,
        resource_uri: str,
        *,
        success: bool = True,
        error_message: str | None = None,
        context: AuditContext | None = None,
    ) -> None:
        """
        Log resource access.

        Args:
            user: Authenticated user metadata
            resource_uri: Resource URI
            success: Whether access was successful
            error_message: Optional error message
            context: Optional request/session context
        """
        ctx = context or AuditContext()
        event_type = AuditEventType.RESOURCE_ACCESS if success else AuditEventType.RESOURCE_ACCESS_DENIED
        event = AuditEvent(
            event_type=event_type,
            timestamp=datetime.now(UTC).isoformat(),
            user_id=user.user_id,
            user_role=user.role,
            resource=resource_uri,
            action="read",
            success=success,
            error_message=error_message,
            request_id=ctx.request_id,
            session_id=ctx.session_id,
        )
        self._log_event(event)

    def log_rate_limit_exceeded(
        self,
        identifier: str,
        user_id: str | None = None,
        request_id: str | None = None,
    ) -> None:
        """
        Log rate limit exceeded event.

        Args:
            identifier: Rate limit identifier
            user_id: Optional user identifier
            request_id: Optional request ID
        """
        event = AuditEvent(
            event_type=AuditEventType.RATE_LIMIT_EXCEEDED,
            timestamp=datetime.now(UTC).isoformat(),
            user_id=user_id,
            success=False,
            error_message=f"Rate limit exceeded for identifier: {identifier}",
            metadata={"identifier": identifier},
            request_id=request_id,
        )
        self._log_event(event)

    def log_security_violation(
        self,
        violation_type: str,
        description: str,
        user_id: str | None = None,
        resource: str | None = None,
        request_id: str | None = None,
    ) -> None:
        """
        Log security violation.

        Args:
            violation_type: Type of violation
            description: Violation description
            user_id: Optional user identifier
            resource: Optional resource identifier
            request_id: Optional request ID
        """
        event = AuditEvent(
            event_type=AuditEventType.SECURITY_VIOLATION,
            timestamp=datetime.now(UTC).isoformat(),
            user_id=user_id,
            resource=resource,
            success=False,
            error_message=description,
            metadata={"violation_type": violation_type},
            request_id=request_id,
        )
        self._log_event(event)


def create_audit_logger(config: LoggingConfig) -> AuditLogger:
    """
    Create audit logger instance.

    Args:
        config: Logging configuration

    Returns:
        AuditLogger instance
    """
    return AuditLogger(config)
