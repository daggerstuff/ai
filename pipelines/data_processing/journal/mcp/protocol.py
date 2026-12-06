"""
MCP Protocol Handler.

This module implements the Model Context Protocol (MCP) over JSON-RPC 2.0.
"""

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


class MCPError(Exception):
    """Base exception for MCP protocol errors."""

    def __init__(
        self,
        code: int,
        message: str,
        data: Any | None = None,
    ) -> None:
        """
        Initialize MCP error.

        Args:
            code: Error code (JSON-RPC error codes or MCP-specific codes)
            message: Error message
            data: Optional error data
        """
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


# JSON-RPC 2.0 error codes
class JSONRPCErrorCode:
    """JSON-RPC 2.0 standard error codes."""

    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603


# MCP-specific error codes (extend JSON-RPC codes)
class MCPErrorCode:
    """MCP-specific error codes."""

    # Tool execution errors (start at -32000)
    TOOL_EXECUTION_ERROR = -32000
    TOOL_VALIDATION_ERROR = -32001
    TOOL_TIMEOUT = -32002

    # Resource access errors
    RESOURCE_NOT_FOUND = -32010
    RESOURCE_ACCESS_DENIED = -32011

    # Authentication/Authorization errors
    AUTHENTICATION_ERROR = -32020
    AUTHORIZATION_ERROR = -32021

    # Rate limiting errors
    RATE_LIMIT_EXCEEDED = -32030


class MCPRequest:
    """Represents an MCP protocol request."""

    def __init__(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        request_id: str | int | None = None,
        jsonrpc: str = "2.0",
    ) -> None:
        """
        Initialize MCP request.

        Args:
            method: Method name (e.g., "tools/call", "resources/read")
            params: Method parameters
            request_id: Request ID (stored as `id` in the JSON-RPC payload)
            jsonrpc: JSON-RPC version (must be "2.0")
        """
        self.method = method
        self.params = params or {}
        self.id = request_id
        self.jsonrpc = jsonrpc

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MCPRequest:
        """
        Create MCPRequest from dictionary.

        Args:
            data: Request dictionary

        Returns:
            MCPRequest instance

        Raises:
            MCPError: If request is invalid
        """
        # Validate JSON-RPC version
        if data.get("jsonrpc") != "2.0":
            raise MCPError(
                JSONRPCErrorCode.INVALID_REQUEST,
                "Invalid JSON-RPC version. Must be '2.0'",
            )

        # Validate method
        if "method" not in data:
            raise MCPError(
                JSONRPCErrorCode.INVALID_REQUEST,
                "Missing required field: method",
            )

        method = data["method"]
        if not isinstance(method, str):
            raise MCPError(
                JSONRPCErrorCode.INVALID_REQUEST,
                "Method must be a string",
            )

        return cls(
            method=method,
            params=data.get("params"),
            request_id=data.get("id"),
            jsonrpc=data.get("jsonrpc", "2.0"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert request to dictionary."""
        result: dict[str, Any] = {
            "jsonrpc": self.jsonrpc,
            "method": self.method,
        }
        if self.params:
            result["params"] = self.params
        if self.id is not None:
            result["id"] = self.id
        return result


class MCPResponse:
    """Represents an MCP protocol response."""

    def __init__(
        self,
        result: Any | None = None,
        error: dict[str, Any] | None = None,
        request_id: str | int | None = None,
        jsonrpc: str = "2.0",
    ) -> None:
        """
        Initialize MCP response.

        Args:
            result: Response result (for success)
            error: Error information (for failure)
            request_id: Request ID (must match request; stored as `id`)
            jsonrpc: JSON-RPC version (must be "2.0")
        """
        if result is not None and error is not None:
            raise ValueError("Response cannot have both result and error")

        self.result = result

        self.error = error
        self.id = request_id
        self.jsonrpc = jsonrpc

    @classmethod
    def success(
        cls,
        result: Any,
        request_id: str | int | None = None,
    ) -> MCPResponse:
        """
        Create success response.

        Args:
            result: Response result
            request_id: Request ID

        Returns:
            MCPResponse instance
        """
        return cls(result=result, request_id=request_id)

    @classmethod
    def error(
        cls,
        code: int,
        message: str,
        data: Any | None = None,
        request_id: str | int | None = None,
    ) -> MCPResponse:
        """
        Create error response.

        Args:
            code: Error code
            message: Error message
            data: Optional error data
            request_id: Request ID

        Returns:
            MCPResponse instance
        """
        error_dict: dict[str, Any] = {
            "code": code,
            "message": message,
        }
        if data is not None:
            error_dict["data"] = data

        return cls(error=error_dict, request_id=request_id)

    def to_dict(self) -> dict[str, Any]:
        """Convert response to dictionary."""
        result: dict[str, Any] = {
            "jsonrpc": self.jsonrpc,
        }
        if self.error is not None:
            result["error"] = self.error
        else:
            result["result"] = self.result
        if self.id is not None:
            result["id"] = self.id
        return result


class MCPProtocolHandler:
    """Handles MCP protocol parsing and formatting."""

    @staticmethod
    def parse_request(data: str | bytes | dict[str, Any]) -> MCPRequest:
        """
        Parse MCP request from JSON string, bytes, or dictionary.

        Args:
            data: Request data (JSON string, bytes, or dict)

        Returns:
            MCPRequest instance

        Raises:
            MCPError: If request cannot be parsed
        """
        try:
            # Parse JSON if needed
            if isinstance(data, (str, bytes)):
                if isinstance(data, bytes):
                    data = data.decode("utf-8")
                try:
                    data = json.loads(data)
                except json.JSONDecodeError as e:
                    raise MCPError(
                        JSONRPCErrorCode.PARSE_ERROR,
                        f"Invalid JSON: {e!s}",
                    ) from e

            if not isinstance(data, dict):
                raise MCPError(
                    JSONRPCErrorCode.INVALID_REQUEST,
                    "Request must be a JSON object",
                )

            return MCPRequest.from_dict(data)

        except MCPError:
            raise
        except Exception as e:
            logger.exception("Unexpected error parsing request")
            raise MCPError(
                JSONRPCErrorCode.INTERNAL_ERROR,
                f"Internal error: {e!s}",
            ) from e

    @staticmethod
    def format_response(response: MCPResponse) -> str:
        """
        Format MCP response as JSON string.

        Args:
            response: MCPResponse instance

        Returns:
            JSON string representation
        """
        try:
            return json.dumps(response.to_dict())
        except Exception as e:
            logger.exception("Error formatting response")
            # Return error response
            error_response = MCPResponse.error(
                JSONRPCErrorCode.INTERNAL_ERROR,
                f"Error formatting response: {e!s}",
            )
            return json.dumps(error_response.to_dict())

    @staticmethod
    def format_error(
        code: int,
        message: str,
        data: Any | None = None,
        request_id: str | int | None = None,
    ) -> str:
        """
        Format error response as JSON string.

        Args:
            code: Error code
            message: Error message
            data: Optional error data
            request_id: Request ID

        Returns:
            JSON string representation
        """
        response = MCPResponse.error(code, message, data, request_id)
        return MCPProtocolHandler.format_response(response)
