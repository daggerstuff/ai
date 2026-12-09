"""
Tool execution framework for MCP Server.

This module provides tool execution with parameter validation, error handling,
and result formatting.
"""

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ai.pipelines.data_processing.journal.mcp.protocol import MCPError, MCPErrorCode
from ai.pipelines.data_processing.journal.mcp.utils.async_execution import AsyncToolExecutor
from ai.pipelines.data_processing.journal.mcp.utils.progress_streaming import ProgressStreamer, ProgressUpdate
from ai.sourcing.journal.mcp.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolExecutionOptions:
    """Options controlling MCP tool execution."""

    timeout: float | None = None
    async_execution: bool = False
    operation_id: str | None = None
    progress_callback: Callable[[ProgressUpdate], None] | None = None


class ToolExecutor:
    """Handles tool execution with validation and error handling."""

    def __init__(
        self,
        registry: ToolRegistry,
        progress_streamer: ProgressStreamer | None = None,
        async_executor: AsyncToolExecutor | None = None,
    ) -> None:
        """
        Initialize tool executor.

        Args:
            registry: Tool registry instance
            progress_streamer: Optional progress streamer for async operations
            async_executor: Optional async tool executor
        """
        self.registry = registry
        self.progress_streamer = progress_streamer
        self.async_executor = async_executor or (AsyncToolExecutor(progress_streamer) if progress_streamer else None)

    async def execute_tool(
        self,
        tool_name: str,
        params: dict[str, Any] | None = None,
        options: ToolExecutionOptions | None = None,
    ) -> dict[str, Any]:
        """
        Execute a tool by name.

        Args:
            tool_name: Name of tool to execute
            params: Tool parameters
            options: Optional execution options (timeout, async execution, progress callback)

        Returns:
            Tool execution result

        Raises:
            MCPError: If tool execution fails
        """
        opts = options or ToolExecutionOptions()
        timeout = opts.timeout
        async_execution = opts.async_execution
        operation_id = opts.operation_id
        progress_callback = opts.progress_callback
        # Get tool from registry
        tool = self.registry.get(tool_name)
        if tool is None:
            raise MCPError(
                MCPErrorCode.TOOL_EXECUTION_ERROR,
                f"Tool not found: {tool_name}",
                {"tool_name": tool_name},
            )

        # Validate parameters
        params = params or {}
        try:
            tool.validate_parameters(params)
        except Exception as e:
            # Handle ValidationError and other validation exceptions
            from ai.sourcing.journal.mcp.utils.validation import (
                ValidationError,
            )

            if isinstance(e, ValidationError):
                raise MCPError(
                    e.code,
                    e.message,
                    e.data,
                ) from e
            raise MCPError(
                MCPErrorCode.TOOL_VALIDATION_ERROR,
                f"Parameter validation failed: {e!s}",
                {"tool_name": tool_name, "params": params, "error": str(e)},
            ) from e

        # Use async execution if requested and available
        if async_execution and self.async_executor:
            # Extract session_id from params if available
            session_id = params.get("session_id")

            # Generate operation ID if not provided
            if not operation_id:
                operation_id = self.async_executor.generate_operation_id(prefix=f"tool_{tool_name}")

            # Execute asynchronously with progress tracking
            return await self.async_executor.execute_async(
                operation_id=operation_id,
                tool_name=tool_name,
                tool_executor=tool.execute,
                params=params,
                session_id=session_id,
                timeout=timeout,
                progress_callback=progress_callback,
            )

        # Execute tool synchronously with optional timeout
        try:
            if timeout:
                result = await asyncio.wait_for(
                    tool.execute(params),
                    timeout=timeout,
                )
            else:
                result = await tool.execute(params)

            # Validate result is a dictionary
            if not isinstance(result, dict):
                logger.warning(f"Tool {tool_name} returned non-dict result, wrapping in dict")
                result = {"result": result}

            return result

        except TimeoutError as e:
            raise MCPError(
                MCPErrorCode.TOOL_TIMEOUT,
                f"Tool execution timed out after {timeout} seconds",
                {"tool_name": tool_name, "timeout": timeout},
            ) from e

        except MCPError:
            # Re-raise MCP errors
            raise

        except Exception as e:
            # Wrap other exceptions
            logger.exception(f"Error executing tool {tool_name}")
            raise MCPError(
                MCPErrorCode.TOOL_EXECUTION_ERROR,
                f"Tool execution failed: {e!s}",
                {"tool_name": tool_name, "error_type": type(e).__name__},
            ) from e

    def list_tools(self) -> list[dict[str, Any]]:
        """
        List all available tools with their schemas.

        Returns:
            List of tool schemas
        """
        return self.registry.get_tool_schemas()

    def get_tool_schema(self, tool_name: str) -> dict[str, Any] | None:
        """
        Get tool schema by name.

        Args:
            tool_name: Tool name

        Returns:
            Tool schema or None if not found
        """
        tool = self.registry.get(tool_name)
        if tool:
            return tool.tool_schema
        return None

    def has_tool(self, tool_name: str) -> bool:
        """
        Check if tool is available.

        Args:
            tool_name: Tool name

        Returns:
            True if tool exists, False otherwise
        """
        return self.registry.has_tool(tool_name)

    async def cancel_operation(self, operation_id: str) -> bool:
        """
        Cancel an async operation.

        Args:
            operation_id: Operation ID to cancel

        Returns:
            True if operation was cancelled, False if not found or not async executor
        """
        if not self.async_executor:
            return False
        return await self.async_executor.cancel_operation(operation_id)

    async def get_operation_status(self, operation_id: str) -> dict[str, Any] | None:
        """
        Get operation status.

        Args:
            operation_id: Operation ID

        Returns:
            Operation status or None if not found
        """
        if not self.async_executor:
            return None
        return await self.async_executor.get_operation_status(operation_id)
