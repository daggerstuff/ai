"""
MCP Server implementation.

This module provides the main MCP server class that handles protocol requests,
tool execution, resource access, and prompt rendering.
"""

import json
import time
from typing import Any

from ai.pipelines.data_processing.journal.mcp.protocol import (
    JSONRPCErrorCode,
    MCPError,
    MCPErrorCode,
    MCPProtocolHandler,
    MCPRequest,
    MCPResponse,
)
from ai.pipelines.data_processing.journal.mcp.utils.progress_streaming import ProgressStreamer
from ai.sourcing.journal.api.services.command_handler_service import (
    CommandHandlerService,
)
from ai.sourcing.journal.mcp.config import MCPConfig, load_mcp_config
from ai.sourcing.journal.mcp.prompts import PromptRegistry
from ai.sourcing.journal.mcp.prompts.acquisition import AcquireDatasetsPrompt
from ai.sourcing.journal.mcp.prompts.discovery import DiscoverSourcesPrompt
from ai.sourcing.journal.mcp.prompts.evaluation import EvaluateSourcesPrompt
from ai.sourcing.journal.mcp.prompts.integration import CreateIntegrationPlansPrompt
from ai.sourcing.journal.mcp.resources import (
    ProgressHistoryResource,
    ProgressMetricsResource,
    ResourceRegistry,
    SessionMetricsResource,
    SessionStateResource,
)
from ai.sourcing.journal.mcp.tools.acquisition import (
    AcquireDatasetsTool,
    GetAcquisitionsTool,
    GetAcquisitionTool,
    UpdateAcquisitionTool,
)
from ai.sourcing.journal.mcp.tools.executor import ToolExecutionOptions, ToolExecutor
from ai.sourcing.journal.mcp.tools.registry import ToolRegistry

# Optional pipeline bridge integration
try:
    from ai.pipelines.data_processing.journal.integration.mcp_pipeline_bridge import MCPPipelineBridge

    PIPELINE_BRIDGE_AVAILABLE = True
except ImportError:
    PIPELINE_BRIDGE_AVAILABLE = False
    MCPPipelineBridge = None
from ai.pipelines.data_processing.journal.mcp.utils.security import (
    SecurityError,
    sanitize_json_output,
    validate_and_sanitize_input,
)
from ai.sourcing.journal.mcp.auth import (
    create_auth_handler,
    create_authorization_handler,
)
from ai.sourcing.journal.mcp.tools.discovery import (
    DiscoverSourcesTool,
    FilterSourcesTool,
    GetSourcesTool,
    GetSourceTool,
)
from ai.sourcing.journal.mcp.tools.evaluation import (
    EvaluateSourcesTool,
    GetEvaluationsTool,
    GetEvaluationTool,
    UpdateEvaluationTool,
)
from ai.sourcing.journal.mcp.tools.integration import (
    CreateIntegrationPlansTool,
    GeneratePreprocessingScriptTool,
    GetIntegrationPlansTool,
    GetIntegrationPlanTool,
)
from ai.sourcing.journal.mcp.tools.reports import (
    GenerateReportTool,
    GetReportTool,
    ListReportsTool,
)
from ai.sourcing.journal.mcp.tools.sessions import (
    CreateSessionTool,
    DeleteSessionTool,
    GetSessionTool,
    ListSessionsTool,
    UpdateSessionTool,
)
from ai.sourcing.journal.mcp.utils.audit_logging import (
    AuditContext,
    create_audit_logger,
)
from ai.sourcing.journal.mcp.utils.error_handling import MCPErrorHandler
from ai.sourcing.journal.mcp.utils.logging import get_logger, setup_logging
from ai.sourcing.journal.mcp.utils.rate_limiting import (
    RateLimitManager,
    check_rate_limit as check_rate_limit_request,
)

logger = get_logger(__name__)


class MCPServer:
    """Main MCP server implementation."""

    def __init__(self, config: MCPConfig | None = None) -> None:
        """
        Initialize MCP server.

        Args:
            config: Optional MCP configuration (loads from environment if not provided)
        """
        self.config = config or load_mcp_config()

        # Set up logging
        setup_logging(self.config.logging)

        # Initialize CommandHandlerService for backend integration
        self.command_handler_service = CommandHandlerService(config=self.config.command_handler_config)

        # Initialize progress streaming (Phase 12)
        self.progress_streamer = ProgressStreamer()

        # Initialize registries
        self.tools = ToolRegistry()
        self.tool_executor = ToolExecutor(self.tools, progress_streamer=self.progress_streamer)
        self.resources = ResourceRegistry()
        self.prompts = PromptRegistry()

        # Initialize protocol handler
        self.protocol_handler = MCPProtocolHandler()

        # Initialize authentication and authorization (Phase 11)
        self.auth_handler = create_auth_handler(self.config.auth)
        self.authorization_handler = create_authorization_handler()
        self.current_user: dict[str, Any] | None = None

        # Initialize rate limiting (Phase 14)
        self.rate_limiter: RateLimitManager | None = None
        if self.config.rate_limits.enabled:
            self.rate_limiter = RateLimitManager(self.config.rate_limits)

        # Initialize audit logging (Phase 14)
        self.audit_logger = create_audit_logger(self.config.logging)

        # Initialize pipeline bridge (optional, for training pipeline integration)
        self.pipeline_bridge: MCPPipelineBridge | None = None
        if PIPELINE_BRIDGE_AVAILABLE:
            try:
                self.pipeline_bridge = MCPPipelineBridge(auto_integrate=True)
                logger.info("Pipeline bridge initialized (auto-integration enabled)")
            except Exception as e:
                logger.warning(f"Failed to initialize pipeline bridge: {e}")

        # Register session management tools (Phase 3)
        self._register_session_tools()

        # Register source discovery tools (Phase 4)
        self._register_discovery_tools()

        # Register dataset evaluation tools (Phase 5)
        self._register_evaluation_tools()

        # Register dataset acquisition tools (Phase 6)
        self._register_acquisition_tools()

        # Register integration planning tools (Phase 7)
        self._register_integration_tools()

        # Register report generation tools (Phase 8)
        self._register_report_tools()

        # Register resources (Phase 9)
        self._register_resources()

        # Register prompts (Phase 10)
        self._register_prompts()

        logger.info(f"MCP Server initialized: {self.config.server_name} v{self.config.server_version}")

    async def handle_request(self, request_data: Any) -> str:
        """
        Handle MCP protocol request.

        Args:
            request_data: Request data (JSON string, bytes, or dict)

        Returns:
            JSON string response
        """
        request_id: Any | None = None

        try:
            # Parse request
            try:
                request = self.protocol_handler.parse_request(request_data)
                request_id = request.id
            except Exception as e:
                # Parse error - return error response without request ID
                error_response = MCPErrorHandler.format_error_response(
                    e,
                    request_id=None,
                    include_traceback=self.config.debug,
                )
                return self.protocol_handler.format_response(
                    MCPResponse(
                        error=error_response.get("error"),
                        request_id=error_response.get("id"),
                        jsonrpc=error_response.get("jsonrpc", "2.0"),
                    )
                )

            # Sanitize input (Phase 14 - Security)
            try:
                if request.params:
                    request.params = validate_and_sanitize_input(
                        request.params,
                        detect_injections=True,
                    )
            except SecurityError as e:
                # Log security violation
                self.audit_logger.log_security_violation(
                    violation_type="input_sanitization",
                    description=str(e),
                    request_id=str(request.id) if request.id else None,
                )
                error_response = MCPErrorHandler.format_error_response(
                    e,
                    request_id=request.id,
                    include_traceback=self.config.debug,
                )
                return self.protocol_handler.format_response(
                    MCPResponse(
                        error=error_response.get("error"),
                        request_id=error_response.get("id"),
                        jsonrpc=error_response.get("jsonrpc", "2.0"),
                    )
                )

            # Authenticate request (if authentication enabled)
            if self.config.auth.enabled and self.auth_handler:
                try:
                    await self._authenticate_request(request)
                except Exception as e:
                    # Log auth failure
                    user_id = None
                    if hasattr(e, "data") and isinstance(e.data, dict):
                        user_id = e.data.get("user_id")
                    self.audit_logger.log_auth_failure(
                        reason=str(e),
                        user_id=user_id,
                        request_id=str(request.id) if request.id else None,
                    )
                    error_response = MCPErrorHandler.format_error_response(
                        e,
                        request_id=request.id,
                        include_traceback=self.config.debug,
                    )
                    return self.protocol_handler.format_response(
                        MCPResponse(
                            error=error_response.get("error"),
                            request_id=error_response.get("id"),
                            jsonrpc=error_response.get("jsonrpc", "2.0"),
                        )
                    )

            # Rate limit check (if rate limiting enabled)
            if self.config.rate_limits.enabled and self.rate_limiter:
                try:
                    await self._check_rate_limit(request)
                except Exception as e:
                    # Log rate limit exceeded
                    user_id = self.current_user.get("user_id") if self.current_user else None
                    self.audit_logger.log_rate_limit_exceeded(
                        identifier=getattr(e, "data", {}).get("identifier", "unknown")
                        if hasattr(e, "data")
                        else "unknown",
                        user_id=user_id,
                        request_id=str(request.id) if request.id else None,
                    )
                    error_response = MCPErrorHandler.format_error_response(
                        e,
                        request_id=request.id,
                        include_traceback=self.config.debug,
                    )
                    return self.protocol_handler.format_response(
                        MCPResponse(
                            error=error_response.get("error"),
                            request_id=error_response.get("id"),
                            jsonrpc=error_response.get("jsonrpc", "2.0"),
                        )
                    )

            # Route request to appropriate handler
            response = await self._route_request(request)

            # Sanitize output (Phase 14 - Security)
            if response.result:
                try:
                    response.result = sanitize_json_output(response.result)
                except Exception as e:
                    logger.warning(f"Error sanitizing output: {e}")

            # Format and return response
            return self.protocol_handler.format_response(response)

        except Exception as e:
            # Unexpected error
            logger.exception("Unexpected error handling request")
            error_response = MCPErrorHandler.format_error_response(
                e,
                request_id=request_id,
                include_traceback=self.config.debug,
            )
            return self.protocol_handler.format_response(
                MCPResponse(
                    error=error_response.get("error"),
                    request_id=error_response.get("id"),
                    jsonrpc=error_response.get("jsonrpc", "2.0"),
                )
            )

    async def _route_request(self, request: MCPRequest) -> MCPResponse:
        """
        Route request to appropriate handler based on method.

        Args:
            request: MCP request

        Returns:
            MCP response
        """
        method = request.method

        # Handle MCP initialization methods
        if method == "initialize":
            return await self._handle_initialize(request)
        if method == "notifications/initialized":
            return await self._handle_initialized(request)

        # Handle tool methods
        if method.startswith("tools/"):
            return await self._handle_tool_request(request)

        # Handle resource methods
        if method.startswith("resources/"):
            return await self._handle_resource_request(request)

        # Handle prompt methods
        if method.startswith("prompts/"):
            return await self._handle_prompt_request(request)

        # Unknown method
        return MCPResponse.error(
            JSONRPCErrorCode.METHOD_NOT_FOUND,
            f"Method not found: {method}",
            request_id=request.id,
        )

    async def _handle_initialize(self, request: MCPRequest) -> MCPResponse:
        """
        Handle initialize request.

        Args:
            request: Initialize request

        Returns:
            Initialize response
        """
        # Return server capabilities
        result = {
            "protocolVersion": self.config.protocol_version,
            "capabilities": {
                "tools": {
                    "listChanged": True,  # Indicates tools can change
                },
                "resources": {},
                "prompts": {},
            },
            "serverInfo": {
                "name": self.config.server_name,
                "version": self.config.server_version,
            },
        }

        return MCPResponse.success(result, request_id=request.id)

    async def _handle_initialized(self, _request: MCPRequest) -> MCPResponse:
        """
        Handle initialized notification.

        Args:
            request: Initialized notification

        Returns:
            Empty response (notifications don't have responses)
        """
        logger.info("Client initialized")
        # Notifications don't return responses
        return MCPResponse.success(None, request_id=None)

    def _audit_context(self, request: MCPRequest, session_id: str | None = None) -> AuditContext | None:
        """Build an AuditContext when an authenticated user is present."""
        if not self.current_user:
            return None
        return AuditContext(
            user_id=self.current_user.get("user_id", "unknown"),
            user_role=self.current_user.get("role", "unknown"),
            request_id=str(request.id) if request.id else None,
            session_id=session_id,
        )

    def _build_error_response(self, error: Exception, request_id: Any) -> MCPResponse:
        """Convert an unexpected exception into an MCPResponse via format_error_response."""
        error_response = MCPErrorHandler.format_error_response(
            error,
            request_id=request_id,
            include_traceback=self.config.debug,
        )
        return MCPResponse(
            error=error_response.get("error"),
            request_id=error_response.get("id"),
            jsonrpc=error_response.get("jsonrpc", "2.0"),
        )

    def _build_handled_error_response(
        self,
        error: Exception,
        request: MCPRequest,
        context: dict[str, Any],
    ) -> MCPResponse:
        """Convert an exception into an MCPResponse via MCPErrorHandler.handle_error."""
        error_response = MCPErrorHandler.handle_error(
            error,
            request_id=request.id,
            context=context,
            include_traceback=self.config.debug,
        )
        return MCPResponse(
            error=error_response.get("error"),
            request_id=error_response.get("id"),
            jsonrpc=error_response.get("jsonrpc", "2.0"),
        )

    async def _authorize_request(
        self,
        resource: str,
        action: str,
        request: MCPRequest,
    ) -> MCPResponse | None:
        """Check authorization and return an error MCPResponse if denied."""
        try:
            await self.authorization_handler.require_authorization(
                self.current_user or {},
                resource,
                action,
            )
            if self.current_user:
                self.audit_logger.log_authorization_granted(
                    user_id=self.current_user.get("user_id", "unknown"),
                    user_role=self.current_user.get("role", "unknown"),
                    resource=resource,
                    action=action,
                    request_id=str(request.id) if request.id else None,
                )
            return None
        except MCPError as e:
            if audit_context := self._audit_context(request):
                self.audit_logger.log_authorization_denied(
                    context=audit_context,
                    resource=resource,
                    action=action,
                    reason=e.message,
                )
            return MCPResponse.error(
                e.code,
                e.message,
                e.data,
                request_id=request.id,
            )

    @staticmethod
    def _format_tool_result(result: Any) -> dict[str, Any]:
        """Format tool output according to the MCP content response schema."""
        if isinstance(result, dict) and "content" in result:
            return result
        text = json.dumps(result, indent=2) if isinstance(result, (dict, list)) else str(result)
        return {"content": [{"type": "text", "text": text}]}

    async def _handle_tool_call(self, params: dict[str, Any], request: MCPRequest) -> MCPResponse:
        """Execute a validated and authorized tools/call request."""
        tool_name = params.get("name")
        if not tool_name:
            return MCPResponse.error(
                JSONRPCErrorCode.INVALID_PARAMS,
                "Missing required parameter: name",
                request_id=request.id,
            )

        if auth_error := await self._authorize_request(tool_name, "execute", request):
            return auth_error

        tool_params = params.get("arguments", {})
        timeout = params.get("timeout")
        session_id = tool_params.get("session_id") if isinstance(tool_params, dict) else None
        audit_context = self._audit_context(request, session_id=session_id)

        if audit_context:
            self.audit_logger.log_tool_execution_start(
                context=audit_context,
                tool_name=tool_name,
                tool_params=tool_params,
            )

        try:
            start_time = time.time()
            result = await self.tool_executor.execute_tool(
                tool_name,
                tool_params,
                options=ToolExecutionOptions(timeout=timeout),
            )
            execution_time_ms = (time.time() - start_time) * 1000
            if audit_context:
                self.audit_logger.log_tool_execution_success(
                    context=audit_context,
                    tool_name=tool_name,
                    execution_time_ms=execution_time_ms,
                )
            return MCPResponse.success(self._format_tool_result(result), request_id=request.id)
        except MCPError as e:
            if audit_context:
                self.audit_logger.log_tool_execution_failure(
                    context=audit_context,
                    tool_name=tool_name,
                    error_message=e.message,
                )
            return MCPResponse.error(
                e.code,
                e.message,
                e.data,
                request_id=request.id,
            )

    async def _handle_tool_request(self, request: MCPRequest) -> MCPResponse:
        """
        Handle tool request.

        Args:
            request: Tool request

        Returns:
            Tool response
        """
        method = request.method
        params = request.params or {}

        try:
            if method == "tools/list":
                tools = self.tool_executor.list_tools()
                return MCPResponse.success({"tools": tools}, request_id=request.id)

            if method == "tools/call":
                return await self._handle_tool_call(params, request)

            return MCPResponse.error(
                JSONRPCErrorCode.METHOD_NOT_FOUND,
                f"Unknown tool method: {method}",
                request_id=request.id,
            )

        except Exception as e:
            logger.exception(f"Error handling tool request: {method}")
            return self._build_error_response(e, request.id)

    def _find_resource(self, uri: str) -> Any:
        """Find the first registered resource matching the URI."""
        return next((r for r in self.resources.list_resources() if r.validate_uri(uri)), None)

    @staticmethod
    def _validate_resource_params(
        resource: Any,
        read_params: dict[str, Any],
        request: MCPRequest,
    ) -> MCPResponse | None:
        """Validate resource parameters when supported, returning an error response on failure."""
        if not (hasattr(resource, "validate_parameters") and read_params):
            return None
        try:
            resource.validate_parameters(read_params)
            return None
        except Exception as e:
            from ai.sourcing.journal.mcp.utils.validation import (
                ValidationError,
            )

            if isinstance(e, ValidationError):
                return MCPResponse.error(e.code, e.message, e.data, request_id=request.id)
            return MCPResponse.error(
                MCPErrorCode.RESOURCE_NOT_FOUND,
                f"Invalid resource parameters: {e!s}",
                request_id=request.id,
            )

    async def _read_and_audit_resource(
        self,
        resource: Any,
        uri: str,
        read_params: dict[str, Any],
        request: MCPRequest,
    ) -> MCPResponse:
        """Read resource content and emit resource access audit logs."""
        session_id = read_params.get("session_id") if read_params else None
        if not session_id and hasattr(resource, "extract_session_id"):
            session_id = resource.extract_session_id(uri)
        audit_context = self._audit_context(request, session_id=session_id)

        try:
            result = await resource.read(read_params or None)
            if audit_context:
                self.audit_logger.log_resource_access(
                    context=audit_context,
                    resource_uri=uri,
                    success=True,
                )
            return MCPResponse.success(result, request_id=request.id)
        except MCPError as e:
            if audit_context:
                self.audit_logger.log_resource_access(
                    context=audit_context,
                    resource_uri=uri,
                    success=False,
                    error_message=e.message,
                )
            return MCPResponse.error(e.code, e.message, e.data, request_id=request.id)
        except Exception as e:
            return self._build_handled_error_response(
                e,
                request,
                {"method": request.method, "uri": uri},
            )

    async def _handle_resource_read(self, params: dict[str, Any], request: MCPRequest) -> MCPResponse:
        """Authorize, validate, and read a requested resource."""
        uri = params.get("uri")
        if not uri:
            return MCPResponse.error(
                JSONRPCErrorCode.INVALID_PARAMS,
                "Missing required parameter: uri",
                request_id=request.id,
            )

        if auth_error := await self._authorize_request(uri, "read", request):
            return auth_error

        resource = self._find_resource(uri)
        if not resource:
            return MCPResponse.error(
                MCPErrorCode.RESOURCE_NOT_FOUND,
                f"Resource not found: {uri}",
                request_id=request.id,
            )

        read_params = params.get("params", {})
        if hasattr(resource, "extract_session_id"):
            session_id = resource.extract_session_id(uri)
            if session_id:
                read_params["session_id"] = session_id

        if validation_error := self._validate_resource_params(resource, read_params, request):
            return validation_error

        return await self._read_and_audit_resource(resource, uri, read_params, request)

    async def _handle_resource_request(self, request: MCPRequest) -> MCPResponse:
        """
        Handle resource request.

        Args:
            request: Resource request

        Returns:
            Resource response
        """
        method = request.method
        params = request.params or {}

        try:
            if method == "resources/list":
                resources = self.resources.get_resource_schemas()
                return MCPResponse.success({"resources": resources}, request_id=request.id)

            if method == "resources/read":
                return await self._handle_resource_read(params, request)

            return MCPResponse.error(
                JSONRPCErrorCode.METHOD_NOT_FOUND,
                f"Unknown resource method: {method}",
                request_id=request.id,
            )

        except Exception as e:
            logger.exception(f"Error handling resource request: {method}")
            return self._build_error_response(e, request.id)

    @staticmethod
    def _validate_prompt_args(
        prompt: Any,
        prompt_args: dict[str, Any],
        request: MCPRequest,
    ) -> MCPResponse | None:
        """Validate prompt arguments, returning an error response on failure."""
        try:
            prompt.validate_arguments(prompt_args)
            return None
        except Exception as e:
            from ai.sourcing.journal.mcp.utils.validation import (
                ValidationError,
            )

            if isinstance(e, ValidationError):
                return MCPResponse.error(e.code, e.message, e.data, request_id=request.id)
            return MCPResponse.error(
                JSONRPCErrorCode.INVALID_PARAMS,
                f"Invalid prompt arguments: {e!s}",
                request_id=request.id,
            )

    def _handle_prompt_get(self, params: dict[str, Any], request: MCPRequest) -> MCPResponse:
        """Validate and render a requested prompt."""
        prompt_name = params.get("name")
        if not prompt_name:
            return MCPResponse.error(
                JSONRPCErrorCode.INVALID_PARAMS,
                "Missing required parameter: name",
                request_id=request.id,
            )

        prompt = self.prompts.get(prompt_name)
        if not prompt:
            return MCPResponse.error(
                MCPErrorCode.RESOURCE_NOT_FOUND,
                f"Prompt not found: {prompt_name}",
                request_id=request.id,
            )

        prompt_args = params.get("arguments", {})
        if validation_error := self._validate_prompt_args(prompt, prompt_args, request):
            return validation_error

        try:
            rendered_prompt = prompt.render(prompt_args)
            return MCPResponse.success(
                {
                    "name": prompt.name,
                    "description": prompt.description,
                    "arguments": prompt.arguments,
                    "messages": [
                        {
                            "role": "user",
                            "content": {
                                "type": "text",
                                "text": rendered_prompt,
                            },
                        }
                    ],
                },
                request_id=request.id,
            )
        except Exception as e:
            return self._build_handled_error_response(
                e,
                request,
                {"method": request.method, "prompt_name": prompt_name},
            )

    async def _handle_prompt_request(self, request: MCPRequest) -> MCPResponse:
        """
        Handle prompt request.

        Args:
            request: Prompt request

        Returns:
            Prompt response
        """
        method = request.method
        params = request.params or {}

        try:
            if method == "prompts/list":
                prompts = self.prompts.get_prompt_schemas()
                return MCPResponse.success({"prompts": prompts}, request_id=request.id)

            if method == "prompts/get":
                return self._handle_prompt_get(params, request)

            return MCPResponse.error(
                JSONRPCErrorCode.METHOD_NOT_FOUND,
                f"Unknown prompt method: {method}",
                request_id=request.id,
            )

        except Exception as e:
            logger.exception(f"Error handling prompt request: {method}")
            return self._build_error_response(e, request.id)

    async def _authenticate_request(self, request: MCPRequest) -> None:
        """
        Authenticate request.

        Args:
            request: Request to authenticate

        Raises:
            MCPError: If authentication fails
        """
        if not self.auth_handler:
            # Authentication disabled, set default user
            self.current_user = {
                "user_id": "anonymous",
                "email": None,
                "role": "viewer",
                "permissions": [],
            }
            return

        try:
            # Authenticate request and get user information
            user = await self.auth_handler.authenticate(request)
            self.current_user = user
            logger.debug(f"Request authenticated for user: {user.get('user_id')}")

            # Log successful authentication
            self.audit_logger.log_auth_success(
                user_id=user.get("user_id", "unknown"),
                user_role=user.get("role"),
                request_id=str(request.id) if request.id else None,
            )
        except MCPError:
            # Re-raise MCP errors as-is (auth failure already logged in handle_request)
            raise
        except Exception as e:
            logger.exception("Unexpected error during authentication")
            # Log auth failure
            self.audit_logger.log_auth_failure(
                reason=str(e),
                request_id=str(request.id) if request.id else None,
            )
            raise MCPError(
                MCPErrorCode.AUTHENTICATION_ERROR,
                f"Authentication failed: {e!s}",
            ) from e

    async def _check_rate_limit(self, request: MCPRequest) -> None:
        """
        Check rate limit for request.

        Args:
            request: Request to check

        Raises:
            MCPError: If rate limit exceeded
        """
        if not self.rate_limiter:
            return

        await check_rate_limit_request(
            request,
            self.rate_limiter,
            self.current_user,
        )

    def register_tool(self, tool: Any) -> None:
        """
        Register an MCP tool.

        Args:
            tool: Tool to register
        """
        self.tools.register(tool)

    def register_resource(self, resource: Any) -> None:
        """
        Register an MCP resource.

        Args:
            resource: Resource to register
        """
        self.resources.register(resource)

    def register_prompt(self, prompt: Any) -> None:
        """
        Register an MCP prompt.

        Args:
            prompt: Prompt to register
        """
        self.prompts.register(prompt)

    def _register_session_tools(self) -> None:
        """Register session management tools."""
        # Register session management tools
        self.tools.register(CreateSessionTool(self.command_handler_service))
        self.tools.register(ListSessionsTool(self.command_handler_service))
        self.tools.register(GetSessionTool(self.command_handler_service))
        self.tools.register(UpdateSessionTool(self.command_handler_service))
        self.tools.register(DeleteSessionTool(self.command_handler_service))
        logger.info("Registered session management tools")

    def _register_discovery_tools(self) -> None:
        """Register source discovery tools."""
        # Register source discovery tools
        self.tools.register(DiscoverSourcesTool(self.command_handler_service))
        self.tools.register(GetSourcesTool(self.command_handler_service))
        self.tools.register(GetSourceTool(self.command_handler_service))
        self.tools.register(FilterSourcesTool(self.command_handler_service))
        logger.info("Registered source discovery tools")

    def _register_evaluation_tools(self) -> None:
        """Register dataset evaluation tools."""
        # Register dataset evaluation tools
        self.tools.register(EvaluateSourcesTool(self.command_handler_service))
        self.tools.register(GetEvaluationsTool(self.command_handler_service))
        self.tools.register(GetEvaluationTool(self.command_handler_service))
        self.tools.register(UpdateEvaluationTool(self.command_handler_service))
        logger.info("Registered dataset evaluation tools")

    def _register_acquisition_tools(self) -> None:
        """Register dataset acquisition tools."""
        # Register dataset acquisition tools with optional pipeline bridge
        self.tools.register(
            AcquireDatasetsTool(
                self.command_handler_service,
                pipeline_bridge=self.pipeline_bridge,
            )
        )
        self.tools.register(GetAcquisitionsTool(self.command_handler_service))
        self.tools.register(GetAcquisitionTool(self.command_handler_service))
        self.tools.register(UpdateAcquisitionTool(self.command_handler_service))
        logger.info("Registered dataset acquisition tools")

    def register_pipeline_orchestrator(self, orchestrator: Any) -> None:
        """
        Register pipeline orchestrator with the pipeline bridge.

        This enables automatic integration of acquired datasets into the training pipeline.

        Args:
            orchestrator: PipelineOrchestrator instance
        """
        if self.pipeline_bridge:
            self.pipeline_bridge.register_pipeline_orchestrator(orchestrator)
            logger.info("Pipeline orchestrator registered with MCP server bridge")
        else:
            logger.warning("Pipeline bridge not available, cannot register orchestrator")

    def _register_integration_tools(self) -> None:
        """Register integration planning tools."""
        # Register integration planning tools
        self.tools.register(CreateIntegrationPlansTool(self.command_handler_service))
        self.tools.register(GetIntegrationPlansTool(self.command_handler_service))
        self.tools.register(GetIntegrationPlanTool(self.command_handler_service))
        self.tools.register(GeneratePreprocessingScriptTool(self.command_handler_service))
        logger.info("Registered integration planning tools")

    def _register_report_tools(self) -> None:
        """Register report generation tools."""
        # Register report generation tools
        self.tools.register(GenerateReportTool(self.command_handler_service))
        self.tools.register(GetReportTool(self.command_handler_service))
        self.tools.register(ListReportsTool(self.command_handler_service))
        logger.info("Registered report generation tools")

    def _register_resources(self) -> None:
        """Register MCP resources."""
        # Register progress resources
        self.resources.register(ProgressMetricsResource(self.command_handler_service))
        self.resources.register(ProgressHistoryResource(self.command_handler_service))

        # Register session resources
        self.resources.register(SessionStateResource(self.command_handler_service))

        # Register metrics resources
        self.resources.register(SessionMetricsResource(self.command_handler_service))

        logger.info("Registered MCP resources")

    def _register_prompts(self) -> None:
        """Register MCP prompts."""
        # Register discovery workflow prompt
        self.prompts.register(DiscoverSourcesPrompt())

        # Register evaluation workflow prompt
        self.prompts.register(EvaluateSourcesPrompt())

        # Register acquisition workflow prompt
        self.prompts.register(AcquireDatasetsPrompt())

        # Register integration workflow prompt
        self.prompts.register(CreateIntegrationPlansPrompt())

        logger.info("Registered MCP prompts")
