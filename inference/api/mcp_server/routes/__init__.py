"""Routes package for the MCP and shared memory servers."""

from . import memory
from .memory import (
    create_foresight_router,
    create_health_router,
    create_legacy_router,
    create_mcp_router,
)

__all__ = [
    "create_foresight_router",
    "create_health_router",
    "create_legacy_router",
    "create_mcp_router",
    "memory",
]
