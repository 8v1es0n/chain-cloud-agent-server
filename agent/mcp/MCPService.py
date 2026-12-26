import asyncio
from typing import Optional

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from config import config_manager, logger


class MCPService:
    """MCP 服务管理器，统一管理 MCP Server 客户端与工具缓存"""

    def __init__(self):
        self._client: Optional[MultiServerMCPClient] = None
        self._tools_cache: dict[str, list[BaseTool]] = {}
        self._lock = asyncio.Lock()

    def _build_client(self) -> MultiServerMCPClient:
        """根据 application.yml 中的 mcp-servers 配置构建 MultiServerMCPClient"""
        servers = config_manager.get("mcp-servers") or []
        server_configs: dict[str, dict] = {}
        for server in servers:
            name = server.get("name")
            if not name:
                continue
            server_configs[name] = {k: v for k, v in server.items() if k != "name"}
        return MultiServerMCPClient(server_configs)

    async def get_tools(
        self,
        server_name: Optional[str] = None,
        tool_names: Optional[list[str]] = None,
    ) -> list[BaseTool]:
        """获取指定 MCP Server 的工具列表（带缓存，支持按工具名过滤）"""
        cache_key = server_name or "__all__"

        async with self._lock:
            if cache_key not in self._tools_cache:
                if self._client is None:
                    self._client = self._build_client()
                tools = await self._client.get_tools(server_name=server_name)
                self._tools_cache[cache_key] = tools
                logger.info(
                    f"【MCPService】加载 MCP 工具成功: server={cache_key}, "
                    f"count={len(tools)}"
                )

            cached_tools = self._tools_cache[cache_key]

        if tool_names:
            allowed = set(tool_names)
            filtered = [t for t in cached_tools if t.name in allowed]
            logger.info(
                f"【MCPService】过滤后工具列表: {[t.name for t in filtered]}"
            )
            return filtered

        return list(cached_tools)


# 全局 MCP 服务管理实例
mcp_service = MCPService()
