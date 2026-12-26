from dataclasses import dataclass
from typing import AsyncIterable, Optional

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph.state import CompiledStateGraph

from agent.BaseAgent import BaseAgent, parse_agent_response
from agent.mcp import mcp_service
from agent.prompts import system_prompt_config
from agent.risk.RiskControlAgent import RiskLevel
from config import logger


@dataclass
class RefreshTokenRiskResponse:
    """登录风险响应"""
    riskLevel: RiskLevel
    riskScore: float
    reason: str


class RefreshTokenRiskControlAgent(BaseAgent):
    """Token 刷新风控智能体 (ID: 1002)"""

    # 仅加载 IP 定位与距离测量工具
    REQUIRED_MCP_TOOLS = ["maps_ip_location", "maps_distance"]

    def __init__(self, provider: str = "openai"):
        self.provider = provider
        self.llm: Optional[BaseChatModel] = None
        self.agent: Optional[CompiledStateGraph] = None

    async def init(self):
        """初始化 LLM、高德 MCP 工具与 Agent"""
        self.llm = super().init_llm(self.provider)
        mcp_tools = await mcp_service.get_tools(
            server_name="amap_mcp",
            tool_names=self.REQUIRED_MCP_TOOLS,
        )
        self.agent = create_agent(
            model=self.llm,
            tools=mcp_tools,
        )
        logger.info("【RefreshTokenRiskControlAgent】初始化完成")

    def is_streaming(self) -> bool:
        """Token 刷新风控不支持流式输出"""
        return False

    async def execute(self, question: str, session_id: str, user_token: str) -> AsyncIterable[str]:
        raise NotImplementedError("Token 刷新风控智能体暂不支持流式输出.")

    async def execute_one_shot(
        self, question: str, session_id: str, user_token: str
    ) -> RefreshTokenRiskResponse:
        """执行 Token 刷新风控评估（非流式）"""
        if self.agent is None:
            await self.init()

        prompts = [
            SystemMessage(content=system_prompt_config.chat_refresh_token_risk_message),
            HumanMessage(content=question),
        ]
        logger.debug(f"【RefreshTokenRiskControlAgent】开始风控评估: session_id={session_id}")
        result = await self.agent.ainvoke({"messages": prompts})
        response = parse_agent_response(result, RefreshTokenRiskResponse)
        logger.info(
            f"【RefreshTokenRiskControlAgent】评估完成: session_id={session_id}, "
            f"riskLevel={response.riskLevel}, riskScore={response.riskScore}"
        )
        return response

    def id(self) -> int:
        """返回智能体唯一 ID"""
        return 1002

    async def session_detail(self, user_id: int, session_id: str) -> list:
        raise NotImplementedError("暂不提供实现.")

    async def delete_session(self, session_id: str):
        raise NotImplementedError("暂不提供实现.")


# 全局 Token 刷新风控智能体实例
refresh_token_risk_control_agent = RefreshTokenRiskControlAgent()
