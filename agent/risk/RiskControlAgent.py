from dataclasses import dataclass
from enum import Enum
from typing import AsyncIterable, Optional

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph.state import CompiledStateGraph

from agent.BaseAgent import BaseAgent, parse_agent_response
from agent.prompts import system_prompt_config
from config import logger


class RiskLevel(str, Enum):
    """风险等级枚举"""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@dataclass
class RiskControlResponse:
    """登录风控评估响应结构"""
    riskLevel: RiskLevel
    needCaptcha: bool
    reason: str


class RiskControlAgent(BaseAgent):
    """登录风控智能体 (ID: 1001)"""

    def __init__(self, provider: str = "openai"):
        self.provider = provider
        self.llm: Optional[BaseChatModel] = None
        self.agent: Optional[CompiledStateGraph] = None

    async def init(self):
        """初始化 LLM 与 Agent"""
        self.llm = super().init_llm(self.provider)
        self.agent = create_agent(
            model=self.llm,
            tools=[],
            response_format=RiskControlResponse,
        )
        logger.info("【RiskControlAgent】初始化完成")

    def is_streaming(self) -> bool:
        """登录风控不支持流式输出"""
        return False

    async def execute(self, question: str, session_id: str, user_token: str) -> AsyncIterable[str]:
        raise NotImplementedError("登录风控智能体暂不支持流式输出.")

    async def execute_one_shot(self, question: str, session_id: str, user_token: str) -> RiskControlResponse:
        """执行登录风控评估（非流式）"""
        if self.agent is None:
            await self.init()

        prompts = [
            SystemMessage(content=system_prompt_config.chat_risk_message),
            HumanMessage(content=question),
        ]
        logger.debug(f"【RiskControlAgent】开始风控评估: session_id={session_id}")
        result = await self.agent.ainvoke({"messages": prompts})
        response = parse_agent_response(result, RiskControlResponse)
        logger.info(
            f"【RiskControlAgent】评估完成: session_id={session_id}, "
            f"riskLevel={response.riskLevel}, needCaptcha={response.needCaptcha}"
        )
        return response

    def id(self) -> int:
        """返回智能体唯一 ID"""
        return 1001

    async def session_detail(self, user_id: int, session_id: str) -> list:
        raise NotImplementedError("暂不提供实现.")

    async def delete_session(self, session_id: str):
        raise NotImplementedError("暂不提供实现.")


# 全局登录风控智能体实例
risk_control_agent = RiskControlAgent()
