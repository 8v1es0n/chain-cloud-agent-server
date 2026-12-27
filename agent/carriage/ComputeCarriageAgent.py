from dataclasses import dataclass
from typing import AsyncIterable, Optional

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph.state import CompiledStateGraph

from agent.BaseAgent import BaseAgent, parse_agent_response
from agent.prompts import system_prompt_config
from config import logger
from tools import compute_carriage, query_area_by_merger_name, query_area_by_short_name


@dataclass
class ComputeCarriageResponse:
    """AI 算运费响应结构（无法计算时数值字段可为空，info 返回提示说明）"""
    computeWeight: Optional[float] = None
    continuousWeight: Optional[float] = None
    expense: Optional[float] = None
    firstWeight: Optional[float] = None
    lightThrowingCoefficient: Optional[int] = None
    info: str = ""


class ComputeCarriageAgent(BaseAgent):
    """AI 算运费智能体 (ID: 1003)"""

    def __init__(self, provider: str = "openai"):
        self.provider = provider
        self.llm: Optional[BaseChatModel] = None
        self.agent: Optional[CompiledStateGraph] = None

    async def init(self):
        """初始化 LLM 与 Agent，绑定城市识别和运费计算工具"""
        self.llm = super().init_llm(self.provider)
        self.agent = create_agent(
            model=self.llm,
            tools=[
                query_area_by_merger_name,
                query_area_by_short_name,
                compute_carriage,
            ],
        )
        logger.info("【ComputeCarriageAgent】初始化完成")

    def is_streaming(self) -> bool:
        """AI 算运费不支持流式输出"""
        return False

    async def execute(self, question: str, session_id: str, user_token: str) -> AsyncIterable[str]:
        raise NotImplementedError("AI 算运费智能体暂不支持流式输出.")

    async def execute_one_shot(self, question: str, session_id: str, user_token: str) -> ComputeCarriageResponse:
        """执行 AI 运费计算（非流式）"""
        if self.agent is None:
            await self.init()

        prompts = [
            SystemMessage(content=system_prompt_config.chat_compute_message),
            HumanMessage(content=question),
        ]
        logger.debug(f"【ComputeCarriageAgent】开始算运费: session_id={session_id}, question={question}")
        result = await self.agent.ainvoke({"messages": prompts})
        response = parse_agent_response(result, ComputeCarriageResponse)
        logger.info(
            f"【ComputeCarriageAgent】计算完成: session_id={session_id}, "
            f"expense={response.expense}, computeWeight={response.computeWeight}, info={response.info}"
        )
        return response

    def id(self) -> int:
        """返回智能体唯一 ID"""
        return 1003

    async def session_detail(self, user_id: int, session_id: str) -> list:
        raise NotImplementedError("暂不提供实现.")

    async def delete_session(self, session_id: str):
        raise NotImplementedError("暂不提供实现.")


# 全局 AI 算运费智能体实例
compute_carriage_agent = ComputeCarriageAgent()
