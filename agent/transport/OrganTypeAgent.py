from dataclasses import dataclass
from typing import AsyncIterable, Optional

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph.state import CompiledStateGraph

from agent.BaseAgent import BaseAgent, parse_agent_response
from agent.prompts import system_prompt_config
from config import config_manager, logger

VALID_ORGAN_TYPES = frozenset({"OLT", "TLT", "AGENCY", "UNKNOWN"})
UNKNOWN_ORGAN_TYPE = "UNKNOWN"

DEFAULT_CONFIDENCE_THRESHOLD = 0.8
CONFIDENCE_THRESHOLD_CONFIG_KEY = "ai.organ-type.confidence-threshold"


@dataclass
class OrganTypeResponse:
    """机构类型识别响应结构"""
    organType: str  # OLT|TLT|AGENCY|UNKNOWN
    confidence: float  # 0-1之间的小数
    reason: str  # 简短原因，30字以内
    suggestReview: bool  # 是否需要审核
    normalizedName: str  # 标准化名称


class OrganTypeAgent(BaseAgent):
    """机构类型识别智能体 (ID: 1005)"""

    def __init__(self, provider: str = "openai"):
        self.provider = provider
        self.llm: Optional[BaseChatModel] = None
        self.agent: Optional[CompiledStateGraph] = None
        self.confidence_threshold: float = float(
            config_manager.get(CONFIDENCE_THRESHOLD_CONFIG_KEY, DEFAULT_CONFIDENCE_THRESHOLD)
        )

    async def init(self):
        """初始化 LLM 与 Agent（不传 response_format，通过提示词约束 JSON 输出）"""
        self.llm = super().init_llm(self.provider)
        self.agent = create_agent(
            model=self.llm,
            tools=[],
        )
        logger.info(
            f"【OrganTypeAgent】初始化完成，confidence_threshold={self.confidence_threshold}"
        )

    def is_streaming(self) -> bool:
        """机构类型识别不支持流式输出"""
        return False

    async def execute(self, question: str, session_id: str, user_token: str) -> AsyncIterable[str]:
        raise NotImplementedError("机构类型识别智能体暂不支持流式输出.")

    def _normalize_response(self, response: OrganTypeResponse, raw_name: str) -> OrganTypeResponse:
        """校验并规范化响应结果：置信度低于阈值或类型非法时强制返回 UNKNOWN 且 suggestReview=True"""
        organ_type = (response.organType or "").strip().upper()
        try:
            confidence = float(response.confidence)
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        reason = (response.reason or "").strip()
        suggest_review = bool(response.suggestReview)
        normalized_name = (response.normalizedName or "").strip() or raw_name

        if organ_type not in VALID_ORGAN_TYPES:
            logger.warning(
                f"【OrganTypeAgent】返回非法机构类型，降级为 UNKNOWN: rawOrganType={organ_type}, name={raw_name}"
            )
            organ_type = UNKNOWN_ORGAN_TYPE
            suggest_review = True
            reason = reason or "识别结果类型非法"

        if confidence < self.confidence_threshold:
            logger.warning(
                f"【OrganTypeAgent】置信度低于阈值({self.confidence_threshold})，强制返回 UNKNOWN: "
                f"name={raw_name}, rawOrganType={organ_type}, confidence={confidence:.4f}"
            )
            organ_type = UNKNOWN_ORGAN_TYPE
            suggest_review = True
            reason = reason or f"置信度低于{self.confidence_threshold}"
        elif organ_type == UNKNOWN_ORGAN_TYPE:
            suggest_review = True

        return OrganTypeResponse(
            organType=organ_type,
            confidence=confidence,
            reason=reason or "识别完成",
            suggestReview=suggest_review,
            normalizedName=normalized_name,
        )

    async def execute_one_shot(self, question: str, session_id: str, user_token: str) -> OrganTypeResponse:
        """执行机构类型识别（非流式）"""
        organ_name = (question or "").strip()
        if not organ_name:
            return OrganTypeResponse(
                organType=UNKNOWN_ORGAN_TYPE,
                confidence=0.0,
                reason="机构名称为空",
                suggestReview=True,
                normalizedName="",
            )

        if self.agent is None:
            await self.init()

        prompts = [
            SystemMessage(content=system_prompt_config.chat_organ_type_message),
            HumanMessage(content=organ_name),
        ]
        logger.debug(f"【OrganTypeAgent】开始识别机构类型: session_id={session_id}, name={organ_name}")
        result = await self.agent.ainvoke({"messages": prompts})
        parsed = parse_agent_response(result, OrganTypeResponse)
        if parsed is None:
            raise ValueError("LLM 未返回有效的机构类型识别结果")

        response = self._normalize_response(parsed, organ_name)
        logger.info(
            f"【OrganTypeAgent】识别完成: session_id={session_id}, name={organ_name}, "
            f"organType={response.organType}, confidence={response.confidence:.4f}, "
            f"suggestReview={response.suggestReview}, normalizedName={response.normalizedName}"
        )
        return response

    def id(self) -> int:
        """返回智能体唯一 ID"""
        return 1005

    async def session_detail(self, user_id: int, session_id: str) -> list:
        raise NotImplementedError("暂不提供实现.")

    async def delete_session(self, session_id: str):
        raise NotImplementedError("暂不提供实现.")


# 全局机构类型识别智能体实例
organ_type_agent = OrganTypeAgent()
