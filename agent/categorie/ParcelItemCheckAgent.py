import asyncio
from dataclasses import dataclass
from typing import AsyncIterable, Optional

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph.state import CompiledStateGraph

from agent.BaseAgent import BaseAgent, parse_agent_response
from agent.categorie.CategoryPredictor import PredictResult, category_predictor
from agent.prompts import system_prompt_config
from config import config_manager, logger

# 禁寄物品类目常量
PROHIBITED_CATEGORY_ID = 1020
PROHIBITED_CATEGORY_NAME = "禁寄物品"

# 方案 A：高风险及禁寄类目（易碎品、液体膏体粉末、带电物品、禁寄物品）始终交由 LLM 复核
LLM_REVIEW_CATEGORY_IDS = frozenset({1017, 1018, 1019, 1020})

# BERT 置信度阈值默认配置
DEFAULT_BERT_CONFIDENCE_THRESHOLD = 0.90
CONFIDENCE_THRESHOLD_CONFIG_KEY = "ai.parcel-item-check.bert-confidence-threshold"


@dataclass
class ParcelItemCheckResponse:
    """包裹物品校验响应结构"""
    itemName: str
    categoryId: int
    categoryName: str
    isProhibited: bool
    reason: str


class ParcelItemCheckAgent(BaseAgent):
    """包裹物品校验智能体 (ID: 1004)，结合 BERT 快路径与 LLM 语义复核"""

    def __init__(self, provider: str = "openai"):
        self.provider = provider
        self.llm: Optional[BaseChatModel] = None
        self.agent: Optional[CompiledStateGraph] = None
        self.bert_confidence_threshold: float = float(
            config_manager.get(CONFIDENCE_THRESHOLD_CONFIG_KEY, DEFAULT_BERT_CONFIDENCE_THRESHOLD)
        )

    async def init(self):
        """初始化 LLM 与 Agent（不使用 response_format，通过提示词约束 JSON 输出）"""
        self.llm = super().init_llm(self.provider)
        self.agent = create_agent(
            model=self.llm,
            tools=[],
        )
        logger.info(
            f"【ParcelItemCheckAgent】初始化完成，bert_confidence_threshold={self.bert_confidence_threshold}"
        )

    def is_streaming(self) -> bool:
        """包裹物品校验不支持流式输出"""
        return False

    async def execute(self, question: str, session_id: str, user_token: str) -> AsyncIterable[str]:
        raise NotImplementedError("包裹物品校验智能体暂不支持流式输出.")

    def _can_fast_return_from_bert(self, bert_result: PredictResult) -> bool:
        """判断是否满足 BERT 快路径直出条件（仅普通类目 1001~1016 且置信度达标）"""
        return (
            bert_result.confidence >= self.bert_confidence_threshold
            and bert_result.category_id not in LLM_REVIEW_CATEGORY_IDS
        )

    def _normalize_response(self, response: ParcelItemCheckResponse, item_name: str) -> ParcelItemCheckResponse:
        """校验并统一响应字段与类目表/禁寄规则的一致性"""
        normalized_item_name = (response.itemName or "").strip() or item_name
        category_id = int(response.categoryId)
        is_prohibited = bool(response.isProhibited)

        # 禁寄判定与类目 1020 双向强一致
        if is_prohibited or category_id == PROHIBITED_CATEGORY_ID:
            category_id = PROHIBITED_CATEGORY_ID
            category_name = PROHIBITED_CATEGORY_NAME
            is_prohibited = True
        else:
            category_name = category_predictor.category_map.get(category_id, response.categoryName)
            is_prohibited = False

        reason = (response.reason or "").strip() or f"归类为{category_name}"
        return ParcelItemCheckResponse(
            itemName=normalized_item_name,
            categoryId=category_id,
            categoryName=category_name,
            isProhibited=is_prohibited,
            reason=reason,
        )

    def _build_response_from_bert(
        self,
        item_name: str,
        bert_result: PredictResult,
        degraded: bool = False,
    ) -> ParcelItemCheckResponse:
        """将 BERT 预测结果组装为标准响应结构"""
        is_prohibited = bert_result.category_id == PROHIBITED_CATEGORY_ID
        if degraded:
            reason = (
                f"LLM复核异常，降级采用BERT识别结果（置信度{bert_result.confidence:.2%}），"
                f"归类为{bert_result.category_name}"
            )
        else:
            reason = f"属于{bert_result.category_name}（BERT高置信度识别：{bert_result.confidence:.2%}）"

        return self._normalize_response(
            ParcelItemCheckResponse(
                itemName=item_name,
                categoryId=bert_result.category_id,
                categoryName=bert_result.category_name,
                isProhibited=is_prohibited,
                reason=reason,
            ),
            item_name,
        )

    async def execute_one_shot(self, question: str, session_id: str, user_token: str) -> ParcelItemCheckResponse:
        """执行包裹物品校验（非流式）：BERT 前置推理 + 方案 A 路由 + LLM 复核"""
        item_name = (question or "").strip()
        if not item_name:
            raise ValueError("物品名称不能为空")

        logger.debug(f"【ParcelItemCheckAgent】开始物品校验: session_id={session_id}, item={item_name}")

        # 1. BERT 本地模型前置推理（放到工作线程，避免阻塞事件循环）
        bert_result: Optional[PredictResult] = None
        try:
            bert_result = await asyncio.to_thread(category_predictor.predict, item_name)
            logger.debug(
                f"【ParcelItemCheckAgent】BERT预测完成: item={item_name}, "
                f"categoryId={bert_result.category_id}, categoryName={bert_result.category_name}, "
                f"confidence={bert_result.confidence:.4f}"
            )
        except Exception as e:
            logger.error(f"【ParcelItemCheckAgent】BERT推理异常，转交LLM处理: item={item_name}, error={e}")

        # 2. 方案 A 路由判断：普通类目高置信度直接由 BERT 返回
        if bert_result is not None and self._can_fast_return_from_bert(bert_result):
            response = self._build_response_from_bert(item_name, bert_result)
            logger.info(
                f"【ParcelItemCheckAgent】命中BERT快路径: session_id={session_id}, "
                f"item={item_name}, categoryId={response.categoryId}, "
                f"categoryName={response.categoryName}, confidence={bert_result.confidence:.4f}"
            )
            return response

        # 3. 低置信度、风险/禁寄类目或 BERT 异常时，交由 LLM 深度复核（直接传入用户输入的物品名称）
        if self.agent is None:
            await self.init()

        prompts = [
            SystemMessage(content=system_prompt_config.chat_parcel_item_check_message),
            HumanMessage(content=item_name),
        ]

        try:
            logger.debug(f"【ParcelItemCheckAgent】进入LLM复核: session_id={session_id}, item={item_name}")
            result = await self.agent.ainvoke({"messages": prompts})
            parsed = parse_agent_response(result, ParcelItemCheckResponse)
            if parsed is None:
                raise ValueError("LLM 未返回有效响应结果")
            response = self._normalize_response(parsed, item_name)
            logger.info(
                f"【ParcelItemCheckAgent】LLM复核完成: session_id={session_id}, "
                f"item={item_name}, categoryId={response.categoryId}, "
                f"categoryName={response.categoryName}, isProhibited={response.isProhibited}"
            )
            return response
        except Exception as e:
            logger.error(f"【ParcelItemCheckAgent】LLM复核异常: session_id={session_id}, item={item_name}, error={e}")
            if bert_result is not None:
                fallback = self._build_response_from_bert(item_name, bert_result, degraded=True)
                logger.warning(
                    f"【ParcelItemCheckAgent】已降级返回BERT结果: session_id={session_id}, "
                    f"categoryId={fallback.categoryId}, categoryName={fallback.categoryName}"
                )
                return fallback
            raise

    def id(self) -> int:
        """返回智能体唯一 ID"""
        return 1004

    async def session_detail(self, user_id: int, session_id: str) -> list:
        raise NotImplementedError("暂不提供实现.")

    async def delete_session(self, session_id: str):
        raise NotImplementedError("暂不提供实现.")


# 全局包裹物品校验智能体实例
parcel_item_check_agent = ParcelItemCheckAgent()
