from dataclasses import asdict
from datetime import datetime
from typing import Optional

from langchain_core.tools import tool

from config import config_manager, logger
from tools.result import CarriageDTO
from util import HttpClientUtil
from util.NacosServiceSelector import NacosServiceSelector

CARRIAGE_SERVICE_KEY = "cc.services.carriage"


def _to_int(value) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _to_float(value) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _to_datetime(value) -> Optional[datetime]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue
    return None


def _parse_carriage_dto(data: dict) -> CarriageDTO:
    return CarriageDTO(
        id=_to_int(data.get("id")),
        templateType=_to_int(data.get("templateType")),
        transportType=_to_int(data.get("transportType")),
        associatedCityList=data.get("associatedCityList"),
        firstWeight=_to_float(data.get("firstWeight")),
        continuousWeight=_to_float(data.get("continuousWeight")),
        lightThrowingCoefficient=_to_int(data.get("lightThrowingCoefficient")),
        expense=_to_float(data.get("expense")),
        computeWeight=_to_float(data.get("computeWeight")),
        created=_to_datetime(data.get("created")),
        updated=_to_datetime(data.get("updated")),
    )


@tool
def compute_carriage(
    senderCityId: int,
    receiverCityId: int,
    weight: float,
    measureLong: Optional[int] = None,
    measureWidth: Optional[int] = None,
    measureHigh: Optional[int] = None,
) -> dict:
    """
    调用运费微服务精确计算包裹运费。
    参数说明：
    - senderCityId: 寄件城市ID（市级，level=1 的区域 id，必填）
    - receiverCityId: 收件城市ID（市级，level=1 的区域 id，必填）
    - weight: 包裹重量，单位 kg（必填，范围 0.1~9999）
    - measureLong: 包裹长度，单位 cm（可选，范围 1~999）
    - measureWidth: 包裹宽度，单位 cm（可选，范围 1~999）
    - measureHigh: 包裹高度，单位 cm（可选，范围 1~999）
    返回运费模板及计算结果（expense、computeWeight、firstWeight、continuousWeight、lightThrowingCoefficient、templateType 等）。
    """
    service_name = config_manager.get(CARRIAGE_SERVICE_KEY, "chain-cloud-ms-carriage")
    url = NacosServiceSelector.get_url(service_name, "/carriages/compute")
    if not url:
        logger.error(f"【CarriageTools】未找到可用服务实例: {service_name}")
        return {"error": f"未找到可用运费服务实例: {service_name}"}

    payload = {
        "senderCityId": senderCityId,
        "receiverCityId": receiverCityId,
        "weight": weight,
    }
    if measureLong is not None:
        payload["measureLong"] = measureLong
    if measureWidth is not None:
        payload["measureWidth"] = measureWidth
    if measureHigh is not None:
        payload["measureHigh"] = measureHigh

    logger.debug(f"【CarriageTools】调用运费计算接口: url={url}, payload={payload}")
    try:
        data = HttpClientUtil.post(url=url, token="", json=payload)
        if not isinstance(data, dict):
            return {"error": f"运费计算服务返回非预期结果: {data}"}
        dto = _parse_carriage_dto(data)
        result = asdict(dto)
        if isinstance(result.get("created"), datetime):
            result["created"] = result["created"].strftime("%Y-%m-%d %H:%M:%S")
        if isinstance(result.get("updated"), datetime):
            result["updated"] = result["updated"].strftime("%Y-%m-%d %H:%M:%S")
        return result
    except Exception as e:
        logger.error(f"【CarriageTools】调用运费计算接口失败: {e}")
        return {"error": f"运费计算失败: {e}"}
