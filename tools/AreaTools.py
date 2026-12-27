from dataclasses import asdict
from typing import List, Optional
from urllib.parse import quote

from langchain_core.tools import tool

from config import config_manager, logger
from tools.result import AreaInfo
from util import HttpClientUtil
from util.NacosServiceSelector import NacosServiceSelector

BASE_SERVICE_KEY = "cc.services.base"


def _to_int(value) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _parse_area_list(raw_list) -> List[AreaInfo]:
    if not isinstance(raw_list, list):
        return []
    areas: List[AreaInfo] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        areas.append(
            AreaInfo(
                id=_to_int(item.get("id")),
                parentId=_to_int(item.get("parentId")),
                name=item.get("name"),
                areaCode=item.get("areaCode"),
                cityCode=item.get("cityCode"),
                mergerName=item.get("mergerName"),
                shortName=item.get("shortName"),
                zipCode=item.get("zipCode"),
                level=_to_int(item.get("level")),
                lng=item.get("lng"),
                lat=item.get("lat"),
                pinyin=item.get("pinyin"),
                first=item.get("first"),
            )
        )
    return areas


@tool
def query_area_by_merger_name(mergerName: str) -> List[dict]:
    """
    根据行政区域合并名称模糊查询区域信息列表（如："北京,东城"、"广东,东莞"、"东城"）。
    返回匹配的行政区域列表，包含 id（区域ID）、parentId（父级行政ID）、level（0:省级 1:市级 2:区县级）、mergerName、shortName 等字段。
    """
    service_name = config_manager.get(BASE_SERVICE_KEY, "chain-cloud-ms-base")
    encoded_name = quote(mergerName.strip(), safe="")
    url = NacosServiceSelector.get_url(service_name, f"/area/mergerName/{encoded_name}")
    if not url:
        logger.error(f"【AreaTools】未找到可用服务实例: {service_name}")
        return []

    logger.debug(f"【AreaTools】按合并名称查询区域: mergerName={mergerName}, url={url}")
    data = HttpClientUtil.get(url=url, token="", fallback=lambda: [])
    areas = _parse_area_list(data)
    return [asdict(area) for area in areas]


@tool
def query_area_by_short_name(shortName: str) -> List[dict]:
    """
    根据行政区域简称查询区域信息列表（如："上海"、"北京"、"杭州"、"深圳"）。
    返回匹配的行政区域列表，包含 id（区域ID）、parentId（父级行政ID）、level（0:省级 1:市级 2:区县级）、mergerName、shortName 等字段。
    """
    service_name = config_manager.get(BASE_SERVICE_KEY, "chain-cloud-ms-base")
    encoded_name = quote(shortName.strip(), safe="")
    url = NacosServiceSelector.get_url(service_name, f"/area/shortName/{encoded_name}")
    if not url:
        logger.error(f"【AreaTools】未找到可用服务实例: {service_name}")
        return []

    logger.debug(f"【AreaTools】按简称查询区域: shortName={shortName}, url={url}")
    data = HttpClientUtil.get(url=url, token="", fallback=lambda: [])
    areas = _parse_area_list(data)
    return [asdict(area) for area in areas]
