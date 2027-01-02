from agent.BaseAgent import BaseAgent
from agent.carriage.ComputeCarriageAgent import compute_carriage_agent
from agent.categorie.ParcelItemCheckAgent import parcel_item_check_agent
from agent.risk.RiskControlAgent import risk_control_agent
from agent.risk.RefreshTokenRiskControlAgent import refresh_token_risk_control_agent
from agent.transport.OrganTypeAgent import organ_type_agent

# 智能体id 与 对应的智能体实例
AGENTS: dict[int, BaseAgent] = {
    risk_control_agent.id(): risk_control_agent,
    refresh_token_risk_control_agent.id(): refresh_token_risk_control_agent,
    compute_carriage_agent.id(): compute_carriage_agent,
    parcel_item_check_agent.id(): parcel_item_check_agent,
    organ_type_agent.id(): organ_type_agent,
}
