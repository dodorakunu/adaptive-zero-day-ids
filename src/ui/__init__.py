"""Operator dashboard & UI service module (M09)."""

from src.ui.dashboard_service import RISK_TIER_ORDER, DashboardService, classify_risk_tier

__all__ = ["DashboardService", "RISK_TIER_ORDER", "classify_risk_tier"]
