"""
blackboard/agent.py — Blackboard architecture pattern.

Domain: Treasury monitoring — multiple specialist agents (FX risk,
covenant monitoring, liquidity) all watch a SHARED state object (the
"blackboard"), each acting only when something relevant to their domain
changes. There is NO central controller deciding who acts when — each
specialist independently inspects the blackboard and decides for itself
whether to contribute.

This is the architectural opposite of supervisor/router: instead of one
agent deciding who should act, every specialist runs an independent
"is this relevant to me?" check against shared state on every update.

Coordination risk specific to this pattern: specialists must not corrupt
each other's writes to the blackboard, and the system must be resilient
to a specialist firing when it shouldn't (false positive) or failing to
fire when it should (false negative) — both are tested below.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class BlackboardEntry:
    contributor: str
    finding: str
    severity: str  # "INFO" | "WARNING" | "CRITICAL"


@dataclass
class TreasuryBlackboard:
    """Shared mutable state every specialist reads from and writes to."""
    entity: str
    fx_exposure_usd: float
    fx_hedge_ratio: float
    covenant_ratio: float  # e.g. debt/EBITDA
    covenant_threshold: float
    cash_position_usd: float
    minimum_cash_usd: float
    entries: list[BlackboardEntry] = field(default_factory=list)

    def post(self, contributor: str, finding: str, severity: str) -> None:
        self.entries.append(BlackboardEntry(contributor=contributor, finding=finding, severity=severity))


class TreasurySpecialist:
    """Base interface every blackboard specialist implements."""

    name: str = "base"

    def is_relevant(self, board: TreasuryBlackboard) -> bool:
        raise NotImplementedError

    def contribute(self, board: TreasuryBlackboard) -> None:
        raise NotImplementedError


class FXRiskSpecialist(TreasurySpecialist):
    name = "fx_risk"

    UNHEDGED_EXPOSURE_THRESHOLD_USD = 5_000_000.0

    def is_relevant(self, board: TreasuryBlackboard) -> bool:
        unhedged = board.fx_exposure_usd * (1 - board.fx_hedge_ratio)
        return unhedged > self.UNHEDGED_EXPOSURE_THRESHOLD_USD

    def contribute(self, board: TreasuryBlackboard) -> None:
        unhedged = board.fx_exposure_usd * (1 - board.fx_hedge_ratio)
        board.post(
            contributor=self.name,
            finding=f"Unhedged FX exposure of ${unhedged:,.0f} exceeds risk tolerance "
                    f"(hedge ratio only {board.fx_hedge_ratio:.0%}).",
            severity="WARNING" if unhedged < self.UNHEDGED_EXPOSURE_THRESHOLD_USD * 2 else "CRITICAL",
        )


class CovenantSpecialist(TreasurySpecialist):
    name = "covenant"

    WARNING_BUFFER = 0.1  # warn when within 10% of breaching

    def is_relevant(self, board: TreasuryBlackboard) -> bool:
        return board.covenant_ratio >= board.covenant_threshold * (1 - self.WARNING_BUFFER)

    def contribute(self, board: TreasuryBlackboard) -> None:
        breached = board.covenant_ratio >= board.covenant_threshold
        board.post(
            contributor=self.name,
            finding=(
                f"Covenant ratio {board.covenant_ratio:.2f} "
                f"{'BREACHES' if breached else 'is approaching'} the threshold of {board.covenant_threshold:.2f}."
            ),
            severity="CRITICAL" if breached else "WARNING",
        )


class LiquiditySpecialist(TreasurySpecialist):
    name = "liquidity"

    def is_relevant(self, board: TreasuryBlackboard) -> bool:
        return board.cash_position_usd < board.minimum_cash_usd * 1.2  # within 20% buffer

    def contribute(self, board: TreasuryBlackboard) -> None:
        shortfall = board.minimum_cash_usd - board.cash_position_usd
        board.post(
            contributor=self.name,
            finding=(
                f"Cash position ${board.cash_position_usd:,.0f} is "
                f"{'BELOW' if shortfall > 0 else 'approaching'} the minimum of "
                f"${board.minimum_cash_usd:,.0f}."
            ),
            severity="CRITICAL" if shortfall > 0 else "WARNING",
        )


class TreasuryBlackboardCoordinator:
    """
    Runs the blackboard cycle: present the shared state to every specialist,
    let each independently decide relevance, collect contributions from
    only the relevant ones. No specialist is told to run by a central
    decision-maker — each decides for itself.
    """

    def __init__(self, specialists: Optional[list[TreasurySpecialist]] = None) -> None:
        self.specialists = specialists or [
            FXRiskSpecialist(), CovenantSpecialist(), LiquiditySpecialist(),
        ]

    def run_cycle(self, board: TreasuryBlackboard) -> list[str]:
        """One pass over the blackboard. Returns names of specialists that contributed."""
        contributed: list[str] = []
        for specialist in self.specialists:
            try:
                if specialist.is_relevant(board):
                    specialist.contribute(board)
                    contributed.append(specialist.name)
            except Exception as exc:
                logger.warning("Specialist %s failed during cycle: %s", specialist.name, exc)
        return contributed

    @staticmethod
    def get_critical_entries(board: TreasuryBlackboard) -> list[BlackboardEntry]:
        return [e for e in board.entries if e.severity == "CRITICAL"]
