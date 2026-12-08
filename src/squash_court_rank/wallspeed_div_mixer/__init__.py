"""Sliding-window diversity scatter across wall-speed & glass tint with largest-remainder quotas."""

from squash_court_rank.wallspeed_div_mixer.contracts import (
    DiversityMixerConfig,
    MixedCourtSlot,
    MixedSlateResult,
    QuotaAllocationPlan,
)
from squash_court_rank.wallspeed_div_mixer.service import (
    WallSpeedDivMixerService,
    allocate_largest_remainder_quotas,
)

__all__ = [
    "DiversityMixerConfig",
    "MixedCourtSlot",
    "MixedSlateResult",
    "QuotaAllocationPlan",
    "WallSpeedDivMixerService",
    "allocate_largest_remainder_quotas",
]
