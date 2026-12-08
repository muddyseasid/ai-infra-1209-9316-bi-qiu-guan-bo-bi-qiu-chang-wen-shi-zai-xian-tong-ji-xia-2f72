"""Largest-remainder quota allocation and sliding-window diversity scatter for squash courts."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_FLOOR
from typing import Any, Iterable, Mapping

from squash_court_rank.wallspeed_div_mixer.contracts import (
    DiversityMixerConfig,
    MixedCourtSlot,
    MixedSlateResult,
    QuotaAllocationPlan,
)


def allocate_largest_remainder_quotas(
    shares: Mapping[str, float],
    total_slots: int,
    available_counts: Mapping[str, int] | None = None,
) -> QuotaAllocationPlan:
    """Allocate integer slot quotas via Hamilton largest-remainder method with exact sum conservation."""
    if total_slots < 0:
        raise ValueError(f"total_slots must be non-negative, got {total_slots}")
    if not shares:
        raise ValueError("shares mapping cannot be empty")
    clean_shares = {k: max(0.0, float(v)) for k, v in shares.items()}
    total_share = sum(clean_shares.values())
    if total_share <= 0.0 or not math.isfinite(total_share):
        raise ValueError("shares must have positive finite sum")

    if available_counts is not None:
        max_possible = sum(max(0, int(available_counts.get(k, 0))) for k in clean_shares)
        effective_slots = min(total_slots, max_possible)
    else:
        effective_slots = total_slots

    dec_total = Decimal(repr(total_share))
    dec_slots = Decimal(effective_slots)
    raw_targets: dict[str, float] = {}
    quotas: dict[str, int] = {}
    remainders: dict[str, float] = {}

    for cat in sorted(clean_shares):
        exact = (Decimal(repr(clean_shares[cat])) / dec_total) * dec_slots
        floored = int(exact.to_integral_value(rounding=ROUND_FLOOR))
        rem = float(exact - Decimal(floored))
        raw_targets[cat] = round(float(exact), 8)
        quotas[cat] = floored
        remainders[cat] = round(rem, 10)

    deficit = effective_slots - sum(quotas.values())
    order = sorted(clean_shares.keys(), key=lambda c: (-remainders[c], c))
    for idx in range(deficit):
        cat = order[idx % len(order)]
        quotas[cat] += 1

    capacity_adjusted = False
    if available_counts is not None:
        # Cap at available capacity per category and redistribute any leftover slots cleanly
        spare_needed = 0
        for cat in sorted(quotas):
            cap = max(0, int(available_counts.get(cat, 0)))
            if quotas[cat] > cap:
                spare_needed += quotas[cat] - cap
                quotas[cat] = cap
                capacity_adjusted = True
        while spare_needed > 0:
            eligible_cats = [
                c for c in sorted(quotas)
                if quotas[c] < max(0, int(available_counts.get(c, 0)))
            ]
            if not eligible_cats:
                break
            eligible_cats.sort(key=lambda c: (-remainders[c], -clean_shares[c], c))
            progressed = False
            for cat in eligible_cats:
                if spare_needed <= 0:
                    break
                cap = max(0, int(available_counts.get(cat, 0)))
                if quotas[cat] < cap:
                    quotas[cat] += 1
                    spare_needed -= 1
                    progressed = True
            if not progressed:
                break

    conserved = sum(quotas.values())
    if conserved != effective_slots:
        raise AssertionError(f"Quota conservation violated: {conserved} != {effective_slots}")

    return QuotaAllocationPlan(
        total_slots=effective_slots,
        raw_targets=raw_targets,
        allocated_quotas=quotas,
        remainders=remainders,
        conserved_sum=conserved,
        capacity_adjusted=capacity_adjusted,
    )


def _field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


class WallSpeedDivMixerService:
    """Scatters ranked courts across wall-speed groups & glass tint while conserving quotas."""

    def __init__(self, config: DiversityMixerConfig | None = None) -> None:
        self.config = config or DiversityMixerConfig(
            wall_speed_quotas={"slow_high_grip": 0.40, "medium_tour": 0.35, "fast_slick": 0.25},
            max_slate_size=6,
            scatter_window_size=3,
        )

    def mix_slate(
        self,
        ranked_courts: Iterable[Any],
        total_slots: int | None = None,
    ) -> MixedSlateResult:
        pool = list(ranked_courts)
        target_k = self.config.max_slate_size if total_slots is None else int(total_slots)
        target_k = max(0, min(target_k, len(pool)))

        avail_counts: dict[str, int] = {cat: 0 for cat in self.config.wall_speed_quotas}
        for c in pool:
            ws = str(_field(c, "wall_speed_class"))
            avail_counts[ws] = avail_counts.get(ws, 0) + 1

        plan = allocate_largest_remainder_quotas(
            self.config.wall_speed_quotas,
            total_slots=target_k,
            available_counts=avail_counts,
        )

        remaining_quota = dict(plan.allocated_quotas)
        remaining_pool = list(pool)
        selected: list[MixedCourtSlot] = []
        win_size = max(1, int(self.config.scatter_window_size))

        while len(selected) < plan.total_slots and remaining_pool:
            recent_window = selected[-(win_size - 1):] if win_size > 1 else []
            last_ws = selected[-1].wall_speed_class if selected else None

            quota_candidates = [
                item for item in remaining_pool
                if remaining_quota.get(str(_field(item, "wall_speed_class")), 0) > 0
            ]
            active_candidates = quota_candidates if quota_candidates else remaining_pool

            best_item = None
            best_tuple: tuple[float, float, str] | None = None
            best_penalty = 0.0
            best_mixed = 0.0

            for cand in active_candidates:
                ws = str(_field(cand, "wall_speed_class"))
                tint = str(_field(cand, "glass_tint_grade"))
                fine = float(_field(cand, "fine_score", 0.0))

                ws_repeats = sum(1 for prev in recent_window if prev.wall_speed_class == ws)
                tint_repeats = sum(1 for prev in recent_window if prev.glass_tint_grade == tint)
                adjacent_extra = 0.12 if (last_ws is not None and ws == last_ws) else 0.0
                penalty = round(
                    ws_repeats * self.config.wallspeed_repeat_penalty
                    + tint_repeats * self.config.tint_repeat_penalty
                    + adjacent_extra,
                    8,
                )
                mixed = round(fine - penalty, 8)
                # Deterministic tie-breaker: higher mixed_score, higher fine_score, lexicographic court_id
                rank_key = (mixed, fine, str(_field(cand, "court_id")))
                if best_tuple is None or (rank_key[0], rank_key[1]) > (best_tuple[0], best_tuple[1]) or (
                    rank_key[0] == best_tuple[0] and rank_key[1] == best_tuple[1] and rank_key[2] < best_tuple[2]
                ):
                    best_tuple = rank_key
                    best_item = cand
                    best_penalty = penalty
                    best_mixed = mixed

            assert best_item is not None
            remaining_pool.remove(best_item)
            ws_chosen = str(_field(best_item, "wall_speed_class"))
            if remaining_quota.get(ws_chosen, 0) > 0:
                remaining_quota[ws_chosen] -= 1

            selected.append(
                MixedCourtSlot(
                    rank_pos=len(selected) + 1,
                    court_id=str(_field(best_item, "court_id")),
                    wall_speed_class=ws_chosen,
                    glass_tint_grade=str(_field(best_item, "glass_tint_grade")),
                    fine_score=float(_field(best_item, "fine_score", 0.0)),
                    scatter_penalty=best_penalty,
                    mixed_score=best_mixed,
                    last_mop_epoch_s=float(_field(best_item, "last_mop_epoch_s", 0.0)),
                    maint_windows=tuple(dict(w) for w in (_field(best_item, "maint_windows", ()) or ())),
                )
            )

        realized: dict[str, int] = {cat: 0 for cat in self.config.wall_speed_quotas}
        max_run = 0
        cur_run = 0
        prev_ws = None
        for slot in selected:
            realized[slot.wall_speed_class] = realized.get(slot.wall_speed_class, 0) + 1
            if slot.wall_speed_class == prev_ws:
                cur_run += 1
            else:
                cur_run = 1
                prev_ws = slot.wall_speed_class
            if cur_run > max_run:
                max_run = cur_run

        return MixedSlateResult(
            slate=tuple(selected),
            quota_plan=plan,
            realized_wallspeed_counts=realized,
            max_consecutive_wallspeed=max_run,
        )
