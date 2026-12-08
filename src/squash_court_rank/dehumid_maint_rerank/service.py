"""Half-open UTC [start, end) maintenance window exclusion and glass-wipe freshness reranker."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from squash_court_rank.dehumid_maint_rerank.contracts import (
    DehumidPolicyConfig,
    DehumidRerankResult,
    DehumidWindowSpec,
    ExcludedMaintCourt,
    FinalCourtSlot,
)


def to_utc_epoch(raw_ts: str) -> tuple[str, float]:
    """Convert ISO-8601 UTC or offset timestamp to canonical UTC ISO string and epoch seconds."""
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise ValueError("Timestamp cannot be empty")
    dt = datetime.fromisoformat(raw_ts.strip())
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), dt.timestamp()


def intervals_overlap_half_open(
    a_start: float,
    a_end: float,
    b_start: float,
    b_end: float,
) -> bool:
    """Return True iff half-open intervals [a_start, a_end) and [b_start, b_end) intersect."""
    if a_end <= a_start or b_end <= b_start:
        return False
    return a_start < b_end and b_start < a_end


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


class DehumidMaintRerankService:
    """Excludes courts in [start, end) dehumidification windows and applies wipe-freshness decay."""

    def __init__(self, policy_config: DehumidPolicyConfig | None = None) -> None:
        self._config = policy_config or DehumidPolicyConfig(config_hash="seed-default")
        self._compiled_windows_by_hash: dict[str, list[tuple[DehumidWindowSpec, float, float]]] = {}
        self._rebuild_count = 0
        self._ensure_schedule_cache()

    @property
    def active_config(self) -> DehumidPolicyConfig:
        return self._config

    @property
    def cache_rebuild_count(self) -> int:
        return self._rebuild_count

    def _ensure_schedule_cache(self) -> bool:
        h = self._config.config_hash
        if h in self._compiled_windows_by_hash:
            return False
        self._compiled_windows_by_hash.clear()
        compiled: list[tuple[DehumidWindowSpec, float, float]] = []
        for win in self._config.global_dehumid_windows:
            _, s_ep = to_utc_epoch(win.start_utc)
            _, e_ep = to_utc_epoch(win.end_utc)
            compiled.append((win, s_ep, e_ep))
        self._compiled_windows_by_hash[h] = compiled
        self._rebuild_count += 1
        return True

    def invalidate_for_config(self, new_config: DehumidPolicyConfig) -> None:
        """Drop stale global HVAC maintenance schedule cache upon upstream config_hash change."""
        if new_config.config_hash != self._config.config_hash:
            self._compiled_windows_by_hash.clear()
        self._config = new_config
        self._ensure_schedule_cache()

    def rerank_with_windows(
        self,
        mixed_slots: Iterable[Any],
        requested_slot_start_utc: str,
        slot_duration_min: int,
        court_wings: Mapping[str, str] | None = None,
    ) -> DehumidRerankResult:
        if slot_duration_min <= 0:
            raise ValueError(f"slot_duration_min must be positive, got {slot_duration_min}")
        rebuilt = self._ensure_schedule_cache()
        req_start_iso, req_start_ep = to_utc_epoch(requested_slot_start_utc)
        req_end_ep = req_start_ep + float(slot_duration_min) * 60.0
        req_end_iso = datetime.fromtimestamp(req_end_ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        wing_map = dict(court_wings or {})
        global_compiled = self._compiled_windows_by_hash[self._config.config_hash]
        decay = max(0.0, float(self._config.freshness_decay_per_hour))

        survivors: list[FinalCourtSlot] = []
        excluded: list[ExcludedMaintCourt] = []

        for slot in mixed_slots:
            cid = str(_attr(slot, "court_id"))
            wing = wing_map.get(cid, str(_attr(slot, "court_wing", "")))

            # Collect both court-local and matching global HVAC windows
            windows_to_check: list[tuple[str, str, str, float, float, str]] = []
            for local_win in _attr(slot, "maint_windows", ()) or ():
                s_iso, s_ep = to_utc_epoch(str(local_win["start_utc"]))
                e_iso, e_ep = to_utc_epoch(str(local_win["end_utc"]))
                windows_to_check.append(
                    (
                        str(local_win.get("window_id", f"{cid}-LOCAL")),
                        s_iso,
                        e_iso,
                        s_ep,
                        e_ep,
                        str(local_win.get("reason", "court_dehumid")),
                    )
                )
            for g_win, gs_ep, ge_ep in global_compiled:
                if g_win.court_wing in ("*", "all", wing):
                    windows_to_check.append(
                        (
                            g_win.window_id,
                            g_win.start_utc,
                            g_win.end_utc,
                            gs_ep,
                            ge_ep,
                            g_win.reason,
                        )
                    )

            blocking = None
            for wid, w_start_iso, w_end_iso, ws_ep, we_ep, reason in windows_to_check:
                if intervals_overlap_half_open(req_start_ep, req_end_ep, ws_ep, we_ep):
                    blocking = (wid, w_start_iso, w_end_iso, reason)
                    break

            if blocking is not None:
                wid, w_start_iso, w_end_iso, reason = blocking
                excluded.append(
                    ExcludedMaintCourt(
                        court_id=cid,
                        window_id=wid,
                        window_start_utc=w_start_iso,
                        window_end_utc=w_end_iso,
                        reason_code="EXCLUDED_DEHUMID_WINDOW",
                        detail=(
                            f"Slot [{req_start_iso}, {req_end_iso}) overlaps "
                            f"[{w_start_iso}, {w_end_iso}) ({reason})"
                        ),
                    )
                )
                continue

            last_mop_ep = float(_attr(slot, "last_mop_epoch_s", req_start_ep))
            hours_since = max(0.0, (req_start_ep - last_mop_ep) / 3600.0)
            freshness = math.exp(-decay * hours_since)
            mixed_score = float(_attr(slot, "mixed_score", 0.0))
            final_score = round(mixed_score * (0.85 + 0.15 * freshness), 8)

            survivors.append(
                FinalCourtSlot(
                    final_rank=0,
                    court_id=cid,
                    wall_speed_class=str(_attr(slot, "wall_speed_class")),
                    glass_tint_grade=str(_attr(slot, "glass_tint_grade")),
                    mixed_score=round(mixed_score, 8),
                    freshness_factor=round(freshness, 8),
                    final_score=final_score,
                    hours_since_mop=round(hours_since, 4),
                    config_hash=self._config.config_hash,
                )
            )

        survivors.sort(key=lambda item: (-item.final_score, item.court_id))
        numbered = tuple(
            FinalCourtSlot(
                final_rank=idx + 1,
                court_id=s.court_id,
                wall_speed_class=s.wall_speed_class,
                glass_tint_grade=s.glass_tint_grade,
                mixed_score=s.mixed_score,
                freshness_factor=s.freshness_factor,
                final_score=s.final_score,
                hours_since_mop=s.hours_since_mop,
                config_hash=s.config_hash,
            )
            for idx, s in enumerate(survivors)
        )

        return DehumidRerankResult(
            final_slate=numbered,
            excluded_courts=tuple(excluded),
            config_hash=self._config.config_hash,
            schedule_cache_rebuilt=rebuilt,
            requested_slot_start_utc=req_start_iso,
            requested_slot_end_utc=req_end_iso,
        )
