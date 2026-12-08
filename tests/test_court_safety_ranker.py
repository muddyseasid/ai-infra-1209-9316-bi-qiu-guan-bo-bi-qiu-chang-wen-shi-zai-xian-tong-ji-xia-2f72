"""Unit tests for court_safety_ranker stability, calibration, OOD rejection, and batch invariance."""

from __future__ import annotations

import math
import unittest

from squash_court_rank.court_safety_ranker import (
    CourtSafetyRankerService,
    SafetyRankerConfig,
    decimal_softmax_oracle,
    helmholtz_free_energy,
    stable_logsumexp,
    stable_softmax,
)


class TestCourtSafetyRanker(unittest.TestCase):
    """Validates shifted Softmax, ECE temperature scaling, Helmholtz OOD, and batch invariance."""

    def _vec(
        self,
        cid: str,
        rebound_z: float = 0.2,
        dew_z: float = 0.8,
        hum_z: float = -0.3,
        fric_z: float = 0.5,
        raw_dew: float = 5.5,
        l2: float = 1.05,
        base_logit: float = 2.2,
    ) -> dict:
        return {
            "court_id": cid,
            "wall_speed_class": "medium_tour",
            "glass_tint_grade": "clear_anti_glare",
            "rebound_z": rebound_z,
            "dew_margin_z": dew_z,
            "humidity_z": hum_z,
            "friction_z": fric_z,
            "raw_dew_margin_c": raw_dew,
            "raw_humidity_pct": 46.0,
            "ball_dot_match": 0.94,
            "skill_alignment": 0.90,
            "base_relevance_logit": base_logit,
            "last_mop_epoch_s": 1765110000.0,
            "maint_windows": [],
            "telemetry_l2_norm": l2,
        }

    def test_extreme_logits_vs_decimal_oracle(self) -> None:
        extreme = [500.0, 498.5, -500.0]
        probs = stable_softmax(extreme, temperature=1.25)
        oracle = decimal_softmax_oracle(extreme, temperature=1.25)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        for p, ref in zip(probs, oracle):
            self.assertLess(abs(p - ref), 1e-6)

        neg_extreme = [-500.0, -499.0, -501.0]
        probs_neg = stable_softmax(neg_extreme, temperature=1.0)
        oracle_neg = decimal_softmax_oracle(neg_extreme, temperature=1.0)
        for p, ref in zip(probs_neg, oracle_neg):
            self.assertLess(abs(p - ref), 1e-6)

    def test_all_masked_logsumexp_and_softmax_safe(self) -> None:
        lse = stable_logsumexp([10.0, -5.0, 2.0], valid_mask=[False, False, False])
        self.assertTrue(math.isinf(lse) and lse < 0)
        probs = stable_softmax([10.0, -5.0, 2.0], valid_mask=[False, False, False])
        self.assertEqual(probs, (0.0, 0.0, 0.0))

    def test_temperature_calibration_and_ood_rejection(self) -> None:
        ranker = CourtSafetyRankerService(
            SafetyRankerConfig(
                config_hash="h-cal",
                temperature_scale=1.32,
                ood_energy_threshold=-0.85,
                min_dew_margin_c=1.5,
            )
        )
        # Overconfident uncalibrated probes -> optimal temperature > 1 lowers ECE and NLL
        probes = [
            {"logits": [4.5, 0.1, -2.0], "label": 1},
            {"logits": [4.0, 0.4, -1.5], "label": 0},
            {"logits": [0.2, 4.2, -1.0], "label": 0},
            {"logits": [0.3, 3.9, -1.2], "label": 1},
            {"logits": [-1.0, 0.2, 4.1], "label": 2},
            {"logits": [3.6, 1.5, -0.5], "label": 1},
        ]
        cal = ranker.fit_temperature_scaler(probes)
        self.assertGreater(cal.fitted_temperature, 1.0)
        self.assertLessEqual(cal.nll_after, cal.nll_before)
        self.assertLess(cal.ece_after, cal.ece_before)

        # Normal vs condensation OOD court vs flat-energy OOD court
        in_dist = ranker.score_single_court(self._vec("GL-SAFE", raw_dew=6.0, base_logit=2.4))
        ood_cond = ranker.score_single_court(
            self._vec("GL-FOG", rebound_z=-0.5, dew_z=-2.5, hum_z=3.0, fric_z=-2.0, raw_dew=0.3, l2=4.9, base_logit=-3.0)
        )
        ood_flat = ranker.score_single_court(
            self._vec("GL-FLAT", rebound_z=-0.2, dew_z=0.5, hum_z=-0.2, fric_z=0.1, raw_dew=4.0, l2=0.6, base_logit=-5.0)
        )
        self.assertFalse(in_dist.ood_rejected)
        self.assertTrue(ood_cond.ood_rejected)
        self.assertTrue(ood_flat.ood_rejected)
        self.assertGreater(ood_flat.helmholtz_energy, in_dist.helmholtz_energy)
        self.assertTrue(any("OOD_ENERGY_EXCEEDED" in r for r in ood_flat.ood_reasons))
        self.assertTrue(any("OOD_CONDENSATION_RISK" in r for r in ood_cond.ood_reasons))

    def test_helmholtz_energy_increases_for_flat_low_confidence_logits(self) -> None:
        e_confident = helmholtz_free_energy([3.5, 0.4, -1.5], temperature=1.3)
        e_uncertain = helmholtz_free_energy([-0.5, -0.7, -0.8], temperature=1.3)
        self.assertLess(e_confident, e_uncertain)

    def test_batch_invariance_with_padding_mask(self) -> None:
        ranker = CourtSafetyRankerService(SafetyRankerConfig(config_hash="h-batch"))
        v1 = self._vec("C-A", base_logit=2.6)
        v2 = self._vec("C-B", rebound_z=-0.6, dew_z=0.2, base_logit=1.1)
        v3 = self._vec("C-C", rebound_z=1.1, dew_z=1.5, base_logit=2.9)

        solo_1 = ranker.score_single_court(v1)
        solo_2 = ranker.score_single_court(v2)
        solo_3 = ranker.score_single_court(v3)

        batched = ranker.score_padded_batch(
            padded_vectors=[[v1, None, None], [v2, v3, None]],
            valid_mask=[[True, False, False], [True, True, False]],
        )
        self.assertIsNone(batched[0][1])
        self.assertIsNone(batched[1][2])
        for solo, b in [(solo_1, batched[0][0]), (solo_2, batched[1][0]), (solo_3, batched[1][1])]:
            assert b is not None
            self.assertLess(abs(solo.fine_score - b.fine_score), 1e-12)
            self.assertLess(abs(solo.helmholtz_energy - b.helmholtz_energy), 1e-12)
            for p_s, p_b in zip(solo.calibrated_probs, b.calibrated_probs):
                self.assertLess(abs(p_s - p_b), 1e-12)

    def test_config_hash_invalidation_rebuilds_cache(self) -> None:
        ranker = CourtSafetyRankerService(SafetyRankerConfig(config_hash="hash-v1", temperature_scale=1.2))
        initial_builds = ranker.cache_rebuild_count
        ranker.rank_candidates([self._vec("C1")])
        self.assertEqual(ranker.cache_rebuild_count, initial_builds)
        ranker.invalidate_for_config(SafetyRankerConfig(config_hash="hash-v2", temperature_scale=2.0))
        self.assertEqual(ranker.cache_rebuild_count, initial_builds + 1)
        res = ranker.rank_candidates([self._vec("C1")])
        self.assertEqual(res.config_hash, "hash-v2")


if __name__ == "__main__":
    unittest.main()
