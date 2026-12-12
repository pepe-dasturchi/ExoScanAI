"""Unit tests for EXO-SCAN ML labeling policy, star-grouped splitting, models, and metrics."""

from __future__ import annotations

import math
import random
import tempfile
import unittest
from pathlib import Path

from ml.data.labeling import (
    EXCLUDED_LEAKAGE_COLUMNS,
    TABULAR_PHYSICAL_FEATURES,
    KoiRecord,
    map_koi_disposition_to_label,
)
from ml.data.splitting import stratified_group_split
from ml.evaluation.metrics import (
    evaluate_predictions,
    select_threshold_on_validation,
)
from ml.models.cnn_1d import OneDCNNModel
from ml.models.logistic_regression import LogisticRegressionModel
from ml.models.random_forest import RandomForestModel
from ml.models.tabular_preprocess import TabularFeatureTransformer
from ml.models.xgboost_model import XGBoostModel
from ml.preprocessing.cnn_representations import build_cnn_lightcurve_views


def _make_fixture_kois(n_stars: int = 36) -> list[KoiRecord]:
    rng = random.Random(123)
    records: list[KoiRecord] = []
    for s in range(n_stars):
        kepid = 1000000 + s
        is_pos = (s % 3 == 0)
        n_kois = 2 if s % 4 == 0 else 1
        for k_idx in range(n_kois):
            snr = rng.uniform(25.0, 60.0) if is_pos else rng.uniform(8.0, 22.0)
            impact = rng.uniform(0.05, 0.5) if is_pos else rng.uniform(0.65, 1.05)
            depth = rng.uniform(300.0, 2500.0) if is_pos else rng.uniform(4000.0, 20000.0)
            records.append(
                KoiRecord(
                    kepoi_name=f"K{s:05d}.0{k_idx + 1}",
                    kepid=kepid,
                    koi_disposition="CONFIRMED" if is_pos else "FALSE POSITIVE",
                    label=1 if is_pos else 0,
                    koi_period=rng.uniform(1.5, 12.0),
                    koi_time0bk=131.5,
                    koi_duration=rng.uniform(1.8, 4.5),
                    koi_depth=depth,
                    koi_model_snr=snr,
                    koi_impact=impact,
                    koi_ror=math.sqrt(depth / 1e6),
                    koi_dor=rng.uniform(5.0, 25.0),
                    koi_steff=rng.uniform(4800.0, 6200.0),
                    koi_slogg=4.4,
                    koi_srad=1.0,
                    koi_kepmag=13.5,
                )
            )
    return records


class TestMlFramework(unittest.TestCase):
    def test_labeling_policy_and_leakage_exclusion(self) -> None:
        self.assertEqual(map_koi_disposition_to_label("CONFIRMED"), 1)
        self.assertEqual(map_koi_disposition_to_label("FALSE POSITIVE"), 0)
        self.assertIsNone(map_koi_disposition_to_label("CANDIDATE"))
        for col in EXCLUDED_LEAKAGE_COLUMNS:
            self.assertNotIn(col, TABULAR_PHYSICAL_FEATURES)

    def test_star_grouped_split_prevents_leakage(self) -> None:
        records = _make_fixture_kois(36)
        splits = stratified_group_split(records, seed=42)
        summary = splits.summary()
        self.assertEqual(summary["star_overlap_train_val"], 0)
        self.assertEqual(summary["star_overlap_train_test"], 0)
        self.assertEqual(summary["star_overlap_val_test"], 0)
        self.assertGreater(summary["train"]["total_kois"], 0)
        self.assertGreater(summary["val"]["total_kois"], 0)
        self.assertGreater(summary["test"]["total_kois"], 0)

    def test_all_four_models_train_evaluate_and_save(self) -> None:
        records = _make_fixture_kois(42)
        splits = stratified_group_split(records, seed=7)
        tf = TabularFeatureTransformer().fit(splits.train)
        x_tr = tf.transform(splits.train, standardize=True)
        x_va = tf.transform(splits.val, standardize=True)
        x_te = tf.transform(splits.test, standardize=True)
        y_tr = [r.label for r in splits.train]
        y_va = [r.label for r in splits.val]
        y_te = [r.label for r in splits.test]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            lr = LogisticRegressionModel(c_reg=1.0, max_iter=200).fit(x_tr, y_tr)
            lr_scores = lr.predict_scores(x_te)
            lr_thr = select_threshold_on_validation(y_va, lr.predict_scores(x_va))
            lr_eval = evaluate_predictions(y_true=y_te, y_scores=lr_scores, threshold=lr_thr)
            lr.save(tmp_dir / "lr.json")
            self.assertTrue((tmp_dir / "lr.json").exists())
            lr_loaded = LogisticRegressionModel.load(tmp_dir / "lr.json")
            for a, b in zip(lr_scores, lr_loaded.predict_scores(x_te)):
                self.assertAlmostEqual(a, b, places=6)
            self.assertGreater(lr_eval["pr_auc"], 0.5)
            self.assertIn("pr_auc", lr_eval["uncertainty_ci95"])

            rf = RandomForestModel(n_estimators=15, max_depth=4).fit(x_tr, y_tr)
            rf_scores = rf.predict_scores(x_te)
            rf_thr = select_threshold_on_validation(y_va, rf.predict_scores(x_va))
            rf_eval = evaluate_predictions(y_true=y_te, y_scores=rf_scores, threshold=rf_thr)
            rf.save(tmp_dir / "rf.json")
            self.assertTrue((tmp_dir / "rf.json").exists())
            rf_loaded = RandomForestModel.load(tmp_dir / "rf.json")
            for a, b in zip(rf_scores, rf_loaded.predict_scores(x_te)):
                self.assertAlmostEqual(a, b, places=6)
            self.assertGreater(rf_eval["pr_auc"], 0.5)

            xgb = XGBoostModel(n_estimators=15, max_depth=3).fit(x_tr, y_tr)
            xgb_scores = xgb.predict_scores(x_te)
            xgb_thr = select_threshold_on_validation(y_va, xgb.predict_scores(x_va))
            xgb_eval = evaluate_predictions(y_true=y_te, y_scores=xgb_scores, threshold=xgb_thr)
            xgb.save(tmp_dir / "xgb.json")
            self.assertTrue((tmp_dir / "xgb.json").exists())
            xgb_loaded = XGBoostModel.load(tmp_dir / "xgb.json")
            for a, b in zip(xgb_scores, xgb_loaded.predict_scores(x_te)):
                self.assertAlmostEqual(a, b, places=6)
            self.assertGreater(xgb_eval["pr_auc"], 0.5)

            def _make_view(label: int) -> list[list[float]]:
                t = [i * 0.02 for i in range(200)]
                f = []
                for ti in t:
                    ph = ((ti + 1.0) % 2.0) / 2.0 - 0.5
                    in_tr = abs(ph) < 0.06
                    if label == 1:
                        f.append(0.996 if in_tr else 1.0)
                    else:
                        sec = abs(abs(ph) - 0.5) < 0.05
                        f.append(0.985 if abs(ph) < 0.03 else (0.992 if sec else 1.0))
                return build_cnn_lightcurve_views(
                    time=t,
                    detrended_flux=f,
                    period_days=2.0,
                    epoch_bkjd=0.0,
                    duration_hours=2.8,
                    view_length=32,
                )

            x_tr_c = [_make_view(r.label) for r in splits.train]
            x_va_c = [_make_view(r.label) for r in splits.val]
            x_te_c = [_make_view(r.label) for r in splits.test]

            cnn = OneDCNNModel(epochs=18, lr=0.02).fit(x_tr_c, y_tr)
            cnn_scores = cnn.predict_scores(x_te_c)
            cnn_thr = select_threshold_on_validation(y_va, cnn.predict_scores(x_va_c))
            cnn_eval = evaluate_predictions(y_true=y_te, y_scores=cnn_scores, threshold=cnn_thr)
            cnn.save(tmp_dir / "cnn.json")
            self.assertTrue((tmp_dir / "cnn.json").exists())
            cnn_loaded = OneDCNNModel.load(tmp_dir / "cnn.json")
            for a, b in zip(cnn_scores, cnn_loaded.predict_scores(x_te_c)):
                self.assertAlmostEqual(a, b, places=5)
            self.assertGreater(cnn_eval["pr_auc"], 0.5)

            tf_path = tmp_dir / "tabular_transformer.json"
            tf.save(tf_path)
            tf_loaded = TabularFeatureTransformer.load(tf_path)
            partial_dict = {"koi_period": 5.0, "koi_depth": 500.0, "koi_model_snr": None}
            x_part, imputed_list = tf_loaded.transform_feature_dicts([partial_dict], standardize=False)
            self.assertEqual(len(x_part), 1)
            self.assertIn("koi_model_snr", imputed_list[0])
            self.assertNotIn("koi_period", imputed_list[0])
            snr_idx = tf_loaded.feature_names.index("koi_model_snr")
            self.assertEqual(x_part[0][snr_idx], tf_loaded.medians[snr_idx])

            rf_unc = rf.predict_scores_with_uncertainty(x_te[:2], threshold=rf_thr)
            self.assertEqual(len(rf_unc), 2)
            self.assertIn("ensemble_std", rf_unc[0])
            self.assertIn("ensemble_ci95", rf_unc[0])
            self.assertEqual(len(rf_unc[0]["ensemble_ci95"]), 2)
            self.assertGreaterEqual(rf_unc[0]["ensemble_agreement"], 0.0)
            self.assertLessEqual(rf_unc[0]["ensemble_agreement"], 1.0)

    def test_canonical_cnn_spec_and_channel_validation(self) -> None:
        from ml.preprocessing.cnn_representations import (
            CANONICAL_CNN_PREPROCESSING_SPEC,
            validate_cnn_channels,
        )

        self.assertEqual(CANONICAL_CNN_PREPROCESSING_SPEC["view_length"], 64)
        valid = [[0.0] * 64 for _ in range(3)]
        checked = validate_cnn_channels(valid)
        self.assertEqual(len(checked), 3)
        self.assertEqual(len(checked[0]), 64)

        with self.assertRaises(ValueError):
            validate_cnn_channels([[0.0] * 64, [0.0] * 64])
        with self.assertRaises(ValueError):
            validate_cnn_channels([[0.0] * 10 for _ in range(3)])
        with self.assertRaises(ValueError):
            bad = [[0.0] * 64 for _ in range(3)]
            bad[0][5] = float("nan")
            validate_cnn_channels(bad)

    def test_bls_feature_schema_and_channel2_sparse_interpolation(self) -> None:
        from ml.data.labeling import BLS_PHOTOMETRIC_FEATURES
        from ml.evaluation.metrics import apply_platt_calibrator, fit_platt_calibrator

        self.assertEqual(len(BLS_PHOTOMETRIC_FEATURES), 9)
        self.assertNotIn("koi_impact", BLS_PHOTOMETRIC_FEATURES)
        self.assertNotIn("koi_model_snr", BLS_PHOTOMETRIC_FEATURES)
        self.assertNotIn("koi_kepmag", BLS_PHOTOMETRIC_FEATURES)
        self.assertIn("koi_ror", BLS_PHOTOMETRIC_FEATURES)
        self.assertIn("duty_cycle", BLS_PHOTOMETRIC_FEATURES)

        # Sparse observations where some odd/even bins lack samples must interpolate smoothly, not jump to +-1.0
        time = [0.0, 2.0, 4.0, 6.0, 8.0, 1.0, 3.0, 5.0, 7.0]
        flux = [1.0, 0.99, 1.0, 1.0, 1.0, 1.0, 0.99, 1.0, 1.0]
        channels = build_cnn_lightcurve_views(
            time=time,
            detrended_flux=flux,
            period_days=2.0,
            epoch_bkjd=0.0,
            duration_hours=2.4,
            view_length=32,
        )
        self.assertEqual(len(channels[2]), 32)
        self.assertTrue(all(math.isfinite(v) and abs(v) <= 2.5 for v in channels[2]))
        self.assertEqual(channels[2][0], 0.0)

        coef, intercept = fit_platt_calibrator([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        cal_probs = apply_platt_calibrator([0.1, 0.9], coef, intercept)
        self.assertLess(cal_probs[0], cal_probs[1])


if __name__ == "__main__":
    unittest.main()
