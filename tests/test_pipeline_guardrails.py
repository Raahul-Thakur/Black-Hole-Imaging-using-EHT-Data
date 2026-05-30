import argparse
import csv
from pathlib import Path

import pytest

import eht_m87_imaging as pipeline


def base_args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        uvfits="",
        uvfits_pattern="",
        data_root=str(tmp_path),
        outdir=str(tmp_path / "outputs"),
        sweep=True,
        scientific_sweep=False,
        sweep_flux_jy="1.0,1.1",
        sweep_prior_fwhm_uas="30,40",
        sweep_fov_uas="120,160",
        sweep_selfcal_modes="phase,none",
        sweep_reg_presets="smooth,no_sparse",
        sweep_npix="64,128",
        max_sweep_runs=6,
        max_uvfits=2,
        n_restarts=1,
        academic_report=True,
        require_project_venv=False,
    )


def test_selected_uvfits_rejects_missing_explicit_path(tmp_path: Path):
    args = base_args(tmp_path)
    args.uvfits = str(tmp_path / "missing.uvfits")

    with pytest.raises(FileNotFoundError):
        pipeline.selected_uvfits_for_run(args, tmp_path)


def test_empty_summary_csv_still_has_headers(tmp_path: Path):
    csv_path = tmp_path / "empty.csv"

    pipeline.write_summary_csv(csv_path, [], ["a", "b"])

    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows == [["a", "b"]]


def test_all_failed_sweep_outputs_are_marked_failed(tmp_path: Path):
    args = base_args(tmp_path)
    uvfits = [tmp_path / "fake.uvfits"]
    configs = [(uvfits[0], 1.0, 40.0, 160.0, "phase", "smooth", 64, 0)]
    failures = [{"run_dir": "run001", "uvfits": "fake.uvfits", "error": "Missing: ehtim"}]

    rows_sorted, stability_rows, report_path = pipeline.write_sweep_outputs(
        tmp_path,
        args,
        uvfits,
        configs,
        rows=[],
        failures=failures,
    )

    assert rows_sorted == []
    assert stability_rows == []
    metadata = pipeline.json.loads((tmp_path / "sweep_metadata.json").read_text(encoding="utf-8"))
    assert metadata["n_success"] == 0
    assert metadata["scientific_status"] == "FAILED"
    assert (tmp_path / "sweep_summary_ranked.csv").exists()
    assert report_path is not None
    report = report_path.read_text(encoding="utf-8")
    assert "Scientific status: FAILED" in report
    assert "No scientific validation can be performed" in report


def test_stratified_limit_spreads_capped_sweep_across_dimensions(tmp_path: Path):
    uvfits = [tmp_path / "a.uvfits", tmp_path / "b.uvfits"]
    configs = list(
        pipeline.itertools.product(
            uvfits,
            [1.0, 1.1],
            [30.0, 40.0],
            [120.0, 160.0],
            ["phase", "none"],
            ["smooth", "no_sparse"],
            [64],
            [0],
        )
    )

    selected = pipeline.stratified_limit_configs(configs, 8)

    assert len(selected) == 8
    assert len({Path(c[0]).name for c in selected}) > 1
    assert len({c[1] for c in selected}) > 1
    assert len({c[4] for c in selected}) > 1
    assert len({c[5] for c in selected}) > 1


def test_successful_run_summary_metadata_shape(tmp_path: Path):
    metadata = {
        "parameters": {
            "flux_jy": 1.1,
            "prior_fwhm_uas": 40,
            "fov_uas": 160,
            "npix": 128,
            "selfcal_mode": "phase",
            "reg_preset": "smooth",
            "restart_index": 0,
        },
        "selfcal_results": [
            {
                "applied_mode": "phase",
                "gain_summary": {
                    "gain_amp_min": 0.9,
                    "gain_amp_median": 1.0,
                    "gain_amp_max": 1.2,
                    "gain_amp_p05": 0.92,
                    "gain_amp_p95": 1.1,
                    "n_extreme_gain_values": 0,
                    "gain_phase_std_deg": 12.0,
                },
            }
        ],
        "validation": {
            "artifact_verification": {"core_artifacts_ok": True, "required_plots_ok": True},
            "original_obs_unblurred_image": {
                "table_row": {
                    "chi2_amp": 1.4,
                    "chi2_cphase": 1.1,
                    "chi2_logcamp": 1.2,
                    "estimated_ring_diameter_uas": 41,
                    "ring_width_uas": 12,
                    "central_depression_ratio": 0.4,
                    "azimuthal_asymmetry": 1.5,
                    "centroid_ra_uas": 1,
                    "centroid_dec_uas": 2,
                    "centroid_offset_uas": 2.236,
                    "compact90_radius_uas": 35,
                    "clumpiness_score": 0.2,
                    "dynamic_range_peak_to_outer_rms": 100,
                    "total_flux_jy": 1.1,
                    "peak_jy_per_pixel": 0.02,
                }
            },
            "final_selfcal_obs_unblurred_image": {
                "table_row": {
                    "chi2_amp": 1.2,
                    "chi2_cphase": 1.0,
                    "chi2_logcamp": 1.1,
                }
            },
            "baseline_models": {
                "gaussian": {
                    "original_obs_chisq": {"amp": 3, "cphase": 4, "logcamp": 5},
                    "reconstruction_beats_baseline_closure": True,
                },
                "ring": {
                    "original_obs_chisq": {"amp": 2, "cphase": 3, "logcamp": 4},
                    "reconstruction_beats_baseline_closure": True,
                },
                "crescent": {
                    "original_obs_chisq": {"amp": 2, "cphase": 2, "logcamp": 3},
                    "reconstruction_beats_baseline_closure": True,
                },
                "blurred_prior": {
                    "original_obs_chisq": {"amp": 4, "cphase": 5, "logcamp": 6},
                },
            },
        },
    }

    row = pipeline.summarize_run_for_sweep(metadata, tmp_path / "fake.uvfits", tmp_path / "run")

    for column in pipeline.SWEEP_SUMMARY_COLUMNS:
        assert column in row
    assert row["artifacts_ok"] is True
    assert row["required_plots_ok"] is True
    assert row["beats_gaussian_closure"] is True
    assert row["scientific_score"] < 5
