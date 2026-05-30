# Black Hole Imaging Using Event Horizon Telescope Data

Educational EHT-style image reconstruction for M87* using `eht-imaging` (`ehtim`) and calibrated uvfits data.

This project is intended for learning, experimentation, and validation practice. It is not a publication-grade EHT imaging pipeline. A credible scientific result requires independent pipelines, uncertainty quantification, imaging parameter surveys, calibration audits, and consistency checks across observing days/bands/calibration versions.

## What The Script Does

- Loads EHT uvfits data into an `ehtim` `Obsdata`.
- Builds a Gaussian prior image.
- Runs a three-stage regularized maximum likelihood imaging pipeline.
- Keeps TV regularization disabled by default because `ehtim` 1.2.x can produce NaN TV gradients on this dataset.
- Supports phase-only, amplitude+phase, or no self-calibration.
- Saves intermediate Stage 1, Stage 2, and Stage 3 images.
- Saves final FITS/PNG products, validation plots, a CSV validation table, metadata JSON, gain tables, and a full terminal log.

## Installation

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install ehtim numpy scipy matplotlib
```

Expected data layout:

```text
data_eht_m87_2018/
  uvfits/
    *.uvfits
```

## Basic Run

```powershell
python eht_m87_imaging.py --flux_jy 1.1
```

Outputs are written to a timestamped subfolder under `outputs/` by default. Use `--no_run_subdir` only when you intentionally want to overwrite a fixed output folder.

The default self-calibration mode is phase-only:

```powershell
python eht_m87_imaging.py --flux_jy 1.1 --selfcal_mode phase
```

This is more conservative than amplitude+phase self-calibration because it preserves the original amplitude scale better. To reproduce a more aggressive run, use:

```powershell
python eht_m87_imaging.py --flux_jy 1.1 --selfcal_mode both
```

Quick pipeline check:

```powershell
python eht_m87_imaging.py --flux_jy 1.1 --smoke_test --selfcal_mode none
```

## Important Options

```powershell
--selfcal_mode phase|both|none
--save_intermediate / --no_save_intermediate
--validate_original / --no_validate_original
--blur_frac_beam 0.5
--stage1_reg "gs=1.0"
--stage2_reg "gs=0.1,l1w=0.01"
--stage3_reg "gs=0.03,l1w=0.005"
--reg_preset current|smooth|very_smooth|no_sparse
--compare_baselines / --no-compare_baselines
--baseline_ring_diameter_uas 40
--baseline_ring_width_uas 10
--prior_jitter_frac 0.25
--random_seed 0
--npix 128
--fov_uas 160
--prior_fwhm_uas 40
--flux_jy 1.1
```

TV regularizers are blocked unless you pass `--allow_tv`, because this version of the script is designed to avoid the observed `J: nan` / `ABNORMAL` failure path.

## Validation Philosophy

Raw visibility phase is not the main validation target for EHT-style imaging because it is sensitive to station-based phase errors. Closure phase and log closure amplitude are more calibration-robust, so the script now saves explicit closure residual plots and reports chi-square for:

- visibility amplitude
- closure phase
- log closure amplitude

The script compares the final image against:

- the final self-calibrated observation
- the original observation before self-calibration

This distinction matters. A model can fit self-calibrated data well while still disagreeing with the original data if self-calibration had to make large gain changes.

## Output Files

Each run folder contains:

- `run.log`: full terminal output
- `run_metadata.json`: parameters, stage results, self-cal results, validation summary
- `*_recon.fits`: final reconstruction
- `*_recon.png`: display-blurred final reconstruction
- `*_validation_table.csv`: summary table with flux, peak, chi-square values, centroid, rough ring diameter, compactness, and dynamic range
- `intermediate/`: prior and stage images
- `plots/`: amplitude and closure residual plots for original and final observations
- `selfcal_tables/`: saved gain tables when self-calibration is enabled

## Suggested Parameter Sweeps

For scientifically stronger work, do not trust a single reconstruction. Run parameter sweeps and look for stable morphology and stable validation metrics.

Manual ranges to try:

```text
flux_jy:          1.0, 1.1, 1.2, 1.3
prior_fwhm_uas:   30, 40, 50, 60
fov_uas:          120, 160, 200
npix:             64, 128, 256
selfcal_mode:     phase, both, none
reg_preset:       smooth, no_sparse, very_smooth
```

Judge runs by closure metrics, original-vs-selfcal agreement, morphology stability, and whether the reconstruction remains consistent across multiple uvfits files.

Automated sweep:

```powershell
python eht_m87_imaging.py --sweep --outdir outputs_sweeps --max_uvfits 3 --max_sweep_runs 24 --sweep_flux_jy 1.0,1.1,1.2,1.3 --sweep_prior_fwhm_uas 30,40,50,60 --sweep_fov_uas 120,160,200 --sweep_selfcal_modes phase,both,none --sweep_reg_presets smooth,no_sparse,very_smooth --sweep_npix 64,128
```

Fast sweep smoke test:

```powershell
python eht_m87_imaging.py --sweep --smoke_test --sweep_flux_jy 1.1 --sweep_prior_fwhm_uas 40 --sweep_fov_uas 160 --sweep_selfcal_modes none --sweep_reg_presets no_sparse --sweep_npix 32 --max_sweep_runs 1 --max_uvfits 1
```

Prior-jitter restarts:

```powershell
python eht_m87_imaging.py --sweep --n_restarts 3 --prior_jitter_frac 0.25 --max_sweep_runs 12 --sweep_flux_jy 1.1 --sweep_prior_fwhm_uas 40 --sweep_fov_uas 160 --sweep_selfcal_modes phase --sweep_reg_presets smooth,no_sparse
```

Sweep folders include:

- `sweep_summary.csv`
- `sweep_summary_ranked.csv`
- `sweep_stability_summary.csv`
- `sweep_metadata.json`
- `academic_results_report.md`
- per-run logs, metadata, plots, FITS products, and validation tables

## Reproducible Academic Report

Sweep mode writes `academic_results_report.md` by default. The report includes:

- exact command used
- software versions
- input uvfits file names
- parameter grid
- best-run selection criteria
- top-ranked validation table
- stability summary across uvfits files/restarts
- representative output paths
- failure cases
- limitations

Disable it with:

```powershell
python eht_m87_imaging.py --sweep --no-academic_report
```

## Data And Reference Images

The `data_eht_m87_2018/uvfits` files are the interferometric measurement data used to reconstruct images. They are not reference images. Academic credibility comes from reconstructing the image repeatedly from multiple uvfits files and showing that the same broad morphology survives.

You do not need "more reference images" to run the validation in this project. You need to use more of the uvfits files you already downloaded. Increase `--max_uvfits` in sweep mode to test multiple observing days, bands, and calibration versions:

```powershell
python eht_m87_imaging.py --sweep --max_uvfits 6 --max_sweep_runs 36 --sweep_flux_jy 1.0,1.1,1.2,1.3 --sweep_prior_fwhm_uas 30,40,50,60 --sweep_fov_uas 120,160,200 --sweep_selfcal_modes phase,both,none --sweep_reg_presets smooth,no_sparse,very_smooth --sweep_npix 128
```

For a report or presentation, you may compare your reconstruction qualitatively against the published EHT image, but do not use the published image as training data or as a pixel-by-pixel target. It is an external scientific reference, not an input to this reconstruction pipeline.

## Scientific Checklist

A reconstruction is more credible when:

- Closure phase and log closure amplitude chi-square values are near 1.
- The original-observation amplitude chi-square is not wildly worse than the self-calibrated amplitude chi-square.
- Amplitude gains are modest; extreme gains mean self-calibration may be absorbing model error.
- The ring/crescent morphology survives changes in flux, prior size, FOV, regularization, self-cal mode, and uvfits file.
- The result beats simple Gaussian and ring baselines, not just visually but in the validation table.
- The inferred ring diameter is plausible and stable across runs.
- Intermediate images show a gradual reconstruction, not one stage inventing all structure abruptly.

## References

- `eht-imaging`: https://github.com/achael/eht-imaging
- EHT Collaboration data portal: https://eventhorizontelescope.org/for-astronomers/data
- EHT M87* first image papers: https://eventhorizontelescope.org/science
