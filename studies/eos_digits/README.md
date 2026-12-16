# Precise decimal digits of the Omega EOS kernels (double vs xpmath ff, ff_fast)

Figure: `figures/GB300/eos_digits_boxplot.{png,pdf}`. Arithmetic error of the kernels only (binary128 evaluation of the same
algorithm on the same stored double inputs), not model error. Style follows `~/qcdloop/error_analysis/float/plot_xpmath_coeff1_real.py`.

Pipeline (details and findings in `results/GB300/eos_digits/`):

1. GPU node (seconds): `scripts/16_run_eos_digits_0steps.sh` -> `$RUNS/xd_base0`, `xd_ff0`, `xd_ff_fast0`
   (config `configs/qu240_final_state_0steps_pressmid.yml` = the 0-step config + `PressureMid` in FinalState).
   Note: "0 steps" still executes one time step (omega.log: "Time step 0 complete"); FinalState holds the state after it.
2. `studies/eos_digits/build_ref.sh` (once per architecture), then on the GB300 node (CPU work, netCDF4 venv):
   `stage1_eos_digits.py` -> `$WORK/eos_digits/eos_digits.npz` (+ `_meta.json`; not in git).
3. Any node: `eos_digits_report.py` (CSV, lowest-digit points, host-test comparison) and `plot_eos_digits.py` (figure).

See the header of `stage1_eos_digits.py` for the command lines.
