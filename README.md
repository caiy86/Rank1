# RoBERTa GLUE Minimal Runner

This repository provides a minimal, hand-controlled RoBERTa-base + GLUE training setup with three optimizers.

## Files
- `run_roberta_glue.py` runs one task + optimizer + seed and writes a single JSON with full training history.
- `run.sh` is the only batch runner and dispatches multiple runs serially.
- `plot.ipynb` reads JSON results and plots training curves + final metrics.
- `results/` stores per-run results and checkpoints.

## Dependencies
Minimum packages:
- `torch`
- `transformers`
- `datasets`
- `evaluate`
- `accelerate`
- `pandas`
- `matplotlib`
- `tqdm`

## Accelerate setup
Configure once:
```bash
accelerate config
```

Single-GPU / CPU run uses:
```bash
accelerate launch run_roberta_glue.py ...
```

Multi-GPU run:
```bash
accelerate launch run_roberta_glue.py --device auto ...
```

## Single run example
```bash
accelerate launch run_roberta_glue.py \
  --task sst2 \
  --model-name FacebookAI/roberta-base \
  --optimizer rank1ema \
  --lr 2e-5 \
  --batch-size 16 \
  --max-length 128 \
  --epochs 5 \
  --seed 0 \
  --device auto \
  --output results/sst2__rank1ema__seed0/result.json
```

## run.sh modes
Single task + optimizer:
```bash
MODE=single TASK=sst2 OPTIMIZER=rank1ema SEED=0 ./run.sh
```

Single task + all optimizers:
```bash
MODE=task_all_optimizers TASK=sst2 SEEDS="42" ./run.sh
```

All tasks + all optimizers:
```bash
MODE=all_tasks SEEDS="0 1 2" ./run.sh
```

## Checkpoints and resume
- Checkpoints are saved under `results/{task}__{optimizer}__seed{seed}/checkpoint.pt`.
- A matching config file is stored in `results/{task}__{optimizer}__seed{seed}/checkpoint_config.json`.
- Checkpoints overwrite the previous one (only the latest is kept).
- To resume, set `RESUME=1` in `run.sh`, or pass `--resume` to `run_roberta_glue.py`.

Example resume:
```bash
RESUME=1 MODE=single TASK=sst2 OPTIMIZER=rank1ema SEED=0 ./run.sh
```

## Output JSON structure
Each run writes a single JSON with:
- Configuration: `task`, `model_name`, `optimizer`, `seed`, `lr`, `batch_size`, `max_length`, `epochs`, `device`.
- Results: `train_loss_last`, `best_train_loss`, `eval_loss`, plus task-specific `eval_*` metrics.
- Stats: `time_sec`, `nan_found`, `num_parameters`, `num_2d_parameters`, `fraction_2d_parameters`.
- Training curve: `train_history` (list of per-step loss records).
- Debug snapshots: `debug_history` (periodic diagnostics for gradients, updates, and Rank1EMA state).
- Checkpoint fields: `checkpoint_dir`, `resume_from_checkpoint`, `save_every_n_epochs`.

## Debug diagnostics
To investigate optimizer behavior, `run_roberta_glue.py` records periodic debug snapshots:
- Use `--debug-log-every N` to control the interval (default `50`).
- Disable with `--disable-debug-history`.
- Each snapshot includes gradient norms, parameter update norms, head vs backbone updates, and Rank1EMA state stats.

Key fields inside `debug_history`:
- `grad_l2_norm`, `grad_abs_mean`, `grad_abs_max`
- `param_l2_norm_before`, `param_l2_norm_after`, `update_l2_norm`, `relative_update_norm`
- `head_grad_l2_norm`, `backbone_grad_l2_norm`, `head_update_l2_norm`, `backbone_update_l2_norm`
- `rank1_state_count`, `rank1_p_abs_mean`, `rank1_q_abs_mean` (Rank1EMA only)
- `has_nan_in_grad`, `has_nan_in_param`, `has_nan_in_optimizer_state` (plus `has_inf_*` variants)

These help answer:
- Is the backbone updating at all?
- Are updates too small or exploding?
- Is Rank1EMA state drifting or numerically unstable?

## plot.ipynb usage
- Open `plot.ipynb` and set `RESULTS_DIR = pathlib.Path('results')`.
- Run cells to:
  - plot training loss curves,
  - build a final metrics table,
  - draw bar charts for eval metrics and eval loss.
