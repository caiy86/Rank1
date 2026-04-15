import argparse
import math
import json
import pathlib
import random
import sys
import time
from datetime import datetime

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[0]))

from came_pytorch import AdafactorSimple, AdamWSimple, Rank1EMA, Rank1EMABidiag


TASK_TO_KEYS = {
    "cola": ("sentence", None),
    "sst2": ("sentence", None),
    "mrpc": ("sentence1", "sentence2"),
    "stsb": ("sentence1", "sentence2"),
    "qqp": ("question1", "question2"),
    "mnli": ("premise", "hypothesis"),
    "qnli": ("question", "sentence"),
    "rte": ("sentence1", "sentence2"),
}

TASK_TO_NUM_LABELS = {
    "cola": 2,
    "sst2": 2,
    "mrpc": 2,
    "stsb": 1,
    "qqp": 2,
    "mnli": 3,
    "qnli": 2,
    "rte": 2,
}

TASK_IS_REGRESSION = {
    "stsb": True,
}

EPS = 1e-12


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_param_stats(model):
    num_parameters = 0
    num_2d_parameters = 0
    for p in model.parameters():
        n = p.numel()
        num_parameters += n
        if p.ndim == 2:
            num_2d_parameters += n
    fraction_2d_parameters = 0.0
    if num_parameters > 0:
        fraction_2d_parameters = num_2d_parameters / num_parameters
    return num_parameters, num_2d_parameters, fraction_2d_parameters


def build_optimizer(name, params, lr):
    if name == "rank1ema":
        return Rank1EMA(
            params,
            lr=lr,
            betas=(0.9, 0.9),
            power_iter_steps=1,
            power_iter_steps_init=32,
        )
    if name == "rank1ema_bidiag":
        return Rank1EMABidiag(
            params,
            lr=lr,
            betas=(0.9, 0.9),
            power_iter_steps=1,
            power_iter_steps_init=32,
        )
    if name == "adamw_simple":
        return AdamWSimple(params, lr=lr, betas=(0.9, 0.999))
    if name == "adafactor_simple":
        return AdafactorSimple(params, lr=lr, clip_threshold=1.0)
    raise ValueError(f"Unknown optimizer: {name}")


def optimizer_uses_rank1_debug(name):
    return name in {"rank1ema", "rank1ema_bidiag"}


def is_head_param(name):
    return "classifier" in name


def sanitize_metric_name(name):
    out = []
    for ch in name:
        if ch.isalnum():
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def iter_named_params(model, accelerator):
    unwrapped = accelerator.unwrap_model(model)
    return list(unwrapped.named_parameters())


def select_sampled_rank1_layers(named_params, max_layers=5):
    candidates = [(name, p) for name, p in named_params if p.requires_grad and p.ndim == 2]
    candidates.sort(key=lambda item: item[1].numel(), reverse=True)
    return [name for name, _ in candidates[:max_layers]]


def compute_grad_stats(named_params):
    sum_sq = 0.0
    abs_sum = 0.0
    abs_max = 0.0
    count = 0

    head_sum_sq = 0.0
    backbone_sum_sq = 0.0

    has_nan = False
    has_inf = False

    for name, p in named_params:
        if p.grad is None:
            continue
        g = p.grad.detach()
        if g.dtype in {torch.float16, torch.bfloat16}:
            g = g.float()

        if not torch.isfinite(g).all():
            has_nan = has_nan or torch.isnan(g).any().item()
            has_inf = has_inf or torch.isinf(g).any().item()

        sum_sq += float(g.pow(2).sum().item())
        abs_sum += float(g.abs().sum().item())
        abs_max = max(abs_max, float(g.abs().max().item()))
        count += g.numel()

        if is_head_param(name):
            head_sum_sq += float(g.pow(2).sum().item())
        else:
            backbone_sum_sq += float(g.pow(2).sum().item())

    grad_l2_norm = sum_sq ** 0.5
    grad_abs_mean = abs_sum / max(count, 1)

    return {
        "grad_l2_norm": grad_l2_norm,
        "grad_abs_mean": grad_abs_mean,
        "grad_abs_max": abs_max,
        "head_grad_l2_norm": head_sum_sq ** 0.5,
        "backbone_grad_l2_norm": backbone_sum_sq ** 0.5,
        "has_nan_in_grad": has_nan,
        "has_inf_in_grad": has_inf,
    }


def snapshot_params(named_params):
    snapshot = {}
    for name, p in named_params:
        if not p.requires_grad:
            continue
        snapshot[name] = p.detach().float().cpu().clone()
    return snapshot


def compute_param_update_stats(named_params, snapshot):
    param_sq_before = 0.0
    param_sq_after = 0.0
    update_sq = 0.0

    head_update_sq = 0.0
    backbone_update_sq = 0.0

    has_nan = False
    has_inf = False
    bucket_sums = {
        "head_2d": {"param_count": 0, "param_sq": 0.0, "update_sq": 0.0},
        "head_non2d": {"param_count": 0, "param_sq": 0.0, "update_sq": 0.0},
        "backbone_2d": {"param_count": 0, "param_sq": 0.0, "update_sq": 0.0},
        "backbone_non2d": {"param_count": 0, "param_sq": 0.0, "update_sq": 0.0},
    }

    for name, p in named_params:
        if name not in snapshot:
            continue
        before = snapshot[name]
        after = p.detach().float().cpu()

        if not torch.isfinite(after).all():
            has_nan = has_nan or torch.isnan(after).any().item()
            has_inf = has_inf or torch.isinf(after).any().item()

        diff = after - before
        update_sq += float(diff.pow(2).sum().item())
        param_sq_before += float(before.pow(2).sum().item())
        param_sq_after += float(after.pow(2).sum().item())

        if is_head_param(name):
            head_update_sq += float(diff.pow(2).sum().item())
        else:
            backbone_update_sq += float(diff.pow(2).sum().item())

        bucket_key = f"{'head' if is_head_param(name) else 'backbone'}_{'2d' if p.ndim == 2 else 'non2d'}"
        bucket_sums[bucket_key]["param_count"] += p.numel()
        bucket_sums[bucket_key]["param_sq"] += float(before.pow(2).sum().item())
        bucket_sums[bucket_key]["update_sq"] += float(diff.pow(2).sum().item())

    update_l2_norm = update_sq ** 0.5
    param_l2_norm_before = param_sq_before ** 0.5
    param_l2_norm_after = param_sq_after ** 0.5
    relative_update_norm = update_l2_norm / (param_l2_norm_before + EPS)

    stats = {
        "param_l2_norm_before": param_l2_norm_before,
        "param_l2_norm_after": param_l2_norm_after,
        "update_l2_norm": update_l2_norm,
        "relative_update_norm": relative_update_norm,
        "head_update_l2_norm": head_update_sq ** 0.5,
        "backbone_update_l2_norm": backbone_update_sq ** 0.5,
        "has_nan_in_param": has_nan,
        "has_inf_in_param": has_inf,
    }
    for bucket_key, bucket in bucket_sums.items():
        bucket_param_l2 = bucket["param_sq"] ** 0.5
        bucket_update_l2 = bucket["update_sq"] ** 0.5
        stats[f"{bucket_key}_param_count"] = bucket["param_count"]
        stats[f"{bucket_key}_param_l2_norm"] = bucket_param_l2
        stats[f"{bucket_key}_update_l2_norm"] = bucket_update_l2
        stats[f"{bucket_key}_relative_update_norm"] = bucket_update_l2 / (bucket_param_l2 + EPS)
    return stats


def compute_optimizer_state_stats(optimizer, for_rank1):
    has_nan = False
    has_inf = False

    rank1_state_count = 0
    rank1_p_abs_sum = 0.0
    rank1_p_abs_max = 0.0
    rank1_p_count = 0
    rank1_q_abs_sum = 0.0
    rank1_q_abs_max = 0.0
    rank1_q_count = 0
    exp_avg_abs_sum = 0.0
    exp_avg_abs_max = 0.0
    exp_avg_count = 0
    beta2_t_sum = 0.0
    beta2_t_count = 0
    rank1_tensor_metric_sums = {
        "p_norm": 0.0,
        "q_norm": 0.0,
        "q_prev_cosine": 0.0,
        "rank1_prev_term_frob": 0.0,
        "rank1_cur_term_frob": 0.0,
        "rank1_prev_over_cur": 0.0,
        "u_min": 0.0,
        "u_mean": 0.0,
        "u_max": 0.0,
        "frac_negative_u": 0.0,
        "denom_min": 0.0,
        "denom_mean": 0.0,
        "denom_max": 0.0,
        "denom_p50": 0.0,
        "denom_p95": 0.0,
        "denom_p99": 0.0,
    }

    for state in optimizer.state.values():
        for v in state.values():
            if torch.is_tensor(v):
                if not torch.isfinite(v).all():
                    has_nan = has_nan or torch.isnan(v).any().item()
                    has_inf = has_inf or torch.isinf(v).any().item()

        if for_rank1 and "rank1_p" in state and "rank1_q" in state:
            rank1_state_count += 1
            p = state["rank1_p"].detach().float()
            q = state["rank1_q"].detach().float()
            rank1_p_abs_sum += float(p.abs().sum().item())
            rank1_p_abs_max = max(rank1_p_abs_max, float(p.abs().max().item()))
            rank1_p_count += p.numel()
            rank1_q_abs_sum += float(q.abs().sum().item())
            rank1_q_abs_max = max(rank1_q_abs_max, float(q.abs().max().item()))
            rank1_q_count += q.numel()

            if "exp_avg" in state and torch.is_tensor(state["exp_avg"]):
                exp_avg = state["exp_avg"].detach().float()
                exp_avg_abs_sum += float(exp_avg.abs().sum().item())
                exp_avg_abs_max = max(exp_avg_abs_max, float(exp_avg.abs().max().item()))
                exp_avg_count += exp_avg.numel()

            tensor_stats = state.get("rank1_debug_stats")
            if isinstance(tensor_stats, dict):
                beta2_t = tensor_stats.get("beta2_t")
                if beta2_t is not None:
                    beta2_t_sum += float(beta2_t)
                    beta2_t_count += 1
                for key in rank1_tensor_metric_sums:
                    value = tensor_stats.get(key)
                    if value is None:
                        continue
                    rank1_tensor_metric_sums[key] += float(value)

    stats = {
        "has_nan_in_optimizer_state": has_nan,
        "has_inf_in_optimizer_state": has_inf,
    }

    if for_rank1:
        stats.update(
            {
                "rank1_state_count": rank1_state_count,
                "rank1_p_abs_mean": rank1_p_abs_sum / max(rank1_p_count, 1),
                "rank1_p_abs_max": rank1_p_abs_max,
                "rank1_q_abs_mean": rank1_q_abs_sum / max(rank1_q_count, 1),
                "rank1_q_abs_max": rank1_q_abs_max,
                "exp_avg_abs_mean": exp_avg_abs_sum / max(exp_avg_count, 1),
                "exp_avg_abs_max": exp_avg_abs_max,
                "p_norm": rank1_tensor_metric_sums["p_norm"] / max(rank1_state_count, 1),
                "q_norm": rank1_tensor_metric_sums["q_norm"] / max(rank1_state_count, 1),
                "q_prev_cosine": rank1_tensor_metric_sums["q_prev_cosine"] / max(rank1_state_count, 1),
                "rank1_prev_term_frob": (
                    rank1_tensor_metric_sums["rank1_prev_term_frob"] / max(rank1_state_count, 1)
                ),
                "rank1_cur_term_frob": (
                    rank1_tensor_metric_sums["rank1_cur_term_frob"] / max(rank1_state_count, 1)
                ),
                "rank1_prev_over_cur": (
                    rank1_tensor_metric_sums["rank1_prev_over_cur"] / max(rank1_state_count, 1)
                ),
                "u_min": rank1_tensor_metric_sums["u_min"] / max(rank1_state_count, 1),
                "u_mean": rank1_tensor_metric_sums["u_mean"] / max(rank1_state_count, 1),
                "u_max": rank1_tensor_metric_sums["u_max"] / max(rank1_state_count, 1),
                "frac_negative_u": (
                    rank1_tensor_metric_sums["frac_negative_u"] / max(rank1_state_count, 1)
                ),
                "denom_min": rank1_tensor_metric_sums["denom_min"] / max(rank1_state_count, 1),
                "denom_mean": rank1_tensor_metric_sums["denom_mean"] / max(rank1_state_count, 1),
                "denom_max": rank1_tensor_metric_sums["denom_max"] / max(rank1_state_count, 1),
                "denom_p50": rank1_tensor_metric_sums["denom_p50"] / max(rank1_state_count, 1),
                "denom_p95": rank1_tensor_metric_sums["denom_p95"] / max(rank1_state_count, 1),
                "denom_p99": rank1_tensor_metric_sums["denom_p99"] / max(rank1_state_count, 1),
            }
        )
        if beta2_t_count > 0:
            stats["beta2_t"] = beta2_t_sum / beta2_t_count
    return stats


def compute_sampled_rank1_layer_stats(named_params, optimizer, sampled_layer_names):
    sampled_name_set = set(sampled_layer_names)
    stats = {}

    for name, p in named_params:
        if name not in sampled_name_set or p.grad is None or p.ndim != 2:
            continue

        state = optimizer.state.get(p, {})
        q = state.get("rank1_q")
        debug_stats = state.get("rank1_debug_stats")
        if q is None or not isinstance(debug_stats, dict):
            continue

        grad = p.grad.detach().float()
        a_t = grad.pow(2)
        try:
            _, _, vh = torch.linalg.svd(a_t, full_matrices=False)
            top_q = vh[0]
            q_top_sv_cosine = float(
                torch.dot(q.detach().float(), top_q) / (q.detach().float().norm(2) * top_q.norm(2) + EPS)
            )
        except RuntimeError:
            q_top_sv_cosine = float("nan")

        safe_name = sanitize_metric_name(name)
        stats[f"sampled_rank1_{safe_name}_q_prev_cosine"] = float(debug_stats.get("q_prev_cosine", float("nan")))
        stats[f"sampled_rank1_{safe_name}_q_top_sv_cosine"] = q_top_sv_cosine
        stats[f"sampled_rank1_{safe_name}_denom_p50"] = float(debug_stats.get("denom_p50", float("nan")))
        stats[f"sampled_rank1_{safe_name}_denom_p95"] = float(debug_stats.get("denom_p95", float("nan")))
        stats[f"sampled_rank1_{safe_name}_denom_p99"] = float(debug_stats.get("denom_p99", float("nan")))

    return stats


def prepare_glue_dataloaders(tokenizer, args):
    try:
        from datasets import load_dataset
        from transformers import DataCollatorWithPadding
    except ImportError as exc:
        raise RuntimeError(
            "Missing required dependencies for GLUE benchmark. "
            "Please install `datasets` and `transformers`."
        ) from exc

    raw = load_dataset("glue", args.task)
    sentence1_key, sentence2_key = TASK_TO_KEYS[args.task]

    def preprocess(examples):
        if sentence2_key is None:
            return tokenizer(
                examples[sentence1_key],
                truncation=True,
                max_length=args.max_length,
            )
        return tokenizer(
            examples[sentence1_key],
            examples[sentence2_key],
            truncation=True,
            max_length=args.max_length,
        )

    remove_columns = [sentence1_key, "idx"]
    if sentence2_key is not None:
        remove_columns.append(sentence2_key)

    tokenized = raw.map(preprocess, batched=True, remove_columns=remove_columns)
    if "label" in tokenized["train"].column_names:
        tokenized = tokenized.rename_column("label", "labels")

    if args.max_train_samples is not None:
        max_train = min(args.max_train_samples, len(tokenized["train"]))
        tokenized["train"] = tokenized["train"].select(range(max_train))

    if args.task == "mnli":
        if args.max_eval_samples is not None:
            max_eval = min(args.max_eval_samples, len(tokenized["validation_matched"]))
            tokenized["validation_matched"] = tokenized["validation_matched"].select(range(max_eval))
            max_eval = min(args.max_eval_samples, len(tokenized["validation_mismatched"]))
            tokenized["validation_mismatched"] = tokenized["validation_mismatched"].select(range(max_eval))
    else:
        if args.max_eval_samples is not None:
            max_eval = min(args.max_eval_samples, len(tokenized["validation"]))
            tokenized["validation"] = tokenized["validation"].select(range(max_eval))

    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    train_loader = DataLoader(
        tokenized["train"],
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )

    if args.task == "mnli":
        eval_loader = DataLoader(
            tokenized["validation_matched"],
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collator,
        )
        eval_loader_mm = DataLoader(
            tokenized["validation_mismatched"],
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collator,
        )
        return train_loader, {"matched": eval_loader, "mismatched": eval_loader_mm}

    eval_loader = DataLoader(
        tokenized["validation"],
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    return train_loader, {"validation": eval_loader}


def move_batch_to_device(batch, device, labels_dtype=None):
    out = {}
    for k, v in batch.items():
        if k == "labels" and labels_dtype is not None:
            out[k] = v.to(device=device, dtype=labels_dtype)
        else:
            out[k] = v.to(device)
    return out


def evaluate_split(task, model, eval_loader, accelerator):
    try:
        import evaluate as hf_evaluate
    except ImportError as exc:
        raise RuntimeError(
            "Missing required dependency for GLUE metric. Please install `evaluate`."
        ) from exc

    metric = hf_evaluate.load("glue", task)
    model.eval()

    eval_loss_sum = 0.0
    eval_steps = 0

    for batch in eval_loader:
        labels_dtype = torch.float32 if TASK_IS_REGRESSION.get(task, False) else None
        batch = move_batch_to_device(batch, accelerator.device, labels_dtype=labels_dtype)
        with torch.no_grad():
            outputs = model(**batch)
            loss = outputs.loss
            logits = outputs.logits

        gathered_loss = accelerator.gather(loss.detach())
        eval_loss_sum += float(gathered_loss.mean().item())
        eval_steps += 1

        if TASK_IS_REGRESSION.get(task, False):
            preds = logits.squeeze(-1)
        else:
            preds = torch.argmax(logits, dim=-1)

        preds = accelerator.gather_for_metrics(preds)
        labels = accelerator.gather_for_metrics(batch["labels"])

        if accelerator.is_main_process:
            metric.add_batch(predictions=preds.cpu(), references=labels.cpu())

    metrics = {}
    if accelerator.is_main_process:
        metrics = metric.compute()

    eval_loss = float(eval_loss_sum / max(eval_steps, 1))
    return eval_loss, metrics


def save_json(result, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


def save_checkpoint(path, config_path, model, optimizer, epoch, global_step, config_payload):
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python_random_state": random.getstate(),
    }
    torch.save(ckpt, path)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)


def load_checkpoint(path, model, optimizer):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if ckpt.get("rng_state") is not None:
        torch.set_rng_state(ckpt["rng_state"])
    if ckpt.get("cuda_rng_state") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
    if ckpt.get("python_random_state") is not None:
        random.setstate(ckpt["python_random_state"])
    return ckpt.get("epoch", -1), ckpt.get("global_step", 0)


def build_run_stem(task, optimizer, seed):
    return f"{task}__{optimizer}__seed{seed}"


def build_timestamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def find_latest_matching_run_dir(results_root, run_stem):
    candidates = []
    exact_dir = results_root / run_stem
    if exact_dir.exists():
        candidates.append(exact_dir)
    candidates.extend(
        path
        for path in results_root.glob(f"{run_stem}__ts*")
        if path.is_dir()
    )
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.name)


def main():
    parser = argparse.ArgumentParser(description="Run RoBERTa-base GLUE benchmark.")
    parser.add_argument("--task", type=str, default="sst2", choices=sorted(TASK_TO_KEYS.keys()))
    parser.add_argument("--model-name", type=str, default="FacebookAI/roberta-base")
    parser.add_argument(
        "--optimizer",
        required=True,
        choices=["rank1ema", "rank1ema_bidiag", "adamw_simple", "adafactor_simple"],
    )
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--save-every-n-epochs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument("--debug-log-every", type=int, default=50)
    parser.add_argument("--disable-debug-history", action="store_true")
    parser.add_argument("--save-eval-history", action="store_true", default=True)
    parser.add_argument("--no-save-eval-history", action="store_false", dest="save_eval_history")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="CAME")
    parser.add_argument("--wandb-name", type=str, default=None)
    args = parser.parse_args()

    try:
        from accelerate import Accelerator
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Missing required dependencies. Please install `accelerate` and `transformers`."
        ) from exc

    accelerator = Accelerator()

    if args.device != "auto" and accelerator.is_main_process:
        if str(accelerator.device) != args.device:
            print(f"warning: accelerator device is {accelerator.device}, but --device={args.device}")

    set_seed(args.seed)

    wandb_run = None
    if args.use_wandb and accelerator.is_main_process:
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError("wandb is not installed. Please `pip install wandb`.") from exc
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_name,
            config={
                "task": args.task,
                "model_name": args.model_name,
                "optimizer": args.optimizer,
                "seed": args.seed,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "max_length": args.max_length,
                "epochs": args.epochs,
                "debug_log_every": args.debug_log_every,
                "save_every_n_epochs": args.save_every_n_epochs,
                "max_train_samples": args.max_train_samples,
                "max_eval_samples": args.max_eval_samples,
            },
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=TASK_TO_NUM_LABELS[args.task],
    )

    train_loader, eval_loaders = prepare_glue_dataloaders(tokenizer, args)
    optimizer = build_optimizer(args.optimizer, model.parameters(), lr=args.lr)

    model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)
    eval_loaders = {k: accelerator.prepare(v) for k, v in eval_loaders.items()}

    num_parameters, num_2d_parameters, fraction_2d_parameters = compute_param_stats(model)
    named_params = iter_named_params(model, accelerator)
    sampled_rank1_layers = select_sampled_rank1_layers(named_params, max_layers=5)
    num_2d_trainable_tensors = sum(1 for _, p in named_params if p.requires_grad and p.ndim == 2)
    num_non2d_trainable_tensors = sum(1 for _, p in named_params if p.requires_grad and p.ndim != 2)

    results_root = pathlib.Path("results")
    run_stem = build_run_stem(args.task, args.optimizer, args.seed)
    run_timestamp = build_timestamp()
    run_dir = results_root / f"{run_stem}__ts{run_timestamp}"

    if args.resume:
        latest_run_dir = find_latest_matching_run_dir(results_root, run_stem)
        if latest_run_dir is not None:
            run_dir = latest_run_dir
            run_timestamp = run_dir.name.split("__ts", 1)[1] if "__ts" in run_dir.name else None

    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    checkpoint_path = run_dir / "checkpoint.pt"
    checkpoint_config_path = run_dir / "checkpoint_config.json"

    if args.output is not None:
        result_path = pathlib.Path(args.output)

    config_payload = {
        "task": args.task,
        "model_name": args.model_name,
        "optimizer": args.optimizer,
        "seed": args.seed,
        "run_timestamp": run_timestamp,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "save_every_n_epochs": args.save_every_n_epochs,
    }

    start_epoch = 0
    global_step = 0

    if args.resume_from_checkpoint is not None:
        resume_path = pathlib.Path(args.resume_from_checkpoint)
        if not resume_path.exists():
            raise RuntimeError(f"Checkpoint not found: {resume_path}")
        run_dir = resume_path.parent
        checkpoint_path = resume_path
        checkpoint_config_path = run_dir / "checkpoint_config.json"
        run_timestamp = run_dir.name.split("__ts", 1)[1] if "__ts" in run_dir.name else None
        if args.output is None:
            result_path = run_dir / "result.json"
        if checkpoint_config_path.exists() and accelerator.is_main_process:
            with open(checkpoint_config_path, "r", encoding="utf-8") as f:
                saved_config = json.load(f)
            for key in [
                "task",
                "model_name",
                "optimizer",
                "seed",
                "lr",
                "batch_size",
                "max_length",
                "epochs",
                "save_every_n_epochs",
            ]:
                if saved_config.get(key) != config_payload.get(key):
                    raise RuntimeError(
                        f"Checkpoint config mismatch for {key}: {saved_config.get(key)} != {config_payload.get(key)}"
                    )
        start_epoch, global_step = load_checkpoint(resume_path, model, optimizer)
        start_epoch += 1
    elif args.resume and checkpoint_path.exists():
        if checkpoint_config_path.exists() and accelerator.is_main_process:
            with open(checkpoint_config_path, "r", encoding="utf-8") as f:
                saved_config = json.load(f)
            for key in [
                "task",
                "model_name",
                "optimizer",
                "seed",
                "lr",
                "batch_size",
                "max_length",
                "epochs",
                "save_every_n_epochs",
            ]:
                if saved_config.get(key) != config_payload.get(key):
                    raise RuntimeError(
                        f"Checkpoint config mismatch for {key}: {saved_config.get(key)} != {config_payload.get(key)}"
                    )
        start_epoch, global_step = load_checkpoint(checkpoint_path, model, optimizer)
        start_epoch += 1

    if accelerator.is_main_process and not checkpoint_config_path.exists():
        with open(checkpoint_config_path, "w", encoding="utf-8") as f:
            json.dump(config_payload, f, indent=2)

    nan_found = False
    train_steps = global_step
    train_loss_last = float("nan")
    best_train_loss = float("inf")
    train_history = []
    eval_history = []
    debug_history = []
    last_eval_results = {}

    start_time = time.perf_counter()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        progress = tqdm(
            train_loader,
            desc=f"epoch {epoch + 1}/{args.epochs}",
            disable=not accelerator.is_local_main_process,
        )

        for step_in_epoch, batch in enumerate(progress, start=1):
            labels_dtype = torch.float32 if TASK_IS_REGRESSION.get(args.task, False) else None
            batch = move_batch_to_device(batch, accelerator.device, labels_dtype=labels_dtype)

            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss

            if not torch.isfinite(loss):
                nan_found = True
                break

            debug_step = (
                (not args.disable_debug_history)
                and (args.debug_log_every > 0)
                and ((global_step + 1) % args.debug_log_every == 0)
            )

            param_snapshot = None
            if debug_step and accelerator.is_main_process:
                param_snapshot = snapshot_params(named_params)

            accelerator.backward(loss)
            optimizer.step()

            gathered_loss = accelerator.gather(loss.detach()).mean().item()
            global_step += 1
            train_steps += 1

            if accelerator.is_main_process:
                train_loss_last = gathered_loss
                best_train_loss = min(best_train_loss, gathered_loss)
                train_history.append(
                    {
                        "global_step": global_step,
                        "epoch": epoch,
                        "step_in_epoch": step_in_epoch,
                        "train_loss": gathered_loss,
                        "lr": args.lr,
                        "time_elapsed": time.perf_counter() - start_time,
                    }
                )

                if debug_step:
                    grad_stats = compute_grad_stats(named_params)
                    update_stats = compute_param_update_stats(named_params, param_snapshot or {})
                    state_stats = compute_optimizer_state_stats(
                        optimizer,
                        for_rank1=optimizer_uses_rank1_debug(args.optimizer),
                    )
                    sampled_rank1_stats = {}
                    if optimizer_uses_rank1_debug(args.optimizer):
                        sampled_rank1_stats = compute_sampled_rank1_layer_stats(
                            named_params,
                            optimizer,
                            sampled_rank1_layers,
                        )
                    ratio_head_backbone = update_stats["head_update_l2_norm"] / (
                        update_stats["backbone_update_l2_norm"] + EPS
                    )
                    ratio_grad_max_mean = grad_stats["grad_abs_max"] / (grad_stats["grad_abs_mean"] + EPS)
                    if not math.isfinite(ratio_head_backbone):
                        ratio_head_backbone = EPS
                    if not math.isfinite(ratio_grad_max_mean):
                        ratio_grad_max_mean = EPS
                    debug_history.append(
                        {
                            "global_step": global_step,
                            "epoch": epoch,
                            "step_in_epoch": step_in_epoch,
                            "train_loss": gathered_loss,
                            "lr": args.lr,
                            "num_parameters": num_parameters,
                            "num_2d_parameters": num_2d_parameters,
                            "fraction_2d_parameters": fraction_2d_parameters,
                            "num_2d_trainable_tensors": num_2d_trainable_tensors,
                            "num_non2d_trainable_tensors": num_non2d_trainable_tensors,
                            "head_update_l2_norm_over_backbone_update_l2_norm": ratio_head_backbone,
                            "grad_abs_max_over_grad_abs_mean": ratio_grad_max_mean,
                            **grad_stats,
                            **update_stats,
                            **state_stats,
                            **sampled_rank1_stats,
                        }
                    )
                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "train_loss": gathered_loss,
                                **grad_stats,
                                **update_stats,
                                **state_stats,
                                **sampled_rank1_stats,
                                "head_update_l2_norm_over_backbone_update_l2_norm": ratio_head_backbone,
                                "grad_abs_max_over_grad_abs_mean": ratio_grad_max_mean,
                            },
                            step=global_step,
                        )

            if accelerator.is_local_main_process:
                if args.log_every > 0:
                    if global_step % args.log_every == 0:
                        progress.set_postfix({"loss": f"{gathered_loss:.4f}"})
                else:
                    progress.set_postfix({"loss": f"{gathered_loss:.4f}"})

            params_finite = all(torch.isfinite(p).all() for p in model.parameters())
            if not params_finite:
                nan_found = True
                break

        if nan_found:
            break

        # Validation at the end of each epoch
        eval_results = {}
        for split_name, loader in eval_loaders.items():
            eval_loss, metrics = evaluate_split(args.task, model, loader, accelerator)
            if split_name == "validation":
                eval_results["eval_loss"] = eval_loss
                if accelerator.is_main_process:
                    for k, v in metrics.items():
                        eval_results[f"eval_{k}"] = float(v)
            elif split_name == "matched":
                eval_results["eval_loss_matched"] = eval_loss
                if accelerator.is_main_process:
                    for k, v in metrics.items():
                        eval_results[f"eval_{k}_matched"] = float(v)
            elif split_name == "mismatched":
                eval_results["eval_loss_mismatched"] = eval_loss
                if accelerator.is_main_process:
                    for k, v in metrics.items():
                        eval_results[f"eval_{k}_mismatched"] = float(v)

        if accelerator.is_main_process:
            last_eval_results = {"epoch": epoch, "global_step": global_step, **eval_results}
            if args.save_eval_history:
                eval_history.append(last_eval_results)

        if args.save_every_n_epochs > 0 and ((epoch + 1) % args.save_every_n_epochs == 0):
            if accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)
                save_checkpoint(
                    checkpoint_path,
                    checkpoint_config_path,
                    unwrapped,
                    optimizer,
                    epoch,
                    global_step,
                    config_payload,
                )

    elapsed = time.perf_counter() - start_time

    if best_train_loss == float("inf"):
        best_train_loss = float("nan")

    result = {
        "task": args.task,
        "model_name": args.model_name,
        "optimizer": args.optimizer,
        "seed": args.seed,
        "run_timestamp": run_timestamp,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "device": str(accelerator.device),
        "world_size": accelerator.num_processes,
        "use_accelerate": True,
        "train_loss_last": train_loss_last,
        "best_train_loss": best_train_loss,
        "eval_loss": float("nan"),
        "time_sec": elapsed,
        "nan_found": nan_found,
        "num_parameters": num_parameters,
        "num_2d_parameters": num_2d_parameters,
        "fraction_2d_parameters": fraction_2d_parameters,
        "train_steps": train_steps,
        "max_train_samples": args.max_train_samples,
        "max_eval_samples": args.max_eval_samples,
        "train_history": train_history,
        "debug_history": debug_history,
        "eval_history": eval_history,
        "checkpoint_dir": str(run_dir),
        "resume_from_checkpoint": args.resume_from_checkpoint
        if args.resume_from_checkpoint
        else (str(checkpoint_path) if args.resume and checkpoint_path.exists() else None),
        "save_every_n_epochs": args.save_every_n_epochs,
        "debug_log_every": args.debug_log_every,
        "num_2d_trainable_tensors": num_2d_trainable_tensors,
        "num_non2d_trainable_tensors": num_non2d_trainable_tensors,
    }

    if last_eval_results:
        result.update(last_eval_results)
    if "eval_loss" not in result and "eval_loss_matched" in result:
        result["eval_loss"] = result["eval_loss_matched"]

    if accelerator.is_main_process:
        print(f"task={result['task']}")
        print(f"model_name={result['model_name']}")
        print(f"optimizer={result['optimizer']}")
        print(f"train_loss_last={result['train_loss_last']}")
        print(f"best_train_loss={result['best_train_loss']}")
        print(f"eval_loss={result.get('eval_loss')}")
        for k in sorted(result.keys()):
            if k.startswith("eval_") and k not in {"eval_loss", "eval_history"}:
                print(f"{k}={result[k]}")
        print(f"time_sec={result['time_sec']}")
        print(f"nan_found={result['nan_found']}")
        print(f"num_parameters={result['num_parameters']}")
        print(f"num_2d_parameters={result['num_2d_parameters']}")
        print(f"fraction_2d_parameters={result['fraction_2d_parameters']}")
        print(f"train_steps={result['train_steps']}")

        save_json(result, result_path)
        if wandb_run is not None:
            wandb_run.log({"final_eval_loss": result.get("eval_loss")})
            wandb_run.finish()


if __name__ == "__main__":
    main()
