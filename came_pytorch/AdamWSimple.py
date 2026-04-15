import torch
import torch.optim


class AdamWSimple(torch.optim.Optimizer):
    """Minimal and readable AdamW baseline.

    This baseline keeps only the core AdamW equations:
    - first and second moment EMAs
    - first/second bias correction
    - decoupled weight decay
    """

    def __init__(
        self,
        params,
        lr=None,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    ):
        assert lr > 0.0
        assert len(betas) == 2
        assert all([0.0 <= beta <= 1.0 for beta in betas])
        assert eps >= 0.0

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        super(AdamWSimple, self).__init__(params, defaults)

    @property
    def supports_memory_efficient_fp16(self):
        return True

    @property
    def supports_flat_params(self):
        return False

    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        with torch.no_grad():
            for group in self.param_groups:
                beta1, beta2 = group["betas"]
                eps = group["eps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue

                    grad = p.grad.data
                    if grad.dtype in {torch.float16, torch.bfloat16}:
                        grad = grad.float()
                    if grad.is_sparse:
                        raise RuntimeError("AdamWSimple does not support sparse gradients.")

                    grad = grad.float()
                    state = self.state[p]

                    if len(state) == 0:
                        state["step"] = 0
                        # First moment EMA of gradients.
                        state["exp_avg"] = torch.zeros_like(grad, dtype=torch.float32)
                        # Second moment EMA of squared gradients.
                        state["exp_avg_sq"] = torch.zeros_like(grad, dtype=torch.float32)

                    state["step"] += 1
                    step_t = state["step"]

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    bias_correction1 = 1.0 - beta1 ** step_t
                    bias_correction2 = 1.0 - beta2 ** step_t
                    exp_avg_hat = exp_avg / bias_correction1
                    exp_avg_sq_hat = exp_avg_sq / bias_correction2

                    denom = exp_avg_sq_hat.sqrt().add_(eps)
                    update = exp_avg_hat / denom
                    if not torch.isfinite(update).all():
                        update = torch.nan_to_num(update, nan=0.0, posinf=0.0, neginf=0.0)

                    if group["weight_decay"] != 0:
                        p.data.add_(p.data, alpha=-group["weight_decay"] * group["lr"])

                    p.data.add_(update.to(p.data.dtype), alpha=-group["lr"])

        return loss
