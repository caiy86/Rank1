import math

import torch
import torch.optim


class AdafactorSimple(torch.optim.Optimizer):
    """Adafactor implementation closer to the paper's Algorithm 4/5/6.

    Paper-like defaults:
    - no first-moment momentum (`beta1 = 0`)
    - step-dependent second-moment decay when `beta2=None`
    - relative step size with parameter-scale adaptation
    - update clipping with threshold `d`

    Engineering extensions kept explicit:
    - optional fixed `beta2` fallback (with bias correction)
    - decoupled weight decay
    - factorization over the final two dimensions for tensors with ndim >= 2
    """

    def __init__(
        self,
        params,
        lr=None,
        beta2=None,
        eps=(1e-30, 1e-3),
        clip_threshold=1.0,
        weight_decay=0.0,
        decay_rate=0.8,
        relative_step=True,
        scale_parameter=True,
    ):
        if lr is not None:
            assert lr > 0.0
        if beta2 is not None:
            assert 0.0 <= beta2 < 1.0
        assert len(eps) == 2
        assert clip_threshold > 0.0
        assert decay_rate > 0.0

        defaults = dict(
            lr=lr,
            beta2=beta2,
            eps=eps,
            clip_threshold=clip_threshold,
            weight_decay=weight_decay,
            decay_rate=decay_rate,
            relative_step=relative_step,
            scale_parameter=scale_parameter,
        )
        super(AdafactorSimple, self).__init__(params, defaults)

    @property
    def supports_memory_efficient_fp16(self):
        return True

    @property
    def supports_flat_params(self):
        return False

    def _get_options(self, param_shape):
        # Engineering extension: tensors with ndim >= 2 use last-two-dim
        # factorization, while vectors/scalars use the unfactored path.
        return len(param_shape) >= 2

    def _rms(self, tensor):
        return tensor.norm(2) / (tensor.numel() ** 0.5)

    def _approx_sq_grad(self, row_stat, col_stat, eps1):
        # This reconstructs an inverse-root preconditioner from factored row/col
        # statistics. Using means instead of sums changes only a constant scale.
        row_denom = row_stat.mean(dim=-1, keepdim=True).clamp_min(eps1)
        r_factor = (row_stat / row_denom).clamp_min(eps1).rsqrt_().unsqueeze(-1)
        c_factor = col_stat.clamp_min(eps1).unsqueeze(-2).rsqrt()
        return r_factor * c_factor

    def _get_beta2_t(self, step_t, beta2, decay_rate):
        if beta2 is not None:
            return beta2
        # Paper-style schedule: beta2_hat_t = 1 - t^{-0.8}, so beta2_hat_1 = 0.
        return 1.0 - float(step_t) ** (-decay_rate)

    def _get_bias_correction(self, step_t, beta2):
        if beta2 is None:
            return 1.0
        return 1.0 - beta2 ** step_t

    def _get_rho_t(self, step_t, lr):
        rho_cap = lr if lr is not None else 1e-2
        return min(rho_cap, float(step_t) ** -0.5)

    def _get_step_size(self, param, step_t, lr, eps2, relative_step, scale_parameter):
        if relative_step:
            rho_t = self._get_rho_t(step_t, lr)
            if scale_parameter:
                param_scale = max(eps2, float(self._rms(param.detach().float()).item()))
                return param_scale * rho_t
            return rho_t
        if lr is None:
            raise ValueError("AdafactorSimple requires lr when relative_step=False.")
        return lr

    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        with torch.no_grad():
            for group in self.param_groups:
                beta2 = group["beta2"]
                eps1, eps2 = group["eps"]
                clip_threshold = group["clip_threshold"]
                decay_rate = group["decay_rate"]

                for p in group["params"]:
                    if p.grad is None:
                        continue

                    grad = p.grad
                    if grad.dtype in {torch.float16, torch.bfloat16}:
                        grad = grad.float()
                    if grad.is_sparse:
                        raise RuntimeError("AdafactorSimple does not support sparse gradients.")

                    grad = grad.float()
                    state = self.state[p]
                    factored = self._get_options(grad.shape)

                    if len(state) == 0:
                        state["step"] = 0
                        if factored:
                            state["exp_avg_sq_row"] = torch.zeros(
                                grad.shape[:-1], device=grad.device, dtype=torch.float32
                            )
                            state["exp_avg_sq_col"] = torch.zeros(
                                grad.shape[:-2] + grad.shape[-1:],
                                device=grad.device,
                                dtype=torch.float32,
                            )
                        else:
                            state["exp_avg_sq"] = torch.zeros_like(grad, dtype=torch.float32)

                    state["step"] += 1
                    step_t = state["step"]
                    beta2_t = self._get_beta2_t(step_t, beta2, decay_rate)
                    bias_correction2 = self._get_bias_correction(step_t, beta2)
                    grad_sq = grad.pow(2).add_(eps1)

                    if factored:
                        exp_avg_sq_row = state["exp_avg_sq_row"]
                        exp_avg_sq_col = state["exp_avg_sq_col"]

                        row_mean = grad_sq.mean(dim=-1)
                        col_mean = grad_sq.mean(dim=-2)

                        if step_t == 1:
                            # Paper-style first step: beta2_hat_1 = 0, so the
                            # second-moment state is initialized directly from g_1^2.
                            exp_avg_sq_row.copy_(row_mean)
                            exp_avg_sq_col.copy_(col_mean)
                        else:
                            exp_avg_sq_row.mul_(beta2_t).add_(row_mean, alpha=1.0 - beta2_t)
                            exp_avg_sq_col.mul_(beta2_t).add_(col_mean, alpha=1.0 - beta2_t)

                        row_stat = exp_avg_sq_row / bias_correction2
                        col_stat = exp_avg_sq_col / bias_correction2
                        approx_inv_sqrt = self._approx_sq_grad(row_stat, col_stat, eps1)
                        update = grad * approx_inv_sqrt
                    else:
                        exp_avg_sq = state["exp_avg_sq"]
                        if step_t == 1:
                            # Paper-style first step: V_1 = G_1^2 + eps1.
                            exp_avg_sq.copy_(grad_sq)
                        else:
                            exp_avg_sq.mul_(beta2_t).add_(grad_sq, alpha=1.0 - beta2_t)

                        exp_avg_sq_hat = exp_avg_sq / bias_correction2
                        update = grad / exp_avg_sq_hat.clamp_min(eps1).sqrt()

                    update.div_((self._rms(update) / clip_threshold).clamp_(min=1.0))
                    if not torch.isfinite(update).all():
                        update = torch.nan_to_num(update, nan=0.0, posinf=0.0, neginf=0.0)

                    step_size = self._get_step_size(
                        p,
                        step_t,
                        group["lr"],
                        eps2,
                        group["relative_step"],
                        group["scale_parameter"],
                    )

                    if group["weight_decay"] != 0:
                        p.add_(p, alpha=-group["weight_decay"] * step_size)

                    p.add_(update.to(p.dtype), alpha=-step_size)

        return loss
