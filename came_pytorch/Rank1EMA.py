import torch
import torch.optim


class Rank1EMA(torch.optim.Optimizer):
    """Minimal rank-1 EMA optimizer skeleton.

    This version keeps the implementation intentionally simple and stable:
    - first-moment EMA (`exp_avg`) with bias correction
    - rank-1 second-moment path for strictly 2D tensors
    - unfactored second-moment path for non-2D tensors
    - only first-moment bias correction in this minimal version
    """

    def __init__(
        self,
        params,
        lr=None,
        betas=(0.9, 0.999),
        eps=(1e-30, 1e-16, 1e-12),
        weight_decay=0.0,
        power_iter_steps=1,
        power_iter_steps_init=8,
    ):
        assert lr > 0.0
        assert len(betas) == 2
        assert all([0.0 <= beta <= 1.0 for beta in betas])
        assert len(eps) == 3
        assert power_iter_steps >= 1
        assert power_iter_steps_init >= 1

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            power_iter_steps=power_iter_steps,
            power_iter_steps_init=power_iter_steps_init,
        )
        super(Rank1EMA, self).__init__(params, defaults)

    @property
    def supports_memory_efficient_fp16(self):
        return True

    @property
    def supports_flat_params(self):
        return False

    def _get_rank1_matrix_info(self, param_shape):
        original_shape = tuple(param_shape)
        ndim = len(original_shape)
        if ndim <= 1:
            return {
                "use_rank1": False,
                "matrix_shape": None,
                "original_shape": original_shape,
                "reshape_split_index": None,
            }
        if ndim == 2:
            return {
                "use_rank1": True,
                "matrix_shape": original_shape,
                "original_shape": original_shape,
                "reshape_split_index": 1,
            }

        total_dims = len(original_shape)
        left_prod = 1
        right_prod = 1
        for dim in original_shape:
            right_prod *= dim

        best_split = 1
        best_left = original_shape[0]
        best_right = right_prod // original_shape[0]
        best_gap = abs(best_left - best_right)

        for split_idx in range(1, total_dims):
            left_prod *= original_shape[split_idx - 1]
            right_prod //= original_shape[split_idx - 1]
            gap = abs(left_prod - right_prod)
            if gap < best_gap:
                best_gap = gap
                best_split = split_idx
                best_left = left_prod
                best_right = right_prod

        return {
            "use_rank1": True,
            "matrix_shape": (best_left, best_right),
            "original_shape": original_shape,
            "reshape_split_index": best_split,
        }

    def _rms(self, tensor):
        return tensor.norm(2) / (tensor.numel() ** 0.5)

    def _right_matvec_rank1_ema(self, p_prev, q_prev, a_t, x, beta2):
        return beta2 * p_prev * torch.dot(q_prev, x) + (1.0 - beta2) * torch.mv(a_t, x)

    def _left_matvec_rank1_ema(self, p_prev, q_prev, a_t, y, beta2):
        return beta2 * q_prev * torch.dot(p_prev, y) + (1.0 - beta2) * torch.mv(a_t.transpose(0, 1), y)

    def _power_iter_rank1(self, p_prev, q_prev, a_t, beta2, steps, eps_power):
        # q is normalized to approximate a unit vector direction, while p keeps
        # the scale. This gives a stable rank-1 factorization p q^T.
        q = q_prev / (q_prev.norm(2) + eps_power)
        q_safe = torch.ones_like(q_prev)
        q_safe.div_(q_safe.norm(2) + eps_power)

        for _ in range(steps):
            p_hat = self._right_matvec_rank1_ema(p_prev, q_prev, a_t, q, beta2)
            p_hat_norm = p_hat.norm(2)
            # Very small norms are numerically unstable; keep warm-start direction.
            if (not torch.isfinite(p_hat_norm)) or p_hat_norm.item() <= eps_power:
                p_hat = p_prev
                p_hat_norm = p_hat.norm(2)
                if (not torch.isfinite(p_hat_norm)) or p_hat_norm.item() <= eps_power:
                    # If both current estimate and warm start are tiny, rebuild
                    # a safe direction from a uniform right vector.
                    p_hat = torch.mv(a_t, q_safe)
                    p_hat_norm = p_hat.norm(2)
            p_dir = p_hat / (p_hat_norm + eps_power)

            q_hat = self._left_matvec_rank1_ema(p_prev, q_prev, a_t, p_dir, beta2)
            q_hat_norm = q_hat.norm(2)
            # Same fallback for q to avoid propagating near-zero / invalid vectors.
            if (not torch.isfinite(q_hat_norm)) or q_hat_norm.item() <= eps_power:
                q_hat = q_prev
                q_hat_norm = q_hat.norm(2)
                if (not torch.isfinite(q_hat_norm)) or q_hat_norm.item() <= eps_power:
                    q_hat = q_safe
                    q_hat_norm = q_hat.norm(2)
            q = q_hat / (q_hat_norm + eps_power)

        # Restore a scaled p for the final rank-1 approximation.
        p = self._right_matvec_rank1_ema(p_prev, q_prev, a_t, q, beta2)
        if not torch.isfinite(p).all():
            p = p_prev
        if not torch.isfinite(q).all():
            q = q_prev / (q_prev.norm(2) + eps_power)
        return p, q

    def _power_iter_current_matrix(self, q_init, a_t, steps, eps_power):
        # Step1 path: track the rank-1 structure of the current A_t only,
        # using q_init as a warm start and without mixing any previous EMA term.
        q = q_init / (q_init.norm(2) + eps_power)
        q_safe = torch.ones_like(q_init)
        q_safe.div_(q_safe.norm(2) + eps_power)

        for _ in range(steps):
            p_hat = torch.mv(a_t, q)
            p_hat_norm = p_hat.norm(2)
            if (not torch.isfinite(p_hat_norm)) or p_hat_norm.item() <= eps_power:
                p_hat = torch.mv(a_t, q_safe)
                p_hat_norm = p_hat.norm(2)
            p_dir = p_hat / (p_hat_norm + eps_power)

            q_hat = torch.mv(a_t.transpose(0, 1), p_dir)
            q_hat_norm = q_hat.norm(2)
            if (not torch.isfinite(q_hat_norm)) or q_hat_norm.item() <= eps_power:
                q_hat = q_safe
                q_hat_norm = q_hat.norm(2)
            q = q_hat / (q_hat_norm + eps_power)

        p = torch.mv(a_t, q)
        if not torch.isfinite(p).all():
            p = torch.mv(a_t, q_safe)
        if not torch.isfinite(q).all():
            q = q_init / (q_init.norm(2) + eps_power)
        return p, q

    def _get_rank1_beta2_t(self, step_t):
        beta2_t = 1.0 - float(step_t) ** (-0.8)
        return min(max(beta2_t, 0.0), 1.0 - 1e-12)

    def _compute_rank1_debug_stats(
        self,
        p_prev,
        q_prev,
        p_new,
        q_new,
        a_t,
        beta2,
        eps_sq,
        eps_param,
        eps_power,
    ):
        q_prev_norm = q_prev.norm(2)
        q_new_norm = q_new.norm(2)
        q_prev_cosine = torch.dot(q_new, q_prev) / (q_new_norm * q_prev_norm + eps_power)
        prev_term_frob = beta2 * p_prev.norm(2) * q_prev_norm
        cur_term_frob = (1.0 - beta2) * a_t.norm(2)

        u = torch.outer(p_new, q_new)
        if not torch.isfinite(u).all():
            u = torch.nan_to_num(u, nan=eps_sq, posinf=eps_sq, neginf=eps_sq)

        denom = u.clamp_min(eps_sq).sqrt_().add_(eps_param)
        denom_flat = denom.reshape(-1)
        max_quantile_elems = 131072
        if denom_flat.numel() > max_quantile_elems:
            stride = (denom_flat.numel() + max_quantile_elems - 1) // max_quantile_elems
            denom_flat = denom_flat[::stride]
        denom_quantiles = torch.quantile(
            denom_flat,
            torch.tensor([0.5, 0.95, 0.99], device=denom_flat.device, dtype=denom_flat.dtype),
        )
        frac_negative_u = (u < 0).float().mean()

        return {
            "p_norm": float(p_new.norm(2).item()),
            "q_norm": float(q_new_norm.item()),
            "q_prev_cosine": float(q_prev_cosine.item()),
            "rank1_prev_term_frob": float(prev_term_frob.item()),
            "rank1_cur_term_frob": float(cur_term_frob.item()),
            "rank1_prev_over_cur": float((prev_term_frob / (cur_term_frob + eps_power)).item()),
            "u_min": float(u.min().item()),
            "u_mean": float(u.mean().item()),
            "u_max": float(u.max().item()),
            "frac_negative_u": float(frac_negative_u.item()),
            "denom_min": float(denom.min().item()),
            "denom_mean": float(denom.mean().item()),
            "denom_max": float(denom.max().item()),
            "denom_p50": float(denom_quantiles[0].item()),
            "denom_p95": float(denom_quantiles[1].item()),
            "denom_p99": float(denom_quantiles[2].item()),
        }

    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        with torch.no_grad():
            for group in self.param_groups:
                beta1, beta2 = group["betas"]
                eps_sq, eps_param, eps_power = group["eps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue

                    grad = p.grad.data
                    if grad.dtype in {torch.float16, torch.bfloat16}:
                        grad = grad.float()
                    if grad.is_sparse:
                        raise RuntimeError("Rank1EMA does not support sparse gradients.")

                    grad = grad.float()
                    state = self.state[p]
                    rank1_info = self._get_rank1_matrix_info(grad.shape)
                    use_rank1 = rank1_info["use_rank1"]
                    grad_matrix = grad.reshape(rank1_info["matrix_shape"]) if use_rank1 else grad

                    if len(state) == 0:
                        state["step"] = 0
                        # First moment EMA of gradients.
                        if use_rank1:
                            state["exp_avg"] = torch.zeros(
                                rank1_info["matrix_shape"],
                                device=grad.device,
                                dtype=torch.float32,
                            )
                            state["rank1_original_shape"] = rank1_info["original_shape"]
                            state["rank1_matrix_shape"] = rank1_info["matrix_shape"]
                            state["rank1_split_index"] = rank1_info["reshape_split_index"]
                        else:
                            state["exp_avg"] = torch.zeros_like(grad, dtype=torch.float32)
                        if use_rank1:
                            cols = rank1_info["matrix_shape"][1]
                            rows = rank1_info["matrix_shape"][0]
                            rank1_q = torch.ones(cols, device=grad.device, dtype=torch.float32)
                            rank1_q.div_(rank1_q.norm(2) + eps_power)
                            rank1_p = torch.zeros(rows, device=grad.device, dtype=torch.float32)
                            state["rank1_q"] = rank1_q
                            state["rank1_p"] = rank1_p
                        else:
                            state["exp_avg_sq"] = torch.zeros_like(grad, dtype=torch.float32)

                    state["step"] += 1
                    step_t = state["step"]

                    exp_avg = state["exp_avg"]
                    exp_avg.mul_(beta1).add_(grad_matrix, alpha=1.0 - beta1)
                    exp_avg_hat = exp_avg / (1.0 - beta1 ** step_t)

                    if use_rank1:
                        beta2_t = self._get_rank1_beta2_t(step_t)
                        matrix_shape = rank1_info["matrix_shape"]
                        p_shape = (matrix_shape[0],)
                        q_shape = (matrix_shape[1],)
                        if state["rank1_p"].shape != p_shape:
                            raise RuntimeError(
                                "Rank1EMA state shape mismatch: "
                                f"rank1_p expected {p_shape}, got {tuple(state['rank1_p'].shape)}"
                            )
                        if state["rank1_q"].shape != q_shape:
                            raise RuntimeError(
                                "Rank1EMA state shape mismatch: "
                                f"rank1_q expected {q_shape}, got {tuple(state['rank1_q'].shape)}"
                            )

                        a_t = grad_matrix.pow(2)
                        if step_t == 1:
                            # Step1 is an explicit initialization branch:
                            # start from q0 = normalized ones, initialize p0 = A0 q0,
                            # then run power iteration on A0 only.
                            q_init = state["rank1_q"]
                            p_prev = torch.zeros_like(state["rank1_p"])
                            q_prev = q_init
                            iter_steps = group["power_iter_steps_init"]
                            p_new, q_new = self._power_iter_current_matrix(
                                q_init=q_init,
                                a_t=a_t,
                                steps=iter_steps,
                                eps_power=eps_power,
                            )
                        else:
                            p_prev = state["rank1_p"]
                            q_prev = state["rank1_q"]
                            p_new, q_new = self._power_iter_rank1(
                                p_prev=p_prev,
                                q_prev=q_prev,
                                a_t=a_t,
                                beta2=beta2_t,
                                steps=group["power_iter_steps"],
                                eps_power=eps_power,
                            )
                        state["rank1_p"] = p_new
                        state["rank1_q"] = q_new

                        state["rank1_debug_stats"] = self._compute_rank1_debug_stats(
                            p_prev=p_prev,
                            q_prev=q_prev,
                            p_new=p_new,
                            q_new=q_new,
                            a_t=a_t,
                            beta2=beta2_t,
                            eps_sq=eps_sq,
                            eps_param=eps_param,
                            eps_power=eps_power,
                        )
                        denom = torch.outer(p_new, q_new)
                        if not torch.isfinite(denom).all():
                            # Conservative protection for inf/nan before sqrt.
                            denom = torch.nan_to_num(denom, nan=eps_sq, posinf=eps_sq, neginf=eps_sq)
                        denom = denom.clamp_min(eps_sq).sqrt_().add_(eps_param)
                        update = exp_avg_hat / denom
                    else:
                        exp_avg_sq = state["exp_avg_sq"]
                        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                        denom = exp_avg_sq.clamp_min(eps_sq).sqrt().add_(eps_param)
                        if not torch.isfinite(denom).all():
                            denom = torch.nan_to_num(
                                denom, nan=eps_param, posinf=eps_param, neginf=eps_param
                            )
                        update = exp_avg_hat / denom

                    if not torch.isfinite(update).all():
                        update = torch.nan_to_num(update, nan=0.0, posinf=0.0, neginf=0.0)

                    if group["weight_decay"] != 0:
                        p.data.add_(p.data, alpha=-group["weight_decay"] * group["lr"])

                    update_to_apply = update.reshape(rank1_info["original_shape"]) if use_rank1 else update
                    p.data.add_(update_to_apply.to(p.data.dtype), alpha=-group["lr"])

        return loss
