import torch
from torch import optim

class AdamW(optim.Optimizer):
    def __init__(self, params, eps, betas, lr, weight_decay):
        defaults = dict(
            eps=eps,
            betas=betas,
            lr=lr,
            weight_decay=weight_decay
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            eps = group["eps"]
            beta1, beta2 = group["betas"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                m = state["m"]
                v = state["v"]
                state["step"] += 1
                step = state["step"]
                m.mul_(beta1).add_(grad, alpha=1-beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1-beta2)
                bias_correction1 = 1 - beta1**step
                bias_correction2 = 1 - beta2**step
                step_size = lr / bias_correction1
                denom = (v / bias_correction2).sqrt().add_(eps)
                p.addcdiv_(m, denom, value=-step_size)
                if weight_decay != 0:
                    p.add_(p, alpha=-lr*weight_decay)
