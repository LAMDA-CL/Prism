"""
Improved Elastic Weight Consolidation (IEWC) from
"Improved Elastic Weight Consolidation as an Optimization Constraint for Continual Learning"
Paper: https://arxiv.org/abs/2611.16039
Code: https://github.com/Axym-Labs/iewc

IEWC keeps the EWC penalty on the LoRA weights (``method/custom/ewc``) and only changes the
diagonal importance computed at the end of each task. Each sample contributes its squared
LoRA gradient divided by the squared norm of its loss gradient w.r.t. the logits, so samples
the model already fits well are not down-weighted by their small loss gradient:

    F = (1 / N) * sum_n g_n^2 / (s_n + tau),    s_n = ||dl_n / dlogits_n||^2,

with ``tau = iewc_kappa * median{s_n : s_n > 0}``. The importance uses per-sample gradients
(EWC here uses squared batch gradients), so ``ewc_lambda`` has to be tuned separately.
"""

from __future__ import annotations

import gc
from typing import Any, Dict, List

import torch
import torch.nn as nn

from method.custom.ewc.integration import (
    EwcIntegration,
    _fisher_one_backward,
    _infer_batch_size,
    _iter_lora_named_parameters,
    _split_batch_rows,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("iewc")
class IewcIntegration(EwcIntegration):
    def __init__(self, config: Any):
        super().__init__(config)
        self.iewc_kappa: float = float(getattr(config, "iewc_kappa", 1e-2))

    def _output_scale(self, logit_grads: torch.Tensor) -> torch.Tensor:
        """``s_n`` from the loss gradient w.r.t. the logits of one sample (identity metric)."""
        return logit_grads.float().pow(2).sum()

    def _zero_grad(self, model: nn.Module, trainer: Any) -> None:
        if getattr(trainer, "deepspeed", None) is not None:
            trainer.deepspeed.zero_grad()
        else:
            model.zero_grad(set_to_none=True)

    def _fisher_samples(self, trainer: Any) -> List[Dict[str, Any]]:
        """Single-row inputs from the first ``ewc_fisher_batches`` training batches."""
        loader = trainer.get_train_dataloader()
        samples: List[Dict[str, Any]] = []
        for i, batch in enumerate(loader):
            if i >= max(1, self.ewc_fisher_batches):
                break
            bs = _infer_batch_size(batch)
            samples.extend(_split_batch_rows(batch, j, j + 1, bs) for j in range(bs))
        return samples

    def _estimate_fisher_diagonal(self, model: nn.Module, trainer: Any, task_id: int) -> None:
        was_training = model.training
        model.eval()
        self._ewc_skip_penalty_for_fisher = True
        try:
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
            samples = self._fisher_samples(trainer)

            # pass 1: s_n from the loss gradient w.r.t. the logits only
            scales: List[float] = []
            for sample in samples:
                with torch.enable_grad():
                    outputs = model(**trainer._prepare_inputs(sample))
                    loss, logits = getattr(outputs, "loss", None), getattr(outputs, "logits", None)
                    if loss is None or logits is None or not loss.requires_grad:
                        scales.append(0.0)
                        continue
                    (logit_grads,) = torch.autograd.grad(loss, logits)
                scales.append(float(self._output_scale(logit_grads)))
                del outputs, loss, logits, logit_grads
            positive = torch.tensor([s for s in scales if s > 0])
            tau = self.iewc_kappa * positive.median().item() if len(positive) > 0 else 0.0

            # pass 2: per-sample LoRA gradients, weighted by 1 / (s_n + tau)
            accum: Dict[str, torch.Tensor] = {
                name: torch.zeros(p.numel(), dtype=torch.float32)
                for name, p in _iter_lora_named_parameters(model)
            }
            for sample, s in zip(samples, scales):
                if s + tau <= 0:
                    continue
                self._zero_grad(model, trainer)
                with torch.enable_grad():
                    outputs = model(**trainer._prepare_inputs(sample))
                    loss = getattr(outputs, "loss", None)
                    if loss is None:
                        continue
                    _fisher_one_backward(trainer, loss)
                for name, p in _iter_lora_named_parameters(model):
                    if p.grad is not None:
                        accum[name] += p.grad.detach().float().cpu().view(-1).pow(2) / (s + tau)
            self._zero_grad(model, trainer)
            for name in accum:
                accum[name] /= float(max(1, len(samples)))
            self._fisher[int(task_id)] = accum
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            self._ewc_skip_penalty_for_fisher = False

        if was_training:
            model.train()

    def get_inference_config(self) -> Dict[str, Any]:
        cfg = super().get_inference_config()
        cfg["iewc_kappa"] = self.iewc_kappa
        return cfg
