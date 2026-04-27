"""Valence coupling from explicit carrier ownership observables."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn


class AuroraValenceCorrection(nn.Module):
    _lambda_warned: bool = False

    def __init__(self,
                 elements: List[str],
                 lambda_default: float = 0.0,
                 k_val: float = 0.1,
                 device: Optional[torch.device | str] = None):
        super().__init__()
        device = torch.device(device) if device is not None else None
        kwargs = {"dtype": torch.float32}
        if device is not None:
            kwargs["device"] = device
        self.elements = list(elements)
        self.register_buffer("lambda_Z", torch.full((len(elements),), lambda_default, **kwargs))
        self.k_val = nn.Parameter(torch.tensor(k_val, **kwargs))

    def forward(self, q: torch.Tensor, ownership: torch.Tensor) -> Dict[str, torch.Tensor]:
        if not AuroraValenceCorrection._lambda_warned and bool((self.lambda_Z != 0).any()):
            print(
                "WARNING: valence coupling is active (lambda_Z != 0). "
                "Ensure ovcor coupling has been validated before enabling."
            )
            AuroraValenceCorrection._lambda_warned = True
        if ownership.numel() == 0:
            zero = q.sum() * 0.0 if q.numel() else self.k_val * 0.0
            return {"valence_shift": torch.empty((ownership.shape[0],), dtype=ownership.dtype, device=ownership.device), "E_valence_corr": zero}
        carrier_charge_on_atom = (ownership * q[None, :]).sum(dim=1)
        shift = self.lambda_Z.to(ownership.device, ownership.dtype) * carrier_charge_on_atom
        E = self.k_val.clamp(min=0.0) * shift.pow(2).sum()
        return {"valence_shift": shift, "E_valence_corr": E}
