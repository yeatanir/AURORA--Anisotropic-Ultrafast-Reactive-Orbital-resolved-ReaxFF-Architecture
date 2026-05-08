"""Path A — Parity/Pairing Shell Correction.

Standalone module, no AURORA src/ imports.

Physics:
  E_pair = -Delta0 * P_even(N_e) * f_small(N) * f_compact(z_bar) * g_cluster(R)

where:
  P_even  — integer 0 or 1 based on N_e parity (NOT differentiable through N_e)
  f_small — exponential decay with cluster size N
  f_compact — sigmoid of mean coordination z_bar (geometry-based)
  g_cluster — sigmoid gate that suppresses correction for bulk-like coordination

Gradients flow through f_compact and g_cluster (both depend on positions),
but NOT through P_even (it is a Python int, computed from integer N_e).
This is physically correct: the parity rule is a discrete selection, while
geometry modulates the magnitude of the correction.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from aurora_shell_common import (
    count_valence_electrons,
    parity_projector,
    smooth_coordination,
    cluster_gate,
)


class ParityShellCorrection(nn.Module):
    """Parity/pairing shell correction.

    Parameters
    ----------
    Delta0 : float
        Pairing energy scale (kcal/mol). Positive → stabilises even-N_e.
    N_decay : float
        Decay length for f_small = exp(-(N-2)/N_decay). Larger = slower decay.
    alpha : float
        Steepness of f_compact sigmoid.
    z0 : float
        Coordination number at which f_compact = 0.5.
    """

    def __init__(
        self,
        Delta0: float = 20.0,
        N_decay: float = 1.5,
        alpha: float = 1.0,
        z0: float = 1.0,
    ):
        super().__init__()
        self.Delta0 = nn.Parameter(torch.tensor(float(Delta0)))
        self.N_decay = nn.Parameter(torch.tensor(float(N_decay)))
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        self.z0 = nn.Parameter(torch.tensor(float(z0)))

    def forward(
        self, positions: torch.Tensor, n_atoms: int, charge: int
    ) -> dict:
        """Compute parity shell correction.

        Parameters
        ----------
        positions : torch.Tensor, shape [N, 3], Angstrom
        n_atoms : int
        charge : int  (0, -1, +1)

        Returns
        -------
        dict with keys:
            'energy' : torch scalar (kcal/mol, negative means stabilising)
            'diagnostics' : dict of scalar values for inspection
        """
        N = n_atoms
        N_e = count_valence_electrons(N, charge)
        P_even = parity_projector(N_e)  # Python int: 0 or 1

        # Smooth coordination (geometry-dependent)
        z_bar = smooth_coordination(positions)

        # f_small: exponential decay with cluster size
        # N_decay must stay positive; use softplus for stability
        N_decay_pos = torch.nn.functional.softplus(self.N_decay) + 1e-4
        f_small = torch.exp(-torch.tensor(float(N - 2), dtype=positions.dtype,
                                          device=positions.device) / N_decay_pos)

        # f_compact: sigmoid gate on coordination
        f_compact = torch.sigmoid(self.alpha * (z_bar - self.z0))

        # g_cluster: suppresses correction for bulk-like clusters
        g_cluster = cluster_gate(positions)

        # Pairing energy
        # P_even is a Python int; multiplying by a tensor makes the result a tensor
        # but the gradient is zero through P_even (discrete step).
        E_pair = -(self.Delta0 * float(P_even) * f_small * f_compact * g_cluster)

        diagnostics = {
            "N": N,
            "charge": charge,
            "N_e": N_e,
            "parity": N_e % 2,
            "P_even": P_even,
            "z_bar": float(z_bar.detach()),
            "f_small": float(f_small.detach()),
            "f_compact": float(f_compact.detach()),
            "g_cluster": float(g_cluster.detach()),
            "E_pair": float(E_pair.detach()),
        }

        return {"energy": E_pair, "diagnostics": diagnostics}
