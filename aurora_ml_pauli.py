"""
aurora_ml_pauli.py — AURORA Component 4: E(3)-Equivariant ML Pauli Predictor
═════════════════════════════════════════════════════════════════════════════
Replaces the analytically intractable Pauli-exclusion overlap integrals between
anisotropic l_max=2 wavepackets with a strictly local, E(3)-equivariant neural
network.

Architecture (Allegro / NequIP style — strictly pairwise, no message passing)
──────────────────────────────────────────────────────────────────────────────
1. Overlap factor  f_ij = (1 + r² / (s_i² + s_j²))^{-3}
   Gaussian wavepacket overlap; kills Pauli term when packets are far apart.

2. Geometry        Y_ij = SphericalHarmonics(r̂_ij)    [Np, 9]
   e3nn computes the l=0,1,2 normalised real spherical harmonics of the
   inter-electron unit vector.  No manual CG coefficients.

3. Invariants      inv_ij = FCTP(c_j, Y_ij) → [Np, 9]
   FullyConnectedTensorProduct couples the j-th wavepacket's shape
   (irreps "1x0e + 1x1o + 1x2e") with the geometric Y_ij under Clebsch-Gordan
   coefficients.  Output is 9 invariant (l=0) scalars per pair — rotationally
   invariant by construction.

4. Spin segregation
   inv_same[k] = inv_ij if spin[i]==spin[j] else 0   (same-spin Pauli channel)
   inv_opp[k]  = inv_ij if spin[i]!=spin[j] else 0   (anti-aligned channel)
   Physical: Pauli exclusion is strongest between same-spin electrons.

5. MLP             E_ml = MLP([inv_same | inv_opp | s_i | s_j])   [Np]
   Input: 9+9+1+1 = 20 features.

6. Envelope        E_Pauli = f_ij · Softplus(E_ml) · exp(-α · r)
   - Softplus ensures E_ml > 0 (repulsion only — no unphysical ML attraction)
   - exp(-α r) guarantees asymptotic decay to zero
   - f_ij ensures near-zero Pauli when packets do not overlap

Equivariance
────────────
Under a global rotation R ∈ SO(3):
  c_lm transforms as a rank-l tensor  (handled by e3nn Irreps)
  Y_lm(r̂) transforms as a rank-l tensor (handled by e3nn SphericalHarmonics)
  FCTP output is l=0  → invariant scalar → no broken symmetry

References
──────────
  Musaelian et al. (Allegro, 2023): pairwise equivariant descriptors
  Batzner et al. (NequIP, 2022): equivariant MLP readout
  Glick et al. (AP-Net, 2024): component-wise ML for exchange repulsion
  Chen et al. (CLIFF, 2023): analytical decay envelope for physical asymptotics
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# Irreps string for l_max=2 Au/Ag wavepackets
# l=0 (s): 1 component — even parity
# l=1 (p): 3 components — odd parity (angular momentum = 1)
# l=2 (d): 5 components — even parity
# Total: 9 coefficients, matching AuroraActiveSpace.N_COEFFS
_WAVEPACKET_IRREPS = "1x0e + 1x1o + 1x2e"
_N_INVARIANTS      = 9    # number of l=0 scalars from FCTP output


class AuroraMLPauliPredictor(nn.Module):
    """Strictly pairwise E(3)-equivariant Pauli repulsion predictor.

    Parameters
    ----------
    hidden_features : int  width of the hidden MLP layers (default 64)
    device          : str  torch device string
    """

    def __init__(self, hidden_features: int = 64, device: str = 'cpu'):
        super().__init__()
        self._device = device

        # ── e3nn irreps ───────────────────────────────────────────────────────
        self.shape_irreps  = o3.Irreps(_WAVEPACKET_IRREPS)   # c_lm input
        self.geom_irreps   = o3.Irreps(_WAVEPACKET_IRREPS)   # Y_lm(r̂_ij) input
        self.scalar_irreps = o3.Irreps(f"{_N_INVARIANTS}x0e")  # invariant output

        assert self.shape_irreps.dim == 9, "Irreps dim must be 9 for l_max=2"

        # ── FullyConnectedTensorProduct ───────────────────────────────────────
        # Allegro-style: couples c_j (shape) with Y_ij (geometry) pair-by-pair.
        # No message passing across the graph — strictly local interaction.
        # e3nn internally uses Clebsch-Gordan coefficients; we do not touch them.
        self.tensor_product = o3.FullyConnectedTensorProduct(
            self.shape_irreps,   # input 1: j-wavepacket shape
            self.geom_irreps,    # input 2: geometry Y_lm(r̂_ij)
            self.scalar_irreps,  # output:  9 invariant scalars
        ).to(device)

        # ── Spherical harmonics evaluator ─────────────────────────────────────
        # SphericalHarmonics normalises the input vector internally.
        # normalization='component' matches the FCTP weight convention in e3nn.
        self.sh = o3.SphericalHarmonics(
            self.geom_irreps,
            normalize=True,
            normalization='component',
        )

        # ── MLP: 20 input features → hidden → 1 output per pair ──────────────
        # 9  (inv_same) + 9 (inv_opp) + 1 (s_i) + 1 (s_j) = 20
        n_in = _N_INVARIANTS + _N_INVARIANTS + 1 + 1
        assert n_in == 20, f"Expected 20 MLP inputs, got {n_in}"

        self.mlp = nn.Sequential(
            nn.Linear(n_in, hidden_features),
            nn.SiLU(),
            nn.Linear(hidden_features, hidden_features),
            nn.SiLU(),
            nn.Linear(hidden_features, 1),
        ).to(device)

        # ── Learnable exponential decay exponent α > 0 ────────────────────────
        # α = 2.0 Å⁻¹ at init (reasonable for atomic-scale repulsion)
        self.log_alpha = nn.Parameter(
            torch.tensor(math.log(2.0), device=device))

        self._init_mlp()

    # ─────────────────────────────────────────────────────────────────────────

    def _init_mlp(self):
        """Xavier-uniform init for MLP weights; biases to small positive value.

        The small positive bias pushes pre-softplus outputs above 0, so early
        training has a meaningful (non-zero) Pauli signal to differentiate.
        """
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.01)

    # ─────────────────────────────────────────────────────────────────────────
    # Forward pass
    # ─────────────────────────────────────────────────────────────────────────

    def forward(self,
                x:     torch.Tensor,   # [Ne, 3]   wavepacket centres (Å)
                log_s: torch.Tensor,   # [Ne]       log-widths
                c_lm:  torch.Tensor,   # [Ne, 9]   shape coefficients
                spin:  torch.Tensor,   # [Ne]       +1 or -1
               ) -> torch.Tensor:
        """Compute total ML Pauli repulsion energy (kcal/mol).

        Input validation
        ────────────────
        All four tensors must be on the same device and have consistent Ne.
        No Python loops over atoms or pairs — all operations are batched.
        """
        Ne  = x.shape[0]
        dev = x.device

        # ── Shape guards ──────────────────────────────────────────────────────
        assert log_s.shape == (Ne,),     f"log_s: expected ({Ne},), got {log_s.shape}"
        assert c_lm.shape  == (Ne, 9),   f"c_lm:  expected ({Ne}, 9), got {c_lm.shape}"
        assert spin.shape  == (Ne,),     f"spin:  expected ({Ne},),   got {spin.shape}"

        if Ne < 2:
            # No pairs possible — Pauli energy is zero
            return torch.zeros(1, device=dev).squeeze()

        alpha = torch.exp(self.log_alpha)

        # ── Build all ordered pairs (i, j), i ≠ j ────────────────────────────
        # torch.meshgrid gives all N²-N directed pairs; upper triangle only
        # would miss antisymmetric spin effects, so we keep all directed pairs
        # and divide by 2 at the end to avoid double-counting.
        idx      = torch.arange(Ne, device=dev)
        ii, jj   = torch.meshgrid(idx, idx, indexing='ij')   # [Ne, Ne] each
        pair_mask = (ii != jj)                                # exclude self-pairs
        i_idx     = ii[pair_mask]    # [Np]
        j_idx     = jj[pair_mask]    # [Np]
        Np = i_idx.shape[0]

        # ── Pairwise displacement vectors and distances ────────────────────────
        r_vec  = x[j_idx] - x[i_idx]                          # [Np, 3]
        r_dist = r_vec.norm(dim=-1).clamp(min=1e-8)            # [Np]

        # ── Wavepacket widths for each pair ───────────────────────────────────
        s      = torch.exp(log_s)                              # [Ne]  always > 0
        s_i    = s[i_idx]                                      # [Np]
        s_j    = s[j_idx]                                      # [Np]

        # ── Step 1: Gaussian overlap factor ───────────────────────────────────
        # f_ij = (1 + r² / (s_i² + s_j²))^{-3}
        # → 1 when r=0 (maximal overlap), → 0 as r → ∞
        # This is an approximation to ∫ ψ_i ψ_j dV for two isotropic Gaussians.
        f_ij = (1.0 + r_dist.pow(2) /
                (s_i.pow(2) + s_j.pow(2)).clamp(min=1e-10)).pow(-3)   # [Np]

        # ── Step 2: Spherical harmonics of the inter-electron unit vector ──────
        # e3nn SphericalHarmonics normalises r_vec internally; we pass raw vectors.
        # Output shape: [Np, 9]  (l=0,1,2 components packed)
        Y_ij = self.sh(r_vec)   # [Np, 9]

        # ── Step 3: Invariant generation via e3nn FCTP ────────────────────────
        # FCTP(c_j, Y_ij) contracts the j-electron shape c_j with the geometric
        # Y_ij using Clebsch-Gordan coupling under the constraint that the output
        # has l=0 (invariant).  This computes the angular overlap of the j-th
        # wavepacket's orbital lobe with the direction to the i-th electron.
        c_j        = c_lm[j_idx]                               # [Np, 9]
        invariants = self.tensor_product(c_j, Y_ij)            # [Np, 9]

        # ── Step 4: Spin segregation ───────────────────────────────────────────
        # Pauli exclusion is strongest between same-spin electrons (Fermi hole).
        # We split invariants into two channels so the MLP can learn different
        # coupling strengths for σ-σ (same) vs. σ-τ (opposite) spin pairs.
        same_spin = (spin[i_idx] == spin[j_idx]).float().unsqueeze(-1)  # [Np, 1]
        opp_spin  = 1.0 - same_spin                                     # [Np, 1]
        inv_same  = invariants * same_spin   # [Np, 9] — non-zero for same-spin pairs
        inv_opp   = invariants * opp_spin    # [Np, 9] — non-zero for opp-spin pairs

        # ── Step 5: MLP prediction ─────────────────────────────────────────────
        # Concatenate along feature dimension: [Np, 20]
        mlp_in = torch.cat([
            inv_same,                    # 9 same-spin invariants
            inv_opp,                     # 9 opposite-spin invariants
            s_i.unsqueeze(-1),           # 1 width of i-th electron
            s_j.unsqueeze(-1),           # 1 width of j-th electron
        ], dim=-1)                       # [Np, 20]

        E_ml = self.mlp(mlp_in).squeeze(-1)   # [Np]

        # ── Step 6: Physical envelope (positive, asymptotically decaying) ─────
        # Softplus ensures E_ml > 0 → Pauli repulsion only, never attraction.
        # f_ij · exp(-α·r) provides the required short-range localisation.
        E_Pauli = f_ij * F.softplus(E_ml) * torch.exp(-alpha * r_dist)   # [Np]

        # Divide by 2: each directed pair (i,j) and (j,i) counted once each,
        # but the physical interaction is symmetric → sum is double-counted.
        return E_Pauli.sum() * 0.5

    # ─────────────────────────────────────────────────────────────────────────
    # Diagnostics
    # ─────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def pairwise_table(self,
                       x:     torch.Tensor,
                       log_s: torch.Tensor,
                       c_lm:  torch.Tensor,
                       spin:  torch.Tensor) -> dict:
        """Return per-pair Pauli energies as a dict for debugging / logging.

        Returns a dict with keys:
          'i', 'j'         : pair indices (LongTensor [Np])
          'r_dist'         : inter-electron distances [Np]
          'f_ij'           : overlap factors [Np]
          'E_Pauli_pair'   : per-pair energy [Np]
          'same_spin_mask' : bool tensor [Np]
        """
        Ne  = x.shape[0]
        dev = x.device
        if Ne < 2:
            return {}

        alpha = torch.exp(self.log_alpha)
        idx   = torch.arange(Ne, device=dev)
        ii, jj = torch.meshgrid(idx, idx, indexing='ij')
        pair_mask = ii != jj
        i_idx, j_idx = ii[pair_mask], jj[pair_mask]

        r_vec  = x[j_idx] - x[i_idx]
        r_dist = r_vec.norm(dim=-1).clamp(min=1e-8)
        s = torch.exp(log_s)
        s_i, s_j = s[i_idx], s[j_idx]
        f_ij = (1.0 + r_dist.pow(2) / (s_i.pow(2) + s_j.pow(2)).clamp(min=1e-10)).pow(-3)

        Y_ij    = self.sh(r_vec)
        c_j     = c_lm[j_idx]
        invs    = self.tensor_product(c_j, Y_ij)
        same    = (spin[i_idx] == spin[j_idx]).float().unsqueeze(-1)
        mlp_in  = torch.cat([invs * same, invs * (1 - same),
                              s_i.unsqueeze(-1), s_j.unsqueeze(-1)], dim=-1)
        E_ml    = self.mlp(mlp_in).squeeze(-1)
        E_pair  = f_ij * F.softplus(E_ml) * torch.exp(-alpha * r_dist)

        return {
            'i':              i_idx,
            'j':              j_idx,
            'r_dist_A':       r_dist,
            'f_ij':           f_ij,
            'E_Pauli_pair':   E_pair,
            'same_spin_mask': (spin[i_idx] == spin[j_idx]),
        }

    def extra_repr(self) -> str:
        n_tp = sum(p.numel() for p in self.tensor_product.parameters())
        n_mlp = sum(p.numel() for p in self.mlp.parameters())
        return (f"irreps='{_WAVEPACKET_IRREPS}', hidden={self.mlp[0].out_features}, "
                f"n_params_tp={n_tp}, n_params_mlp={n_mlp}")
