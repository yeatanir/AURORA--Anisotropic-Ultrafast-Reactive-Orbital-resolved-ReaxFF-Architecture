"""
aurora_host_lattice.py — AURORA Component 2: Clean ReaxFF Host Lattice
═══════════════════════════════════════════════════════════════════════
Pure PyTorch reimplementation of van Duin's poten.f subroutines.
Each method maps 1-to-1 to a named Fortran subroutine; equations are
transcribed verbatim with the same variable names where possible.

Fortran source: poten.f + reac.f (Adri van Duin, Caltech 2001-2010)

Subroutines replicated
──────────────────────
  srtbon1 (reac.f  L4902) — raw bond order from distances
  boncor  (poten.f L145)  — BO correction for over-coord + 1-3 bonds
  covbon  (poten.f L488)  — E_bond (sigma Morse + pi/pi2 linear)
  lonpar  (poten.f L392)  — E_lp  (lone pair energy)
  ovcor   (poten.f L731)  — E_over + E_under (coordination penalty)
  valang  (poten.f L1288) — E_ang + E_pen + E_coa (valency angle)
  nonbonnoinS (poten.f L2276) — E_vdW (shielded Morse) + Coulomb
  charges (reac.f  L2844) — EEM charge equilibration (ncha=3 shielded)

Extensions vs. vanilla poten.f
────────────────────────────────
  + ACKS2 kinetic term in EEM matrix (Verstraelen 2012, PRB 85 144104)
      A_ij -= λ · bsoft(r_ij),   A_ii += λ · Σ_j bsoft(r_ij)
      bsoft(r) = relu(1 − r/r_c)³
  + V_ext parameter: external potential from AuroraCoupler shifts
      χ_eff[i] = χ[i] + V_ext[i]   (polarises ACKS2 charges)

Units throughout: Å · kcal/mol · e · amu
  K_Coulomb = 332.063  kcal·Å/(mol·e²)

Parameter indexing
──────────────────
  n_elem    : number of distinct element types (0-based integer codes)
  atom_types: LongTensor [N] mapping each atom to its element code

  Per-element parameters  : shape [n_elem]
  Per-bond-pair parameters: shape [n_elem, n_elem]  (symmetric)
  Per-angle-triple params : shape [n_elem, n_elem, n_elem]
  Global (vpar) parameters: scalar nn.Parameter each

  At run time, per-atom values are gathered via atom_types indexing;
  per-pair values via (atom_types[i], atom_types[j]) 2-D indexing.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_K       = 332.063      # kcal·Å/(mol·e²) — Coulomb constant in MD units
_CO2     = 332.0638     # same, matching poten.f nonbonnoinS exactly
_CUTOFF  = 0.001        # BO threshold (cutoff in srtbon1)
_CUTOF2  = 0.001        # secondary BO cutoff for angle terms
_DEG2RAD = math.pi / 180.0


# ──────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ──────────────────────────────────────────────────────────────────────────────

def _safe_pow(x: torch.Tensor, p) -> torch.Tensor:
    """x^p with x clamped away from 0 to avoid NaN in autograd."""
    return x.clamp(min=1e-10).pow(p)


def _floor_even(x: torch.Tensor) -> torch.Tensor:
    """2*floor(x/2)  —  Fortran: 2.0*int(vund/2.0)."""
    return 2.0 * torch.floor(x / 2.0)


# ──────────────────────────────────────────────────────────────────────────────
# Main module
# ──────────────────────────────────────────────────────────────────────────────

class AuroraHostLattice(nn.Module):
    """
    Clean ReaxFF host lattice energy function.

    Construction arguments
    ----------------------
    n_elem        : int           number of element types (0-based)
    atom_types    : LongTensor    [N]  element code per atom
    ovc_map       : BoolTensor    [n_elem, n_elem]  per-pair ovc flag (boncor)
    v13cor_map    : BoolTensor    [n_elem, n_elem]  per-pair v13cor flag
    has_pi_map    : BoolTensor    [n_elem, n_elem]  pair has pi-BO channel
    has_pi2_map   : BoolTensor    [n_elem, n_elem]  pair has pi2-BO channel
    heavy_mask    : BoolTensor    [n_elem]  True if mass > 21 amu
    valp1_neg_mask: BoolTensor    [n_elem]  True if valp1 < 0 (no under-coord)
    r_cut_bo      : float  BO interaction cutoff (Å)
    r_cut_nb      : float  non-bond cutoff (Å)
    r_cut_acks2   : float  ACKS2 bsoft cutoff (Å)
    device        : str
    """

    def __init__(self,
                 n_elem:         int,
                 atom_types:     torch.Tensor,
                 ovc_map:        torch.Tensor,
                 v13cor_map:     torch.Tensor,
                 has_pi_map:     torch.Tensor,
                 has_pi2_map:    torch.Tensor,
                 heavy_mask:     torch.Tensor,
                 valp1_neg_mask: torch.Tensor,
                 r_cut_bo:       float = 5.0,
                 r_cut_nb:       float = 10.0,
                 r_cut_acks2:    float = 3.0,
                 device:         str   = 'cpu'):
        super().__init__()

        self.n_elem      = n_elem
        self.r_cut_bo    = r_cut_bo
        self.r_cut_nb    = r_cut_nb
        self.r_cut_acks2 = r_cut_acks2

        # ── Static buffers ────────────────────────────────────────────────
        self.register_buffer('atom_types',    atom_types.long())
        self.register_buffer('ovc_map',       ovc_map.bool())
        self.register_buffer('v13cor_map',    v13cor_map.bool())
        self.register_buffer('has_pi_map',    has_pi_map.bool())
        self.register_buffer('has_pi2_map',   has_pi2_map.bool())
        self.register_buffer('heavy_mask',    heavy_mask.bool())
        self.register_buffer('valp1_neg_mask',valp1_neg_mask.bool())

        N  = atom_types.shape[0]
        ne = n_elem
        at = atom_types
        ti = at.unsqueeze(1).expand(N, N)   # [N,N] element type of row atom
        tj = at.unsqueeze(0).expand(N, N)   # [N,N] element type of col atom
        self.register_buffer('ti',     ti)
        self.register_buffer('tj',     tj)
        self.register_buffer('ovc_ij',    ovc_map[ti, tj])
        self.register_buffer('v13cor_ij', v13cor_map[ti, tj])
        self.register_buffer('has_pi',    has_pi_map[ti, tj])
        self.register_buffer('has_pi2',   has_pi2_map[ti, tj])

        # ════════════════════════════════════════════════════════════════════
        # Per-element parameters  [n_elem]
        # ════════════════════════════════════════════════════════════════════
        self.chi     = nn.Parameter(torch.zeros(ne, device=device))
        self.eta     = nn.Parameter(torch.full((ne,), 200.0, device=device))
        self.gam_eem = nn.Parameter(torch.full((ne,), 0.4,   device=device))
        self.stlp    = nn.Parameter(torch.zeros(ne, device=device))
        self.aval    = nn.Parameter(torch.ones(ne,  device=device))
        self.vovun   = nn.Parameter(torch.full((ne,), -3.0,  device=device))
        self.valp1   = nn.Parameter(torch.full((ne,),  6.0,  device=device))
        self.vval1   = nn.Parameter(torch.full((ne,), 10.0,  device=device))
        self.vval4   = nn.Parameter(torch.full((ne,),  2.0,  device=device))
        self.vkac_e  = nn.Parameter(torch.full((ne,),  2.0,  device=device))
        self.vlp1    = nn.Parameter(torch.zeros(ne, device=device))
        self.valf    = nn.Parameter(torch.ones(ne,  device=device))
        self.vval3   = nn.Parameter(torch.ones(ne,  device=device))
        self.bo131   = nn.Parameter(torch.zeros(ne, device=device))
        self.bo132   = nn.Parameter(torch.zeros(ne, device=device))
        self.bo133   = nn.Parameter(torch.zeros(ne, device=device))

        # ════════════════════════════════════════════════════════════════════
        # Per-bond-pair parameters  [n_elem, n_elem]
        # ════════════════════════════════════════════════════════════════════
        self.rob1    = nn.Parameter(torch.full((ne,ne), 2.0,   device=device))
        self.bop1    = nn.Parameter(torch.full((ne,ne), -5.0,  device=device))
        self.bop2    = nn.Parameter(torch.full((ne,ne),  6.0,  device=device))
        self.rob2    = nn.Parameter(torch.full((ne,ne),  1.5,  device=device))
        self.pdp     = nn.Parameter(torch.full((ne,ne), -4.0,  device=device))
        self.ptp     = nn.Parameter(torch.full((ne,ne),  4.0,  device=device))
        self.rob3    = nn.Parameter(torch.full((ne,ne),  1.5,  device=device))
        self.pdo     = nn.Parameter(torch.full((ne,ne), -4.0,  device=device))
        self.popi    = nn.Parameter(torch.full((ne,ne),  4.0,  device=device))
        self.de1     = nn.Parameter(torch.full((ne,ne), 100.0, device=device))
        self.de2     = nn.Parameter(torch.full((ne,ne),   0.0, device=device))
        self.de3     = nn.Parameter(torch.full((ne,ne),   0.0, device=device))
        self.psi_be  = nn.Parameter(torch.full((ne,ne),  10.0, device=device))  # p_be1
        self.psp_be  = nn.Parameter(torch.full((ne,ne),   2.0, device=device))  # p_be2
        self.vover   = nn.Parameter(torch.full((ne,ne),   1.0, device=device))
        self.R0_vdW  = nn.Parameter(torch.full((ne,ne),   3.5, device=device))
        self.D_vdW   = nn.Parameter(torch.full((ne,ne),   0.1, device=device))
        self.alp_vdW = nn.Parameter(torch.full((ne,ne),   9.0, device=device))
        self.gamwco  = nn.Parameter(torch.full((ne,ne),  10.5, device=device))
        self.gamcco  = nn.Parameter(torch.full((ne,ne), 0.125, device=device))

        # ════════════════════════════════════════════════════════════════════
        # Per-angle-triple parameters  [n_elem, n_elem, n_elem]
        # Index order: (type_i, type_j, type_k)  — j is the central atom
        # ════════════════════════════════════════════════════════════════════
        s3 = (ne, ne, ne)
        self.th0    = nn.Parameter(torch.full(s3, 180.0, device=device))
        self.vka    = nn.Parameter(torch.full(s3,   0.0, device=device))
        self.vka3   = nn.Parameter(torch.full(s3,   1.0, device=device))
        self.vkap   = nn.Parameter(torch.full(s3,   0.0, device=device))
        self.vka8   = nn.Parameter(torch.full(s3,   0.0, device=device))
        self.vval2  = nn.Parameter(torch.full(s3,   2.0, device=device))

        # ════════════════════════════════════════════════════════════════════
        # Global parameters  (vpar array in poten.f)
        # ════════════════════════════════════════════════════════════════════
        def gp(v): return nn.Parameter(torch.tensor(float(v), device=device))

        self.p_boc1  = gp(50.0)    # vpar(1)
        self.p_boc2  = gp(9.5469)  # vpar(2)
        self.p_coa2  = gp(26.5)    # vpar(3)
        self.p_ovun7 = gp(-2.5)    # vpar(7)
        self.p_ovun5 = gp(1.0)     # vpar(10)
        self.p_lp1   = gp(65.0)    # vpar(16)
        self.p_val8  = gp(1.0)     # vpar(17)
        self.p_val9  = gp(4.0)     # vpar(18)
        self.p_pen1  = gp(6.0)     # vpar(20)
        self.p_pen2  = gp(15.94)   # vpar(21)
        self.p_pen3  = gp(-7.5)    # vpar(22)
        self.p_vdW1  = gp(1.3)     # vpar(29)
        self.p_coa4  = gp(50.0)    # vpar(31)
        self.p_ovun2 = gp(0.9)     # vpar(32)
        self.p_ovun3 = gp(5.0)     # vpar(33)
        self.p_val10 = gp(1.0)     # vpar(34)
        self.p_coa3  = gp(1.5)     # vpar(39)
        self.p_ovun6 = gp(7.0)     # vpar(9)
        self.p_val15 = gp(0.5)     # vpar(15)

        # ── ACKS2 (Verstraelen 2012) ──────────────────────────────────────
        self.log_lambda_acks2 = nn.Parameter(
            torch.tensor(math.log(0.1), device=device))

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _taper(self, r: torch.Tensor) -> torch.Tensor:
        """Smooth-step taper from 1 at r=swa to 0 at r=r_cut_nb (swa=swb-2)."""
        swb = self.r_cut_nb
        swa = swb - 2.0
        x   = ((r - swa) / (swb - swa)).clamp(0.0, 1.0)
        return 1.0 - x.pow(3) * (6.0 * x.pow(2) - 15.0 * x + 10.0)

    @staticmethod
    def _inv_r_shield(r: torch.Tensor, gamcco: torch.Tensor) -> torch.Tensor:
        """1/(r³ + gamcco)^(1/3)  — poten.f nonbonnoinS L2351."""
        return 1.0 / (r.pow(3) + gamcco.clamp(min=1e-10)).pow(1.0 / 3.0).clamp(min=1e-8)

    # ─────────────────────────────────────────────────────────────────────────
    # Step 1 — Raw bond orders  (reac.f srtbon1 L4994-5026)
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_bo_raw(self, D: torch.Tensor):
        """Compute raw bond orders from distance matrix D [N,N].

        Fortran variable mapping:
          borsi = (1+cutoff)*exp(bop1*(r/rob1)^bop2)
          borpi = exp(pdp*(r/rob2)^ptp)
          borpi2 = exp(pdo*(r/rob3)^popi)
          bosi = borsi - cutoff;  bo = bosi + borpi + borpi2
        """
        ti, tj = self.ti, self.tj

        rob1_ij = self.rob1[ti, tj].clamp(min=1e-4)
        bop1_ij = self.bop1[ti, tj]
        bop2_ij = self.bop2[ti, tj]
        rh2     = _safe_pow(D / rob1_ij, bop2_ij)
        borsi   = (1.0 + _CUTOFF) * torch.exp(bop1_ij * rh2)      # L5020
        bo_s    = (borsi - _CUTOFF).clamp(min=0.0)

        rob2_ij = self.rob2[ti, tj].clamp(min=1e-4)
        rh2p    = _safe_pow(D / rob2_ij, self.ptp[ti, tj])
        borpi   = torch.exp(self.pdp[ti, tj] * rh2p)               # L5010
        bo_p    = borpi * self.has_pi.float()

        rob3_ij = self.rob3[ti, tj].clamp(min=1e-4)
        rh2pp   = _safe_pow(D / rob3_ij, self.popi[ti, tj])
        borpi2  = torch.exp(self.pdo[ti, tj] * rh2pp)              # L5015
        bo_p2   = borpi2 * self.has_pi2.float()

        bo = bo_s + bo_p + bo_p2
        return bo_s, bo_p, bo_p2, bo

    # ─────────────────────────────────────────────────────────────────────────
    # Step 2 — Bond order correction  (poten.f boncor L145)
    # ─────────────────────────────────────────────────────────────────────────

    def _boncor(self,
                bo_s:  torch.Tensor,
                bo_p:  torch.Tensor,
                bo_p2: torch.Tensor,
                abo:   torch.Tensor):
        """boncor: over-coord and 1-3 corrections (poten.f L145-388).

        Skip pair (i,j) entirely when ovc=False AND v13cor=False (L165).
        For metallic bonds this is the common case → fast bypass.

        bo_corrected  = boo * corrtot * bocor1 * bocor2       L254
        bopi_corrected = bopio * corrtot² * bocor1 * bocor2   L257
        """
        N   = bo_s.shape[0]
        dev = bo_s.device
        ti, tj = self.ti, self.tj

        needs_cor = (self.ovc_ij | self.v13cor_ij).float()   # [N,N]
        corrtot   = torch.ones(N, N, device=dev)
        bocor1    = torch.ones(N, N, device=dev)
        bocor2    = torch.ones(N, N, device=dev)

        # ── Over-coord correction (poten.f L194-225) ─────────────────────
        avi = self.aval[ti]                                     # [N,N]
        avj = self.aval[tj]
        ovi = abo.unsqueeze(1).expand(N, N) - avi              # [N,N]
        ovj = abo.unsqueeze(0).expand(N, N) - avj

        p1, p2   = self.p_boc1, self.p_boc2
        exphu1   = torch.exp(-p2 * ovi)
        exphu2   = torch.exp(-p2 * ovj)
        exp11    = torch.exp(-p1 * ovi)
        exp21    = torch.exp(-p1 * ovj)
        exphu12  = (exphu1 + exphu2).clamp(min=1e-30)

        ovcorr   = -(1.0 / p2) * torch.log(0.5 * exphu12)     # L208
        huli     = avi + exp11 + exp21                          # L211
        hulj     = avj + exp11 + exp21                          # L212
        corr1    = huli / (huli + ovcorr).clamp(min=1e-8)      # L213
        corr2    = hulj / (hulj + ovcorr).clamp(min=1e-8)      # L214
        corrtot_ovc = 0.5 * (corr1 + corr2)                    # L215

        ovc_f  = self.ovc_ij.float()
        corrtot = corrtot + ovc_f * (corrtot_ovc - 1.0)

        # ── 1-3 bond correction (poten.f L231-252) ────────────────────────
        if self.v13cor_ij.any():
            vp131 = (self.bo131[ti] * self.bo131[tj]).sqrt()
            vp132 = (self.bo132[ti] * self.bo132[tj]).sqrt()
            vp133 = (self.bo133[ti] * self.bo133[tj]).sqrt()

            boo   = bo_s + bo_p + bo_p2
            ovi2  = abo.unsqueeze(1).expand(N, N) - self.vval3[ti]   # L238
            ovj2  = abo.unsqueeze(0).expand(N, N) - self.vval3[tj]   # L239
            cor1  = vp131 * boo.pow(2) - ovi2                         # L242
            cor2  = vp131 * boo.pow(2) - ovj2                         # L243
            b1_13 = 1.0 / (1.0 + torch.exp(-vp132 * cor1 + vp133))  # L248
            b2_13 = 1.0 / (1.0 + torch.exp(-vp132 * cor2 + vp133))  # L249
            v13_f = self.v13cor_ij.float()
            bocor1 = bocor1 + v13_f * (b1_13 - 1.0)
            bocor2 = bocor2 + v13_f * (b2_13 - 1.0)

        # ── Apply corrections (poten.f L254-260) ─────────────────────────
        bc      = bocor1 * bocor2
        ct2     = corrtot.pow(2)
        bo_s_c  = bo_s  * corrtot * bc
        bo_p_c  = bo_p  * ct2     * bc
        bo_p2_c = bo_p2 * ct2     * bc

        eps = 1e-10
        bo_s_c  = bo_s_c.where(bo_s_c   > eps, torch.zeros_like(bo_s_c))
        bo_p_c  = bo_p_c.where(bo_p_c   > eps, torch.zeros_like(bo_p_c))
        bo_p2_c = bo_p2_c.where(bo_p2_c > eps, torch.zeros_like(bo_p2_c))

        # Zero-correction pairs keep raw values
        bo_s_c  = bo_s  + needs_cor * (bo_s_c  - bo_s)
        bo_p_c  = bo_p  + needs_cor * (bo_p_c  - bo_p)
        bo_p2_c = bo_p2 + needs_cor * (bo_p2_c - bo_p2)
        return bo_s_c, bo_p_c, bo_p2_c

    # ─────────────────────────────────────────────────────────────────────────
    # Step 3 — Bond energy  (poten.f covbon L488)
    # ─────────────────────────────────────────────────────────────────────────

    def _bond_energy(self, bo_s, bo_p, bo_p2, bo_mask):
        """E_bond (poten.f covbon L510-532).

        bosia = max(0, bo_total - bopi - bopi2)           L521-522
        ebh   = -de1*bosia*exp(psi*(1-bosia^psp))         L531
                -de2*bopi - de3*bopi2                      L532
        """
        ti, tj = self.ti, self.tj
        de1 = self.de1[ti, tj]
        de2 = self.de2[ti, tj]
        de3 = self.de3[ti, tj]
        psi = self.psi_be[ti, tj]    # p_be1
        psp = self.psp_be[ti, tj]    # p_be2

        bosia = (bo_s - bo_p - bo_p2).clamp(min=0.0)          # L521
        bopo1 = _safe_pow(bosia, psp)                           # L530
        ebh   = (-de1 * bosia * torch.exp(psi * (1.0 - bopo1))
                 - de2 * bo_p
                 - de3 * bo_p2)                                 # L532

        upper = torch.triu(torch.ones_like(ebh, dtype=torch.bool), diagonal=1)
        return (ebh * bo_mask.float() * upper.float()).sum()

    # ─────────────────────────────────────────────────────────────────────────
    # Step 4 — Lone-pair energy  (poten.f lonpar L392)
    # ─────────────────────────────────────────────────────────────────────────

    def _lone_pair_energy(self, abo):
        """E_lp and vlp per atom (poten.f lonpar L415-444).

        voptlp = 0.5*(stlp-aval)                               L416
        vund   = abo - stlp                                     L418
        vlp    = exp(-p_lp1*(2+vlpex)²) - int(vund/2)         L425
        elph   = vlp1 * diffvlp / (1+exp(-75*diffvlp))        L437
        """
        at   = self.atom_types
        stlp = self.stlp[at]
        aval = self.aval[at]
        vlp1 = self.vlp1[at]
        p16  = self.p_lp1

        voptlp = 0.5 * (stlp - aval)                           # L416
        vund   = abo - stlp                                     # L418
        vlpex  = vund - _floor_even(vund)                       # L420

        expvlp = torch.exp(-p16 * (2.0 + vlpex).pow(2))        # L423
        vlp    = expvlp - torch.floor(vund / 2.0)               # L425

        diffvlp = voptlp - vlp                                  # L431
        hulp1   = torch.sigmoid(75.0 * diffvlp)                 # L434
        elp     = (vlp1 * diffvlp * hulp1).sum()                # L437
        return vlp, elp

    # ─────────────────────────────────────────────────────────────────────────
    # Step 5 — Over/under-coordination  (poten.f ovcor L731)
    # ─────────────────────────────────────────────────────────────────────────

    def _ovcor_energy(self, abo, bo_p, bo_p2, bo_full, bo_mask, vlp):
        """E_over + E_under (poten.f ovcor L757-944).

        Heavy atoms (mass>21): dfvl=0 → lone pairs do not enter correction.
        Light atoms: dfvl=1.
        """
        at   = self.atom_types
        N    = abo.shape[0]
        dev  = abo.device
        ti, tj = self.ti, self.tj

        aval  = self.aval[at]
        stlp  = self.stlp[at]
        vovun = self.vovun[at]
        valp1 = self.valp1[at]

        dfvl    = (~self.heavy_mask[at]).float()               # 0 for heavy, 1 for light
        voptlp  = 0.5 * (stlp - aval)
        vlptemp = torch.where(self.heavy_mask[at], voptlp, vlp)   # L750-751

        # ── Sums over bonds of each atom ──────────────────────────────────
        vover_ij = self.vover[ti, tj]
        de1_ij   = self.de1[ti, tj]
        bm       = bo_mask.float()

        # sumov2 = Σ_j vover_ij * de1_ij * bo_ij  (poten.f L785)
        sumov2 = (vover_ij * de1_ij * bo_full * bm).sum(dim=1)     # [N]

        # sumov = Σ_j (bopi+bopi2)_ij * (abo_j-aval_j-diffvlp2_j)  L783
        voptlp_j  = voptlp.unsqueeze(0).expand(N, N)
        vlptemp_j = vlptemp.unsqueeze(0).expand(N, N)
        dfvl_j    = dfvl.unsqueeze(0).expand(N, N)
        aval_j    = aval.unsqueeze(0).expand(N, N)
        abo_j     = abo.unsqueeze(0).expand(N, N)
        diffvlp2  = dfvl_j * (voptlp_j - vlptemp_j)
        neigh     = abo_j - aval_j - diffvlp2
        boppi_ij  = (bo_p + bo_p2) * bm
        sumov     = (boppi_ij * neigh).sum(dim=1)                   # [N]

        # ── Over-coordination (poten.f L788-804) ─────────────────────────
        diffvlph = dfvl * (voptlp - vlptemp)
        exphu1   = torch.exp(self.p_ovun2 * sumov)
        vho      = 1.0 / (1.0 + self.p_ovun3 * exphu1)             # L789
        vov1     = abo - aval - diffvlph * vho                      # L792
        exphuo   = torch.exp(vovun * vov1)
        hulpo    = 1.0 / (1.0 + exphuo)                             # L795
        hulpp    = 1.0 / (vov1 + aval).abs().clamp(min=1e-8)        # L797
        eah      = sumov2 * hulpp * hulpo * vov1                    # L799
        E_over   = eah.sum()

        # ── Under-coordination (poten.f L930-944) ────────────────────────
        skip     = self.valp1_neg_mask[at].float()                  # L929
        exphu2   = torch.exp(self.p_ovun5 * sumov)
        hulpu2   = 1.0 / (1.0 + self.p_ovun6 * exphu2)             # L931
        exphu3   = -torch.exp(self.p_ovun7 * vov1)
        hulpu3   = -(1.0 + exphu3)                                  # L935
        exphuu   = torch.exp(-vovun * vov1)
        hulpu    = 1.0 / (1.0 + exphuu)                             # L939
        eahu     = valp1 * hulpu * hulpu2 * hulpu3                  # L940
        E_under  = (eahu * (1.0 - skip)).sum()

        return E_over + E_under

    # ─────────────────────────────────────────────────────────────────────────
    # Step 6 — Angle + E_pen + E_coa  (poten.f valang L1288)
    # ─────────────────────────────────────────────────────────────────────────

    def _angle_energy(self, R, bo_full, bo_p, bo_p2, abo, vlp, bo_mask):
        """E_ang + E_pen + E_coa (poten.f valang L1288-1488).

        Enumerates all (i,j,k) triplets: j is the central atom, bonds (j,i)
        and (j,k) must both exceed cutof2.  Dense N³ tensor — works for
        the slab sizes targeted by AURORA (N ≤ ~400).
        """
        at  = self.atom_types
        N   = R.shape[0]
        dev = R.device

        # ── Geometry: cos(θ_ijk) where j is central ──────────────────────
        # vec from j to i: R[i]-R[j], represented as diff[i,j,:] = R[i]-R[j]
        diff   = R.unsqueeze(0) - R.unsqueeze(1)            # [N,N,3] diff[i,j] = Ri-Rj
        r_norm = diff.norm(dim=-1).clamp(min=1e-8)          # [N,N]
        r_hat  = diff / r_norm.unsqueeze(-1)                 # [N,N,3] unit Ri-Rj

        # For triplet (i,j,k): unit vec j→i = +r_hat[i,j]; j→k = +r_hat[k,j]
        # cos_theta[i,j,k] = r_hat[i,j] · r_hat[k,j]
        rhat_ij = r_hat                                      # [N,N,3]  j→i direction
        rhat_kj = r_hat.permute(1, 0, 2)                    # [N,N,3]  j→k direction

        # Broadcast to [N,N,N]: dim-0=i, dim-1=j, dim-2=k
        rhat_a = rhat_ij.unsqueeze(2).expand(N, N, N, 3)    # [N,N,N,3] for i
        rhat_b = rhat_kj.unsqueeze(0).expand(N, N, N, 3)    # [N,N,N,3] for k
        cos_t  = (rhat_a * rhat_b).sum(-1).clamp(-1+1e-6, 1-1e-6)   # [N,N,N]
        theta  = torch.acos(cos_t)                           # [N,N,N] radians

        # ── Bond-order slices for triplets ────────────────────────────────
        # boa[i,j,k] = bo_full[i,j] - cutof2   (bond i-j, L1318)
        # bob[i,j,k] = bo_full[k,j] - cutof2   (bond k-j, L1319)
        boa = (bo_full - _CUTOF2).unsqueeze(2).expand(N, N, N)   # [N,N,N] bo(i,j)
        bob = (bo_full - _CUTOF2).permute(1, 0).unsqueeze(0).expand(N, N, N)  # bo(k,j)

        # Active triplets: boa>0, bob>0, i≠j, j≠k, allow i=k (linear angles)
        idx   = torch.arange(N, device=dev)
        i_neq_j = (idx.unsqueeze(1).unsqueeze(2) != idx.unsqueeze(0).unsqueeze(2))  # [N,N,1]→[N,N,N]
        j_neq_k = (idx.unsqueeze(0).unsqueeze(2) != idx.unsqueeze(0).unsqueeze(1))  # [N,N,N]
        active  = ((boa > 0) & (bob > 0) & i_neq_j & j_neq_k).float()  # [N,N,N]

        if active.sum() < 0.5:
            return R.sum() * 0.0

        boa = boa.clamp(min=0.0)
        bob = bob.clamp(min=0.0)

        # ── Per-central-atom quantities (indexed on j) ────────────────────
        bm      = bo_mask.float()
        boppi_j = (bo_p + bo_p2) * bm                       # [N,N] on j
        # sbo2_j = Σ_{bonds k} (bopi_k+bopi2_k)  — sum over i dim (bonds on j)
        sbo2_j  = boppi_j.sum(dim=0)                         # [N]
        vmbo_j  = torch.exp(-(bo_full * bm).pow(8)).prod(dim=0)  # [N]

        valf_j  = self.valf[at]                              # [N]
        stlp_j  = self.stlp[at]
        exbo_j  = abo - valf_j                               # L1340

        exlp1   = abo - stlp_j
        exlp    = exlp1 - _floor_even(exlp1)
        vlpadj_j = torch.where(exlp < 0.0, vlp, torch.zeros_like(vlp))  # L1368

        sbo2_j  = sbo2_j + (1.0 - vmbo_j) * (-exbo_j - self.p_val10 * vlpadj_j)  # L1372

        # clip sbo2h  (poten.f L1377-1380)
        p_pow   = self.p_val8
        s = sbo2_j
        sbo2h_j = torch.zeros_like(s)
        sbo2h_j = torch.where(s > 0.0,
                               _safe_pow(s.clamp(min=0), p_pow), sbo2h_j)
        sbo2h_j = torch.where((s > 1.0) & (s < 2.0),
                               2.0 - _safe_pow((2.0 - s).clamp(min=0), p_pow),
                               sbo2h_j)
        sbo2h_j = torch.where(s >= 2.0, torch.full_like(s, 2.0), sbo2h_j)

        # theta0_eff  (poten.f L1382-1385)
        # Broadcast sbo2h_j over [N,N,N] on the j=dim-1 axis
        sbo2h3  = sbo2h_j.unsqueeze(0).unsqueeze(2)         # [1,N,1]
        exbo3   = exbo_j.unsqueeze(0).unsqueeze(2)

        # Per-triplet angle parameters
        ti3 = at.unsqueeze(1).unsqueeze(2).expand(N, N, N)
        tj3 = at.unsqueeze(0).unsqueeze(2).expand(N, N, N)
        tk3 = at.unsqueeze(0).unsqueeze(1).expand(N, N, N)

        th0_ijk  = self.th0[ti3, tj3, tk3]
        vka_ijk  = self.vka[ti3, tj3, tk3]
        vka3_ijk = self.vka3[ti3, tj3, tk3]
        vkap_ijk = self.vkap[ti3, tj3, tk3]
        vka8_ijk = self.vka8[ti3, tj3, tk3]
        vval2_ijk= self.vval2[ti3, tj3, tk3]
        vval1_j  = self.vval1[at].unsqueeze(0).unsqueeze(2)  # [1,N,1] broadcast

        expsbo  = torch.exp(-self.p_val9 * (2.0 - sbo2h3))
        thetao  = (180.0 - th0_ijk * (1.0 - expsbo)) * _DEG2RAD    # L1383-1385

        thdif   = thetao - theta                             # L1386
        exphu   = vka_ijk * torch.exp(-vka3_ijk * thdif.pow(2))     # L1396
        exphu2  = vka_ijk - exphu                            # L1397
        exphu2  = torch.where(vka_ijk < 0.0, exphu2 - vka_ijk, exphu2)  # L1398

        exa     = 1.0 - torch.exp(-vval1_j * _safe_pow(boa, vval2_ijk))  # L1403
        exb     = 1.0 - torch.exp(-vval1_j * _safe_pow(bob, vval2_ijk))  # L1404

        # evboadj2 — under-coord damping on central atom j  (poten.f L1348-1352)
        vkac3   = self.vkac_e[at].unsqueeze(0).unsqueeze(2)
        vval4_3 = self.vval4[at].unsqueeze(0).unsqueeze(2)
        p15     = self.p_val15
        expun   = torch.exp(-vkac3 * exbo3)
        expun2  = torch.exp(p15 * exbo3)
        htun1   = 2.0 + expun2
        htun2   = (1.0 + expun + expun2).clamp(min=1e-8)
        evboadj2 = vval4_3 - (vval4_3 - 1.0) * htun1 / htun2       # L1352

        evh     = evboadj2 * exa * exb * exphu2             # L1410
        E_ang   = (evh * active).sum()

        # ── E_pen (poten.f L1438-1448) ───────────────────────────────────
        aval3_j  = self.aval[at].unsqueeze(0).unsqueeze(2)
        abo3_j   = abo.unsqueeze(0).unsqueeze(2)
        exbo_pen = abo3_j - aval3_j                          # L1438

        p21      = self.p_pen2; p22 = self.p_pen3; p20 = self.p_pen1
        expov_p  = torch.exp(p22 * exbo_pen)
        expov2_p = torch.exp(-p21 * exbo_pen)
        htov1_p  = 2.0 + expov2_p
        htov2_p  = (1.0 + expov_p + expov2_p).clamp(min=1e-8)
        ecsboadj = htov1_p / htov2_p                         # L1443

        exphu1_p = torch.exp(-p20 * (boa - 2.0).pow(2))     # L1444
        exphu2_p = torch.exp(-p20 * (bob - 2.0).pow(2))     # L1445
        epenh    = vkap_ijk * ecsboadj * exphu1_p * exphu2_p  # L1446
        E_pen    = (epenh * active).sum()

        # ── E_coa (poten.f L1462-1488) ───────────────────────────────────
        abo_i3   = abo.unsqueeze(1).unsqueeze(2)             # [N,1,1]
        abo_k3   = abo.unsqueeze(0).unsqueeze(1)             # [1,1,N]
        vval3_j3 = self.vval3[at].unsqueeze(0).unsqueeze(2)

        unda     = abo_i3 - boa                              # L1462
        ovb      = abo3_j - vval3_j3                         # L1464
        undc     = abo_k3 - bob                              # L1465
        ba       = (boa - 1.5).pow(2)
        bb       = (bob - 1.5).pow(2)
        exphua   = torch.exp(-self.p_coa4 * ba)              # L1468
        exphub   = torch.exp(-self.p_coa4 * bb)              # L1469
        exphuua  = torch.exp(-self.p_coa3 * unda.pow(2))     # L1470
        exphuob  = torch.exp( self.p_coa2 * ovb)             # L1471
        exphuuc  = torch.exp(-self.p_coa3 * undc.pow(2))     # L1472
        hulpob   = 1.0 / (1.0 + exphuob)                     # L1473
        ecoah    = vka8_ijk * exphua * exphub * exphuua * exphuuc * hulpob  # L1474
        E_coa    = (ecoah * active).sum()

        # Each ordered (i,j,k) and (k,j,i) triplet are both in the sum
        # but represent the same physical angle → divide by 2
        return (E_ang + E_pen + E_coa) * 0.5

    # ─────────────────────────────────────────────────────────────────────────
    # Step 7 — vdW energy  (poten.f nonbonnoinS L2276, ivdwty=1)
    # ─────────────────────────────────────────────────────────────────────────

    def _vdw_energy(self, D: torch.Tensor):
        """Shielded Morse vdW (poten.f nonbonnoinS L2333-2341).

        hulpw = r^p_vdW1 + gamwco                              L2336
        rrw   = hulpw^(1/p_vdW1)                               L2337
        ewh   = D_e*(exp(alpha*(1-rrw/R0)) - 2*exp(0.5*alpha*(1-rrw/R0)))  L2341
        """
        ti, tj = self.ti, self.tj
        R0  = self.R0_vdW[ti,  tj].clamp(min=1e-4)
        D_e = self.D_vdW[ti,   tj]
        alp = self.alp_vdW[ti, tj]
        gw  = self.gamwco[ti,  tj].clamp(min=1e-10)
        pv  = self.p_vdW1

        hulpw  = _safe_pow(D, pv) + gw
        rrw    = _safe_pow(hulpw, 1.0 / pv)
        arg    = alp * (1.0 - rrw / R0)
        ewh    = D_e * (torch.exp(arg) - 2.0 * torch.exp(0.5 * arg))

        sw     = self._taper(D)
        nb_m   = ((D < self.r_cut_nb) & (D > 0.001)).float()
        upper  = torch.triu(torch.ones_like(D, dtype=torch.bool), diagonal=1).float()
        return (ewh * sw * nb_m * upper).sum()

    # ─────────────────────────────────────────────────────────────────────────
    # Step 8 — EEM + ACKS2 + V_ext  (reac.f charges L2844)
    # ─────────────────────────────────────────────────────────────────────────

    def _eem_charges_ext(self,
                         D:       torch.Tensor,
                         V_ext:   torch.Tensor,
                         q_total: float = 0.0):
        """Solve EEM+ACKS2 linear system for atomic charges.

        EEM matrix (ncha=3 shielded, reac.f L2913-2936):
          A[i,i] = 2*eta[i]
          A[i,j] = K / (r³ + gamcco)^(1/3)

        ACKS2 correction (Verstraelen 2012):
          A[i,j] -= λ * bsoft(r_ij)
          A[i,i] += λ * Σ_j bsoft(r_ij)

        External potential: χ_eff[i] = χ[i] + V_ext[i]

        Returns q : [N] charges (e).
        """
        at  = self.atom_types
        N   = D.shape[0]
        dev = D.device
        ti, tj = self.ti, self.tj

        # EEM off-diagonal: K/r_shield
        inv_rs  = self._inv_r_shield(D, self.gamcco[ti, tj])
        A_eem   = _K * inv_rs                                      # [N,N]
        eye_N   = torch.eye(N, device=dev)
        A_eem   = A_eem * (1.0 - eye_N)                            # zero diagonal

        # ACKS2 bsoft
        lam    = torch.exp(self.log_lambda_acks2)
        bsoft  = F.relu(1.0 - D / self.r_cut_acks2).pow(3) * (1.0 - eye_N)
        A_eem  = A_eem - lam * bsoft
        A_eem  = A_eem + torch.diag(2.0 * self.eta[at] + lam * bsoft.sum(dim=1))

        # Lagrange row/col for Σq = q_total
        ones   = torch.ones(N, 1, device=dev)
        z      = torch.zeros(1, 1, device=dev)
        A_aug  = torch.cat([torch.cat([A_eem, ones], dim=1),
                             torch.cat([ones.T, z], dim=1)], dim=0)  # [N+1,N+1]

        chi_eff = self.chi[at] + V_ext
        b_aug   = torch.cat([-chi_eff,
                              torch.tensor([q_total], device=dev)])

        sol = torch.linalg.solve(A_aug, b_aug.unsqueeze(-1)).squeeze(-1)
        return sol[:N]

    # ─────────────────────────────────────────────────────────────────────────
    # Step 9 — Coulomb energy  (poten.f nonbonnoinS L2350-2352)
    # ─────────────────────────────────────────────────────────────────────────

    def _coulomb_energy(self, D: torch.Tensor, q: torch.Tensor):
        """E_Coulomb with shielded 1/r (poten.f L2350-2352).

        eph = 332.0638 * q_i * q_j / (r³ + gamcco)^(1/3)
        """
        ti, tj = self.ti, self.tj
        inv_rs = self._inv_r_shield(D, self.gamcco[ti, tj])
        q_prod = q.unsqueeze(1) * q.unsqueeze(0)
        eph    = _CO2 * q_prod * inv_rs

        sw     = self._taper(D)
        nb_m   = ((D < self.r_cut_nb) & (D > 0.001)).float()
        upper  = torch.triu(torch.ones_like(D, dtype=torch.bool), diagonal=1).float()
        return (eph * sw * nb_m * upper).sum()

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def forward_ext(self,
                    R:       torch.Tensor,
                    V_ext:   torch.Tensor,
                    q_total: float = 0.0,
                    debug:   bool  = False):
        """Total ReaxFF energy (kcal/mol) and equilibrated charges.

        Parameters
        ----------
        R       : [N, 3]  atom positions (Å)
        V_ext   : [N]     external electrostatic potential (kcal/mol/e)
                          from AuroraCoupler — shifts electronegativity
        q_total : float   total charge (default 0)

        Returns
        -------
        E_total : scalar tensor (kcal/mol)
        q       : [N] tensor   ACKS2-equilibrated charges (e)
        """
        D = torch.cdist(R, R)   # [N,N]

        # 1. Raw bond orders
        bo_s0, bo_p0, bo_p20, bo0 = self._compute_bo_raw(D)
        bm0    = (bo0 > _CUTOFF).float()
        bo_s0  = bo_s0  * bm0
        bo_p0  = bo_p0  * bm0
        bo_p20 = bo_p20 * bm0
        bo0    = bo0    * bm0
        abo_raw = bo0.sum(dim=1)                               # [N]

        # 2. boncor
        bo_s, bo_p, bo_p2 = self._boncor(bo_s0, bo_p0, bo_p20, abo_raw)
        bo_full = bo_s + bo_p + bo_p2
        bo_mask = bo_full > _CUTOFF
        bm      = bo_mask.float()
        bo_full = bo_full * bm
        bo_s    = bo_s    * bm
        bo_p    = bo_p    * bm
        bo_p2   = bo_p2   * bm
        abo     = bo_full.sum(dim=1)                           # [N]

        # 3. Bond energy
        E_bond = self._bond_energy(bo_s, bo_p, bo_p2, bo_mask)

        # 4. Lone pairs
        vlp, E_lp = self._lone_pair_energy(abo)

        # 5. Over/undercoordination
        E_ovcor = self._ovcor_energy(abo, bo_p, bo_p2, bo_full, bo_mask, vlp)

        # 6. Angle + E_pen + E_coa
        E_ang = self._angle_energy(R, bo_full, bo_p, bo_p2, abo, vlp, bo_mask)

        # 7. vdW
        E_vdW = self._vdw_energy(D)

        # 8. EEM charges (with ACKS2 + V_ext)
        q = self._eem_charges_ext(D, V_ext, q_total)

        # 9. Coulomb
        E_coul = self._coulomb_energy(D, q)

        E_total = E_bond + E_lp + E_ovcor + E_ang + E_vdW + E_coul

        if debug:
            print(f"[HostLattice]"
                  f"  E_bond={E_bond.item():+.3f}"
                  f"  E_lp={E_lp.item():+.3f}"
                  f"  E_ovcor={E_ovcor.item():+.3f}"
                  f"  E_ang={E_ang.item():+.3f}"
                  f"  E_vdW={E_vdW.item():+.3f}"
                  f"  E_coul={E_coul.item():+.3f}"
                  f"  total={E_total.item():+.3f}  kcal/mol")
            if torch.isnan(E_total):
                raise RuntimeError("[AuroraHostLattice] NaN detected — "
                                   "check parameter values and coordinates.")

        return E_total, q

    @torch.no_grad()
    def energy_breakdown(self, R, V_ext, q_total=0.0):
        """Return per-term energies as a dict of Python floats."""
        D = torch.cdist(R, R)
        bo_s0, bo_p0, bo_p20, bo0 = self._compute_bo_raw(D)
        bm0    = (bo0 > _CUTOFF).float()
        abo_r  = (bo0 * bm0).sum(dim=1)
        bo_s, bo_p, bo_p2 = self._boncor(bo_s0*bm0, bo_p0*bm0, bo_p20*bm0, abo_r)
        bo_full = bo_s + bo_p + bo_p2
        bo_mask = bo_full > _CUTOFF
        bm      = bo_mask.float()
        bo_full = bo_full * bm
        bo_s    = bo_s * bm; bo_p = bo_p * bm; bo_p2 = bo_p2 * bm
        abo     = bo_full.sum(dim=1)
        vlp, _ = self._lone_pair_energy(abo)
        q       = self._eem_charges_ext(D, V_ext, q_total)
        return {
            'E_bond_kcal':  self._bond_energy(bo_s, bo_p, bo_p2, bo_mask).item(),
            'E_lp_kcal':    self._lone_pair_energy(abo)[1].item(),
            'E_ovcor_kcal': self._ovcor_energy(abo, bo_p, bo_p2, bo_full, bo_mask, vlp).item(),
            'E_ang_kcal':   self._angle_energy(R, bo_full, bo_p, bo_p2, abo, vlp, bo_mask).item(),
            'E_vdW_kcal':   self._vdw_energy(D).item(),
            'E_coul_kcal':  self._coulomb_energy(D, q).item(),
            'q_e':          q.cpu().tolist(),
            'abo':          abo.cpu().tolist(),
        }

    def extra_repr(self):
        N = self.atom_types.shape[0]
        return (f"N={N}, n_elem={self.n_elem}, "
                f"r_cut_bo={self.r_cut_bo}, r_cut_nb={self.r_cut_nb}, "
                f"r_cut_acks2={self.r_cut_acks2}")
