"""
aurora_host_lattice.py — AURORA Component 2: Topology-only ReaxFF Host Lattice
═══════════════════════════════════════════════════════════════════════════════
Stripped ReaxFF engine.  Handles only covalent bond topology:

  E_host = E_bond + E_angle + E_torsion

All non-bonded physics (vdW, Coulomb, charge equilibration) is now owned by
the global electron pool modules (AuroraCoulomb, AuroraPauliBase, etc.).
This preserves the reactive bond-order framework while removing the double-
counting risk that arises when explicit electrons also carry electrostatics.

Subroutines retained from poten.f (van Duin, Caltech 2001–2010)
────────────────────────────────────────────────────────────────
  srtbon1 (reac.f  L4902)  — raw bond orders from distances
  covbon  (poten.f L488)   — E_bond  (σ Morse + π/π₂ linear)
  valang  (poten.f L1288)  — E_angle + E_pen + E_coa
  torsion (poten.f L1680)  — E_torsion (3-term cosine + BO damping)

Removed vs. full host_lattice.py
─────────────────────────────────
  ✗ boncor      — ovc/v13cor correction (both False for metals)
  ✗ lonpar      — lone-pair energy (no π lone-pair bookkeeping needed)
  ✗ ovcor       — over/under-coordination penalty
  ✗ nonbonnoinS — vdW + Coulomb (handled by AuroraCoulomb)
  ✗ charges     — EEM / ACKS2 (handled by AuroraCoulomb fixed-Z)

Memory note
───────────
Bond/angle: O(N²) and O(N³).  Torsion: O(Nb × N²) where Nb ≤ N² is the
number of directed bonds.  For typical unit cells (N ≤ 150) all terms fit
comfortably in GPU VRAM.  For N > 150, torsion may need a sparse fallback.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_CUTOFF  = 0.001   # BO threshold for bond existence
_CUTOF2  = 0.001   # secondary cutoff for angle/torsion bond filtering
_DEG2RAD = math.pi / 180.0


def _safe_pow(x: torch.Tensor, p) -> torch.Tensor:
    return x.clamp(min=1e-10).pow(p)


def _floor_even(x: torch.Tensor) -> torch.Tensor:
    return 2.0 * torch.floor(x / 2.0)


class AuroraHostLattice(nn.Module):
    """Topology-only ReaxFF host lattice (bond + angle + torsion).

    Constructor arguments
    ---------------------
    n_elem      : int          number of element types (0-based)
    atom_types  : LongTensor   [N]  element code per atom
    has_pi_map  : BoolTensor   [n_elem, n_elem]  pair has π-BO channel
    has_pi2_map : BoolTensor   [n_elem, n_elem]  pair has π₂-BO channel
    r_cut_bo    : float        BO interaction cutoff (Å)
    device      : str
    """

    def __init__(self,
                 n_elem:      int,
                 atom_types:  torch.Tensor,
                 has_pi_map:  torch.Tensor,
                 has_pi2_map: torch.Tensor,
                 r_cut_bo:    float = 5.0,
                 device:      str   = 'cpu'):
        super().__init__()

        self.n_elem   = n_elem
        self.r_cut_bo = r_cut_bo

        N  = atom_types.shape[0]
        ne = n_elem
        at = atom_types.long()

        self.register_buffer('atom_types', at)
        self.register_buffer('has_pi_map',  has_pi_map.bool())
        self.register_buffer('has_pi2_map', has_pi2_map.bool())

        ti = at.unsqueeze(1).expand(N, N)
        tj = at.unsqueeze(0).expand(N, N)
        self.register_buffer('ti',      ti)
        self.register_buffer('tj',      tj)
        self.register_buffer('has_pi',  has_pi_map[ti, tj])
        self.register_buffer('has_pi2', has_pi2_map[ti, tj])

        # ── Per-element parameters  [n_elem] ─────────────────────────────────
        def ep(v): return nn.Parameter(torch.full((ne,), float(v), device=device))

        self.stlp   = ep(0.0)    # lone-pair reference (used in angle sbo2 only)
        self.aval   = ep(1.0)    # valence
        self.valf   = ep(1.0)    # valence for exbo in angle
        self.vval1  = ep(10.0)   # angle BO-activation exponent
        self.vval3  = ep(1.0)    # coa under-coord reference
        self.vval4  = ep(2.0)    # angle under-coord prefactor
        self.vkac_e = ep(2.0)    # angle under-coord exponent

        # ── Per-bond-pair parameters  [n_elem, n_elem] ───────────────────────
        def bp(v): return nn.Parameter(torch.full((ne, ne), float(v), device=device))

        # Bond order
        self.rob1  = bp(2.0)    # σ BO equilibrium distance
        self.bop1  = bp(-5.0)   # σ BO exponent prefactor
        self.bop2  = bp(6.0)    # σ BO exponent power
        self.rob2  = bp(1.5)    # π BO equilibrium distance
        self.pdp   = bp(-4.0)   # π BO exponent prefactor
        self.ptp   = bp(4.0)    # π BO exponent power
        self.rob3  = bp(1.5)    # π₂ BO equilibrium distance
        self.pdo   = bp(-4.0)   # π₂ BO exponent prefactor
        self.popi  = bp(4.0)    # π₂ BO exponent power

        # Bond energy (covbon)
        self.de1    = bp(100.0) # σ-bond dissociation energy
        self.de2    = bp(0.0)   # π-bond energy
        self.de3    = bp(0.0)   # π₂-bond energy
        self.psi_be = bp(10.0)  # p_be1: Morse exponent
        self.psp_be = bp(2.0)   # p_be2: Morse power

        # Torsion (poten.f torsion subroutine)
        self.V1     = bp(0.0)   # torsion potential V1 (kcal/mol)
        self.V2     = bp(0.0)   # torsion potential V2
        self.V3     = bp(0.0)   # torsion potential V3
        self.p_tor2 = bp(5.0)   # BO-damping exponent for peripheral bonds
        self.p_tor3 = bp(1.0)   # BO reference for peripheral bond damping

        # ── Per-angle-triple parameters  [n_elem, n_elem, n_elem] ────────────
        s3 = (ne, ne, ne)
        def ap(v): return nn.Parameter(torch.full(s3, float(v), device=device))

        self.th0   = ap(180.0)  # equilibrium angle (degrees)
        self.vka   = ap(0.0)    # angle force constant
        self.vka3  = ap(1.0)    # angle Gaussian exponent
        self.vkap  = ap(0.0)    # E_pen prefactor
        self.vka8  = ap(0.0)    # E_coa prefactor
        self.vval2 = ap(2.0)    # angle BO activation power

        # ── Global parameters ─────────────────────────────────────────────────
        def gp(v): return nn.Parameter(torch.tensor(float(v), device=device))

        self.p_val8  = gp(1.0)   # vpar(17): sbo2 clipping exponent
        self.p_val9  = gp(4.0)   # vpar(18): theta0_eff exponential decay
        self.p_val10 = gp(1.0)   # vpar(34): lone-pair contribution to sbo2
        self.p_val15 = gp(0.5)   # vpar(15): under-coord damping base
        self.p_pen1  = gp(6.0)   # vpar(20): E_pen prefactor
        self.p_pen2  = gp(15.94) # vpar(21)
        self.p_pen3  = gp(-7.5)  # vpar(22)
        self.p_coa2  = gp(26.5)  # vpar(3):  E_coa over-coord damping
        self.p_coa3  = gp(1.5)   # vpar(39)
        self.p_coa4  = gp(50.0)  # vpar(31)

    # ─────────────────────────────────────────────────────────────────────────
    # Step 1 — Raw bond orders  (reac.f srtbon1 L4994)
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_bo_raw(self, D: torch.Tensor):
        ti, tj = self.ti, self.tj

        rh2   = _safe_pow(D / self.rob1[ti, tj].clamp(min=1e-4), self.bop2[ti, tj])
        borsi = (1.0 + _CUTOFF) * torch.exp(self.bop1[ti, tj] * rh2)
        bo_s  = (borsi - _CUTOFF).clamp(min=0.0)

        rh2p  = _safe_pow(D / self.rob2[ti, tj].clamp(min=1e-4), self.ptp[ti, tj])
        bo_p  = torch.exp(self.pdp[ti, tj] * rh2p) * self.has_pi.float()

        rh2pp = _safe_pow(D / self.rob3[ti, tj].clamp(min=1e-4), self.popi[ti, tj])
        bo_p2 = torch.exp(self.pdo[ti, tj] * rh2pp) * self.has_pi2.float()

        return bo_s, bo_p, bo_p2, bo_s + bo_p + bo_p2

    # ─────────────────────────────────────────────────────────────────────────
    # Step 2 — Bond energy  (poten.f covbon L488)
    # ─────────────────────────────────────────────────────────────────────────

    def _bond_energy(self, bo_s, bo_p, bo_p2, bo_mask):
        ti, tj = self.ti, self.tj
        de1 = self.de1[ti, tj];  de2 = self.de2[ti, tj];  de3 = self.de3[ti, tj]
        psi = self.psi_be[ti, tj];  psp = self.psp_be[ti, tj]

        bosia = (bo_s - bo_p - bo_p2).clamp(min=0.0)
        ebh   = (-de1 * bosia * torch.exp(psi * (1.0 - _safe_pow(bosia, psp)))
                 - de2 * bo_p - de3 * bo_p2)

        upper = torch.triu(torch.ones_like(ebh, dtype=torch.bool), diagonal=1)
        return (ebh * bo_mask.float() * upper.float()).sum()

    # ─────────────────────────────────────────────────────────────────────────
    # Step 3 — Angle + E_pen + E_coa  (poten.f valang L1288)
    # ─────────────────────────────────────────────────────────────────────────

    def _angle_energy(self, R, bo_full, bo_p, bo_p2, abo, bo_mask):
        """E_ang + E_pen + E_coa.  vlp set to zero (lone pairs not tracked)."""
        at  = self.atom_types
        N   = R.shape[0]
        dev = R.device

        diff   = R.unsqueeze(0) - R.unsqueeze(1)              # [N,N,3]
        r_norm = diff.norm(dim=-1).clamp(min=1e-8)
        r_hat  = diff / r_norm.unsqueeze(-1)

        rhat_ij = r_hat                                        # [N,N,3]
        rhat_kj = r_hat.permute(1, 0, 2)

        rhat_a = rhat_ij.unsqueeze(2).expand(N, N, N, 3)
        rhat_b = rhat_kj.unsqueeze(0).expand(N, N, N, 3)
        cos_t  = (rhat_a * rhat_b).sum(-1).clamp(-1+1e-6, 1-1e-6)
        theta  = torch.acos(cos_t)

        boa = (bo_full - _CUTOF2).unsqueeze(2).expand(N, N, N)
        bob = (bo_full - _CUTOF2).permute(1, 0).unsqueeze(0).expand(N, N, N)

        idx     = torch.arange(N, device=dev)
        i_neq_j = (idx.unsqueeze(1).unsqueeze(2) != idx.unsqueeze(0).unsqueeze(2))
        j_neq_k = (idx.unsqueeze(0).unsqueeze(2) != idx.unsqueeze(0).unsqueeze(1))
        active  = ((boa > 0) & (bob > 0) & i_neq_j & j_neq_k).float()

        if active.sum() < 0.5:
            return R.sum() * 0.0

        boa = boa.clamp(min=0.0);  bob = bob.clamp(min=0.0)

        bm       = bo_mask.float()
        boppi_j  = (bo_p + bo_p2) * bm
        sbo2_j   = boppi_j.sum(dim=0)                         # [N]
        vmbo_j   = torch.exp(-(bo_full * bm).pow(8)).prod(dim=0)
        exbo_j   = abo - self.valf[at]

        # vlpadj = 0 (no lone pairs) → p_val10 term drops out
        stlp_j  = self.stlp[at]
        exlp1   = abo - stlp_j
        exlp    = exlp1 - _floor_even(exlp1)
        vlpadj_j = torch.where(exlp < 0.0,
                                torch.zeros_like(abo),
                                torch.zeros_like(abo))         # always 0

        sbo2_j  = sbo2_j + (1.0 - vmbo_j) * (-exbo_j - self.p_val10 * vlpadj_j)

        s       = sbo2_j
        sbo2h_j = torch.zeros_like(s)
        sbo2h_j = torch.where(s > 0.0, _safe_pow(s.clamp(min=0), self.p_val8), sbo2h_j)
        sbo2h_j = torch.where((s > 1.0) & (s < 2.0),
                               2.0 - _safe_pow((2.0 - s).clamp(min=0), self.p_val8),
                               sbo2h_j)
        sbo2h_j = torch.where(s >= 2.0, torch.full_like(s, 2.0), sbo2h_j)

        sbo2h3 = sbo2h_j.unsqueeze(0).unsqueeze(2)            # [1,N,1]
        exbo3  = exbo_j.unsqueeze(0).unsqueeze(2)

        ti3 = at.unsqueeze(1).unsqueeze(2).expand(N, N, N)
        tj3 = at.unsqueeze(0).unsqueeze(2).expand(N, N, N)
        tk3 = at.unsqueeze(0).unsqueeze(1).expand(N, N, N)

        th0_ijk  = self.th0[ti3, tj3, tk3]
        vka_ijk  = self.vka[ti3, tj3, tk3]
        vka3_ijk = self.vka3[ti3, tj3, tk3]
        vkap_ijk = self.vkap[ti3, tj3, tk3]
        vka8_ijk = self.vka8[ti3, tj3, tk3]
        vval2_ijk= self.vval2[ti3, tj3, tk3]
        vval1_j  = self.vval1[at].unsqueeze(0).unsqueeze(2)

        expsbo  = torch.exp(-self.p_val9 * (2.0 - sbo2h3))
        thetao  = (180.0 - th0_ijk * (1.0 - expsbo)) * _DEG2RAD
        thdif   = thetao - theta

        exphu   = vka_ijk * torch.exp(-vka3_ijk * thdif.pow(2))
        exphu2  = vka_ijk - exphu
        exphu2  = torch.where(vka_ijk < 0.0, exphu2 - vka_ijk, exphu2)

        exa    = 1.0 - torch.exp(-vval1_j * _safe_pow(boa, vval2_ijk))
        exb    = 1.0 - torch.exp(-vval1_j * _safe_pow(bob, vval2_ijk))

        vkac3   = self.vkac_e[at].unsqueeze(0).unsqueeze(2)
        vval4_3 = self.vval4[at].unsqueeze(0).unsqueeze(2)
        expun   = torch.exp(-vkac3 * exbo3)
        expun2  = torch.exp(self.p_val15 * exbo3)
        htun1   = 2.0 + expun2
        htun2   = (1.0 + expun + expun2).clamp(min=1e-8)
        evboadj2 = vval4_3 - (vval4_3 - 1.0) * htun1 / htun2

        E_ang = (evboadj2 * exa * exb * exphu2 * active).sum()

        # E_pen
        aval3_j  = self.aval[at].unsqueeze(0).unsqueeze(2)
        abo3_j   = abo.unsqueeze(0).unsqueeze(2)
        exbo_pen = abo3_j - aval3_j
        expov_p  = torch.exp(self.p_pen3 * exbo_pen)
        expov2_p = torch.exp(-self.p_pen2 * exbo_pen)
        ecsboadj = (2.0 + expov2_p) / (1.0 + expov_p + expov2_p).clamp(min=1e-8)
        epenh    = vkap_ijk * ecsboadj * (
            torch.exp(-self.p_pen1 * (boa - 2.0).pow(2)) *
            torch.exp(-self.p_pen1 * (bob - 2.0).pow(2)))
        E_pen = (epenh * active).sum()

        # E_coa
        abo_i3   = abo.unsqueeze(1).unsqueeze(2)
        abo_k3   = abo.unsqueeze(0).unsqueeze(1)
        vval3_j3 = self.vval3[at].unsqueeze(0).unsqueeze(2)
        unda = abo_i3 - boa;  ovb = abo3_j - vval3_j3;  undc = abo_k3 - bob
        ecoah = (vka8_ijk *
                 torch.exp(-self.p_coa4 * (boa - 1.5).pow(2)) *
                 torch.exp(-self.p_coa4 * (bob - 1.5).pow(2)) *
                 torch.exp(-self.p_coa3 * unda.pow(2)) *
                 torch.exp(-self.p_coa3 * undc.pow(2)) *
                 (1.0 / (1.0 + torch.exp(self.p_coa2 * ovb))))
        E_coa = (ecoah * active).sum()

        return (E_ang + E_pen + E_coa) * 0.5

    # ─────────────────────────────────────────────────────────────────────────
    # Step 4 — Torsion  (poten.f torsion L1680)
    # ─────────────────────────────────────────────────────────────────────────

    def _torsion_energy(self, R, bo_full, bo_p, bo_p2, bo_mask):
        """E_torsion (3-term cosine + BO-dependent damping).

        Dihedral (i, j, k, l): bonds ij, jk (central), kl all active.
        Parameters V1, V2, V3, p_tor2, p_tor3 indexed by central bond (j,k)
        element-pair type.

        Implementation: iterate over central directed bonds (j,k), vectorise
        over all valid (i,l) pairs per bond.  Memory: O(Nb × N²) — use only
        when N ≤ 150.
        """
        N   = R.shape[0]
        dev = R.device
        at  = self.atom_types

        no_self  = ~torch.eye(N, dtype=torch.bool, device=dev)
        bonds    = bo_mask & no_self                           # [N,N]
        jj, kk   = bonds.nonzero(as_tuple=True)               # directed central bonds
        Nb       = jj.shape[0]

        if Nb == 0:
            return R.sum() * 0.0

        idx = torch.arange(N, device=dev)

        # neigh_i[b,n] = bond(n→j_b) AND n≠k_b  →  valid source atoms
        neigh_i = bonds.T[jj]                                  # [Nb,N] bond[n, j_b]
        neigh_i = neigh_i & (idx.unsqueeze(0) != kk.unsqueeze(1))

        # neigh_l[b,n] = bond(k_b→n) AND n≠j_b  →  valid destination atoms
        neigh_l = bonds[kk]                                    # [Nb,N] bond[k_b, n]
        neigh_l = neigh_l & (idx.unsqueeze(0) != jj.unsqueeze(1))

        # dih_mask[b,i,l] = neigh_i[b,i] AND neigh_l[b,l] AND i≠l
        i_neq_l = idx.unsqueeze(1) != idx.unsqueeze(0)        # [N,N]
        dih_mask = (neigh_i.unsqueeze(2) &
                    neigh_l.unsqueeze(1) &
                    i_neq_l.unsqueeze(0)).float()              # [Nb,N,N]

        if dih_mask.sum() < 0.5:
            return R.sum() * 0.0

        # ── Geometry ──────────────────────────────────────────────────────────
        # b1[b,i] = R_j[b] - R[i]   [Nb,N,3]
        # b2[b]   = R_k[b] - R_j[b] [Nb,3]
        # b3[b,l] = R[l]   - R_k[b] [Nb,N,3]
        R_j = R[jj]                                            # [Nb,3]
        R_k = R[kk]                                            # [Nb,3]

        b1 = R_j.unsqueeze(1) - R.unsqueeze(0)                # [Nb,N,3]
        b2 = R_k - R_j                                         # [Nb,3]
        b3 = R.unsqueeze(0) - R_k.unsqueeze(1)                # [Nb,N,3]

        # For dihedral (b,i,l): expand to [Nb,N,N,3]
        b1e = b1.unsqueeze(2).expand(-1, -1, N, -1)           # [Nb,N,N,3]  i-axis
        b2e = b2.unsqueeze(1).unsqueeze(2).expand(-1, N, N, -1)
        b3e = b3.unsqueeze(1).expand(-1, N, -1, -1)           # [Nb,N,N,3]  l-axis

        def cross3(a, b):
            return torch.stack([a[...,1]*b[...,2]-a[...,2]*b[...,1],
                                 a[...,2]*b[...,0]-a[...,0]*b[...,2],
                                 a[...,0]*b[...,1]-a[...,1]*b[...,0]], dim=-1)

        n1 = cross3(b2e, b1e)                                  # [Nb,N,N,3]
        n2 = cross3(b2e, b3e)

        n1h = n1 / n1.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        n2h = n2 / n2.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        cos_phi = (n1h * n2h).sum(-1).clamp(-1+1e-6, 1-1e-6)  # [Nb,N,N]

        # ── Bond-order damping ────────────────────────────────────────────────
        tj_t = at[jj]                                          # [Nb]
        tk_t = at[kk]
        p2   = self.p_tor2[tj_t, tk_t]                        # [Nb]
        p3   = self.p_tor3[tj_t, tk_t]                        # [Nb]

        bo_ij = bo_full.T[jj]                                  # [Nb,N]
        bo_kl = bo_full[kk]                                    # [Nb,N]
        bo_jk = bo_full[jj, kk]                                # [Nb]

        p2e = p2.unsqueeze(1);  p3e = p3.unsqueeze(1)

        # Peripheral bond damping: exp(-p_tor2 * (BO - p_tor3)^2)
        f_ij = torch.exp(-p2e * (bo_ij - p3e).pow(2))         # [Nb,N]
        f_kl = torch.exp(-p2e * (bo_kl - p3e).pow(2))         # [Nb,N]
        f12  = f_ij.unsqueeze(2) * f_kl.unsqueeze(1)           # [Nb,N,N]

        # Central bond: sin²(π/2 * bo_jk) – peaks at bo_jk = 1
        sin_jk2 = torch.sin(0.5 * math.pi * bo_jk.clamp(0.0, 2.0)).pow(2)  # [Nb]
        f13     = sin_jk2.unsqueeze(1).unsqueeze(2)            # [Nb,1,1]

        # ── Torsion potential (3-term cosine) ─────────────────────────────────
        V1 = self.V1[tj_t, tk_t].unsqueeze(1).unsqueeze(2)    # [Nb,1,1]
        V2 = self.V2[tj_t, tk_t].unsqueeze(1).unsqueeze(2)
        V3 = self.V3[tj_t, tk_t].unsqueeze(1).unsqueeze(2)

        cos2phi = 2.0 * cos_phi.pow(2) - 1.0
        cos3phi = 4.0 * cos_phi.pow(3) - 3.0 * cos_phi

        Vphi = (0.5 * V1 * (1.0 + cos_phi) +
                0.5 * V2 * (1.0 - cos2phi)  +
                0.5 * V3 * (1.0 + cos3phi))                    # [Nb,N,N]

        E_tor = (f12 * f13 * Vphi * dih_mask).sum()
        # Divide by 2: directed bonds (j,k) and (k,j) both iterate → double-count
        return E_tor * 0.5

    # ─────────────────────────────────────────────────────────────────────────
    # Forward
    # ─────────────────────────────────────────────────────────────────────────

    def forward(self, R: torch.Tensor) -> torch.Tensor:
        """Return E_bond + E_angle + E_torsion (kcal/mol)."""
        D  = torch.cdist(R, R)

        taper_mask = (D < self.r_cut_bo) & (D > 1e-6)

        bo_s, bo_p, bo_p2, bo_full = self._compute_bo_raw(D)

        bo_mask = (bo_full > _CUTOFF) & taper_mask

        abo = bo_full.sum(dim=1)

        E_bond = self._bond_energy(bo_s, bo_p, bo_p2, bo_mask)
        E_ang  = self._angle_energy(R, bo_full, bo_p, bo_p2, abo, bo_mask)
        E_tor  = self._torsion_energy(R, bo_full, bo_p, bo_p2, bo_mask)

        return E_bond + E_ang + E_tor

    def extra_repr(self):
        N = self.atom_types.shape[0]
        return f"N={N}, n_elem={self.n_elem}, r_cut_bo={self.r_cut_bo}"
