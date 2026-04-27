"""
aurora_io.py — AURORA Component 6: BGF Parser and Trajectory Writer
═══════════════════════════════════════════════════════════════════
Handles reading molecular geometries from BIOGRAF (.bgf) files and
writing trajectory outputs for visualization and analysis.

BGF column layout (reac.f readbgf L10494, writebgf L7366-7370)
────────────────────────────────────────────────────────────────
Fortran format string:
  '(7x,i5,1x,a5,1x,a3,1x,a1,1x,a5,3f10.5,1x,a5,i3,i2,1x,f8.5)'

Python 0-indexed column map:
  [0:6]   record type ('HETATM')
  [7:12]  atom index (int, 5 chars)
  [13:18] element label (5 chars) — strip digits/spaces to get symbol
  [19:22] residue name (3 chars)
  [23:24] chain (1 char)
  [25:30] residue sequence (5 chars)
  [30:40] X coordinate (Å, 10 chars, f10.5)
  [40:50] Y coordinate (Å, 10 chars, f10.5)
  [50:60] Z coordinate (Å, 10 chars, f10.5)
  [61:66] force-field type tag (5 chars)
  [66:69] bond group 1 (3 chars)
  [69:71] bond group 2 (2 chars)
  [72:80] initial charge (8 chars, f8.5)

CRYSTX line (if present):
  'CRYSTX  a    b    c    alpha beta gamma' (6 × f11.5 after 'CRYSTX  ')
"""

import os
import re
import csv
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple


# ──────────────────────────────────────────────────────────────────────────────
# Element-symbol extraction helper
# ──────────────────────────────────────────────────────────────────────────────

# All two-letter symbols that could appear in Au/Ag/Si/C/H/O/N/F/Cl/... systems
_TWO_LETTER = {
    'AU', 'AG', 'SI', 'AL', 'CA', 'CE', 'CL', 'CO', 'CU',
    'FE', 'HE', 'HF', 'KR', 'MG', 'MN', 'NA', 'NB', 'NE',
    'NI', 'PB', 'PT', 'RU', 'SB', 'SE', 'SN', 'SR', 'TI',
    'ZN', 'ZR',
}

def _label_to_symbol(label: str) -> str:
    """Convert a BGF label (e.g. 'Au1  ', 'C    ', 'CE1  ') to element symbol.

    Mirrors the cascade of if-statements in reac.f readbgf L10502-10550:
    strip digits and trailing spaces, then match against known two-letter
    symbols; fall back to first character.
    """
    raw = label.strip()
    # Remove trailing digits (e.g. 'Au1' → 'Au', 'C1' → 'C')
    raw = re.sub(r'\d+$', '', raw)
    if not raw:
        return 'X'
    upper2 = raw[:2].upper()
    if len(raw) >= 2 and upper2 in _TWO_LETTER:
        return raw[:2].capitalize()
    return raw[0].upper()


# ──────────────────────────────────────────────────────────────────────────────
# BGF reader
# ──────────────────────────────────────────────────────────────────────────────

class BGFReader:
    """Parse a BIOGRAF .bgf file into tensors.

    Attributes after parse()
    ─────────────────────────
    R         : FloatTensor  [N, 3]  atomic coordinates (Å)
    elements  : list[str]   [N]     element symbols ('Au', 'Si', …)
    labels    : list[str]   [N]     raw BGF label fields
    ff_types  : list[str]   [N]     force-field type tags
    charges   : FloatTensor  [N]    initial charges from BGF
    cell      : FloatTensor  [6]    a,b,c,α,β,γ (None if non-periodic)
    title     : str                  DESCRP line content
    ffield    : str                  FFIELD line content
    """

    def __init__(self, file_path: str, device: str = 'cpu'):
        self.file_path = file_path
        self.device    = device
        self.R         = None
        self.elements  = []
        self.labels    = []
        self.ff_types  = []
        self.charges   = None
        self.cell      = None
        self.title     = ''
        self.ffield    = ''

    def parse(self) -> 'BGFReader':
        coords   = []
        charges  = []
        elements = []
        labels   = []
        ff_types = []

        with open(self.file_path, 'r') as fh:
            for line in fh:
                rec = line[:6]

                # ── File header ───────────────────────────────────────────
                if rec in ('BIOGRF', 'XTLGRF'):
                    continue

                # ── Metadata ──────────────────────────────────────────────
                if rec == 'DESCRP':
                    self.title  = line[7:].strip()
                    continue
                if rec == 'FFIELD':
                    self.ffield = line[7:].strip()
                    continue
                if rec in ('REMARK', 'FORMAT', 'RUTYPE',
                           'CONECT', 'ORDER ', 'UNIT E', 'ENERGY'):
                    continue

                # ── Unit cell (reac.f L7355: 'CRYSTX ',6f11.5) ───────────
                if rec == 'CRYSTX':
                    parts = line[7:].split()
                    if len(parts) >= 6:
                        self.cell = torch.tensor(
                            [float(p) for p in parts[:6]],
                            dtype=torch.float32, device=self.device)
                    continue

                # ── Atom record (reac.f readbgf L10494) ──────────────────
                if rec == 'HETATM' or rec == 'ATOM  ':
                    # Index         [7:12]
                    # Label         [13:18]
                    # Residue name  [19:22]
                    # Chain         [23:24]
                    # Res seq       [25:30]
                    # X             [30:40]
                    # Y             [40:50]
                    # Z             [50:60]
                    # FF type       [61:66]
                    # Groups        [66:71]
                    # Charge        [72:80]
                    try:
                        label  = line[13:18]
                        x_c    = float(line[30:40])
                        y_c    = float(line[40:50])
                        z_c    = float(line[50:60])
                    except (ValueError, IndexError):
                        continue

                    ff_tag = line[61:66].strip() if len(line) > 66 else ''
                    chg    = 0.0
                    if len(line) > 72:
                        try:
                            chg = float(line[72:80])
                        except ValueError:
                            chg = 0.0

                    sym = _label_to_symbol(label)
                    elements.append(sym)
                    labels.append(label.strip())
                    ff_types.append(ff_tag)
                    coords.append([x_c, y_c, z_c])
                    charges.append(chg)
                    continue

                if rec.strip() == 'END':
                    break

        if not coords:
            raise ValueError(f"No HETATM records found in '{self.file_path}'")

        self.R        = torch.tensor(coords,  dtype=torch.float32, device=self.device)
        self.charges  = torch.tensor(charges, dtype=torch.float32, device=self.device)
        self.elements = elements
        self.labels   = labels
        self.ff_types = ff_types
        return self

    @property
    def N(self) -> int:
        return len(self.elements)


# ──────────────────────────────────────────────────────────────────────────────
# BGF writer
# ──────────────────────────────────────────────────────────────────────────────

class BGFWriter:
    """Write a BIOGRAF .bgf snapshot.

    Fortran format (writebgf, reac.f L7366-7370):
      FORMAT ATOM   (a6,1x,i5,1x,a5,1x,a3,1x,a1,1x,a5,3f10.5,1x,a5,i3,i2,1x,f8.5)
      HETATM  idx   label res  chain resnum  X         Y         Z         fftype g1 g2 charge
    """

    @staticmethod
    def write(file_path: str,
              R:         torch.Tensor,
              elements:  List[str],
              ff_types:  Optional[List[str]] = None,
              charges:   Optional[torch.Tensor] = None,
              cell:      Optional[torch.Tensor] = None,
              title:     str = 'AURORA snapshot',
              ffield:    str = ''):
        """Write a single BGF geometry file.

        Parameters
        ----------
        file_path : output path
        R         : [N, 3]  coordinates (Å)
        elements  : [N]     element symbols
        ff_types  : [N]     force-field type strings (optional, defaults to element)
        charges   : [N]     per-atom charges (optional, defaults to 0)
        cell      : [6]     a,b,c,α,β,γ for periodic systems
        title     : str     DESCRP line
        ffield    : str     FFIELD file reference
        """
        N   = R.shape[0]
        R_n = R.detach().cpu().numpy()
        q_n = charges.detach().cpu().numpy() if charges is not None else np.zeros(N)
        fft = ff_types if ff_types is not None else elements

        with open(file_path, 'w') as fh:
            fh.write('BIOGRF 400\n')
            fh.write(f'DESCRP {title}\n')
            if ffield:
                fh.write(f'FFIELD {ffield}\n')
            if cell is not None:
                c = cell.cpu().numpy()
                fh.write(f'CRYSTX {c[0]:11.5f}{c[1]:11.5f}{c[2]:11.5f}'
                         f'{c[3]:11.5f}{c[4]:11.5f}{c[5]:11.5f}\n')
            fh.write('FORMAT ATOM   (a6,1x,i5,1x,a5,1x,a3,1x,a1,1x,a5,'
                     '3f10.5,1x,a5,i3,i2,1x,f8.5)\n')
            for i in range(N):
                sym  = elements[i]
                ff   = fft[i][:5].ljust(5) if fft[i] else sym.ljust(5)
                label = sym.ljust(5)
                # HETATM  idx   label res  chain resnum  X    Y    Z    fftype g1 g2 charge
                fh.write(
                    f'HETATM {i+1:5d} {label} MOL 1 {i+1:5d}'
                    f'{R_n[i,0]:10.5f}{R_n[i,1]:10.5f}{R_n[i,2]:10.5f} '
                    f'{ff}{1:3d}{1:2d} {q_n[i]:8.5f}\n')
            fh.write('FORMAT CONECT (a6,12i6)\n')
            fh.write('END\n')


# ──────────────────────────────────────────────────────────────────────────────
# Trajectory writer — extended XYZ (OVITO/VMD compatible)
# ──────────────────────────────────────────────────────────────────────────────

class TrajectoryWriter:
    """Append MD snapshots to an extended .xyz file.

    Explicit electrons are written as element 'X' so OVITO/VMD can
    render them separately from nuclei.
    """

    def __init__(self,
                 traj_path:  str,
                 elements:   List[str],
                 cell:       Optional[torch.Tensor] = None,
                 mode:       str = 'w'):
        """
        Parameters
        ----------
        traj_path : output .xyz path (opened in append mode)
        elements  : [N_core]  element symbols of host lattice atoms
        cell      : [6] or None  unit cell (a,b,c,α,β,γ)
        mode      : 'w' to overwrite, 'a' to append
        """
        self.traj_path = traj_path
        self.elements  = elements
        self.cell      = cell
        # Clear or append
        with open(traj_path, mode):
            pass

    def write_frame(self,
                    step:    int,
                    R:       torch.Tensor,          # [N_core, 3]
                    x_elec:  Optional[torch.Tensor] = None,  # [Ne, 3]
                    charges: Optional[torch.Tensor] = None,  # [N_core]
                    energies: Optional[Dict[str, float]] = None):
        """Append one snapshot in extended XYZ format.

        The comment line carries step index, energy breakdown, and (if
        present) unit cell lattice vectors for OVITO lattice rendering.
        """
        R_np = R.detach().cpu().numpy()
        N    = len(self.elements)
        Ne   = x_elec.shape[0] if x_elec is not None else 0
        total_atoms = N + Ne

        # Build comment line
        comment = f'step={step}'
        if energies:
            comment += '  ' + '  '.join(f'{k}={v:.4f}' for k, v in energies.items())
        if self.cell is not None:
            c = self.cell.cpu().numpy()
            comment += (f'  Lattice="{c[0]:.5f} 0 0  0 {c[1]:.5f} 0  0 0 {c[2]:.5f}"')
        if charges is not None:
            q_s = ' '.join(f'{q:.4f}' for q in charges.detach().cpu().numpy())
            comment += f'  charges="{q_s}"'

        with open(self.traj_path, 'a') as fh:
            fh.write(f'{total_atoms}\n')
            fh.write(f'{comment}\n')
            for i, sym in enumerate(self.elements):
                fh.write(f'{sym} {R_np[i,0]:.6f} {R_np[i,1]:.6f} {R_np[i,2]:.6f}\n')
            if x_elec is not None:
                x_np = x_elec.detach().cpu().numpy()
                for i in range(Ne):
                    fh.write(f'X {x_np[i,0]:.6f} {x_np[i,1]:.6f} {x_np[i,2]:.6f}\n')


# ──────────────────────────────────────────────────────────────────────────────
# Energy / convergence logger  (CSV)
# ──────────────────────────────────────────────────────────────────────────────

class EnergyLogger:
    """Append per-step energy breakdowns to a CSV file.

    Writes a header on first call if the file does not exist.
    Thread-safe enough for single-process MD runs.
    """

    def __init__(self, log_path: str):
        self.log_path    = log_path
        self._wrote_hdr  = os.path.exists(log_path)

    def log(self, step: int, energy_dict: Dict[str, float]):
        """Append one row.  energy_dict values must be Python floats."""
        write_hdr = not self._wrote_hdr
        with open(self.log_path, 'a', newline='') as fh:
            writer = csv.writer(fh)
            if write_hdr:
                writer.writerow(['step'] + list(energy_dict.keys()))
                self._wrote_hdr = True
            writer.writerow([step] + [f'{v:.6f}' for v in energy_dict.values()])


# ──────────────────────────────────────────────────────────────────────────────
# Convenience top-level API  (mirrors user's AuroraIO sketch)
# ──────────────────────────────────────────────────────────────────────────────

class AuroraIO:
    """Thin static-method façade over BGFReader / TrajectoryWriter / EnergyLogger.

    Provided for drop-in compatibility with the whitepaper pseudo-code.
    """

    @staticmethod
    def read_bgf(file_path: str,
                 device:    str = 'cpu') -> Tuple[torch.Tensor, List[str]]:
        """Parse a .bgf file.  Returns (R [N,3], elements [N])."""
        reader = BGFReader(file_path, device=device).parse()
        return reader.R, reader.elements

    @staticmethod
    def read_bgf_full(file_path: str,
                      device:    str = 'cpu') -> BGFReader:
        """Parse and return the full BGFReader object (charges, cell, etc.)."""
        return BGFReader(file_path, device=device).parse()

    @staticmethod
    def write_bgf(file_path: str,
                  R:         torch.Tensor,
                  elements:  List[str],
                  **kwargs):
        """Write a single BGF snapshot.  kwargs forwarded to BGFWriter.write."""
        BGFWriter.write(file_path, R, elements, **kwargs)

    @staticmethod
    def write_traj(file_path: str,
                   step:      int,
                   R:         torch.Tensor,
                   elements:  List[str],
                   x_elec:    Optional[torch.Tensor] = None,
                   charges:   Optional[torch.Tensor] = None,
                   energies:  Optional[Dict[str, float]] = None):
        """Append one frame to an extended XYZ trajectory."""
        writer = TrajectoryWriter(file_path, elements, mode='a')
        writer.write_frame(step, R, x_elec=x_elec,
                           charges=charges, energies=energies)

    @staticmethod
    def log_results(file_path:   str,
                    step:        int,
                    energy_dict: Dict[str, float]):
        """Append one row to a CSV energy log."""
        EnergyLogger(file_path).log(step, energy_dict)
