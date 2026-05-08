"""Generate diagnostic plots from comparison_table.csv.

If matplotlib is not available, prints a warning and exits silently.

Usage:
    python experiments/ag_shell_filling/plot_shell_diagnostics.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CSV_PATH = RESULTS_DIR / "comparison_table.csv"


def load_csv(path: Path) -> list:
    if not path.exists():
        print(f"[WARNING] CSV not found: {path}")
        return []
    with open(path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    # Convert numeric fields
    for row in rows:
        for k, v in row.items():
            try:
                row[k] = float(v)
            except (ValueError, TypeError):
                pass
    return rows


def safe_list(rows, col):
    """Extract column, replacing NaN with None."""
    vals = []
    for r in rows:
        v = r.get(col, float("nan"))
        if isinstance(v, float) and math.isnan(v):
            vals.append(None)
        else:
            vals.append(v)
    return vals


def main():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("[WARNING] matplotlib not available. Skipping plots.")
        return 0

    rows = load_csv(CSV_PATH)
    if not rows:
        print("[WARNING] No data to plot.")
        return 0

    RESULTS_DIR.mkdir(exist_ok=True)

    ns = [int(r["n"]) for r in rows]
    ea_ref     = safe_list(rows, "EA_ref")
    ip_ref     = safe_list(rows, "IP_ref")
    base_ea    = safe_list(rows, "baseline_EA")
    base_ip    = safe_list(rows, "baseline_IP")
    pathA_ea   = safe_list(rows, "pathA_EA")
    pathA_ip   = safe_list(rows, "pathA_IP")
    pathB_ea   = safe_list(rows, "pathB_EA")
    pathB_ip   = safe_list(rows, "pathB_IP")
    pathC_ea   = safe_list(rows, "pathC_EA")
    pathC_ip   = safe_list(rows, "pathC_IP")
    parity     = safe_list(rows, "parity")

    shell_n_A  = safe_list(rows, "shell_E_neutral_A")
    shell_a_A  = safe_list(rows, "shell_E_anion_A")
    shell_c_A  = safe_list(rows, "shell_E_cation_A")
    shell_n_C  = safe_list(rows, "shell_E_neutral_C")
    shell_a_C  = safe_list(rows, "shell_E_anion_C")
    shell_c_C  = safe_list(rows, "shell_E_cation_C")

    tb_homo    = safe_list(rows, "tb_HOMO")
    tb_lumo    = safe_list(rows, "tb_LUMO")
    tb_gap     = safe_list(rows, "tb_gap_eV")

    base_ea_err  = safe_list(rows, "baseline_EA_err")
    pathA_ea_err = safe_list(rows, "pathA_EA_err")
    pathB_ea_err = safe_list(rows, "pathB_EA_err")
    pathC_ea_err = safe_list(rows, "pathC_EA_err")

    base_ip_err  = safe_list(rows, "baseline_IP_err")
    pathA_ip_err = safe_list(rows, "pathA_IP_err")
    pathB_ip_err = safe_list(rows, "pathB_IP_err")
    pathC_ip_err = safe_list(rows, "pathC_IP_err")

    def _plot_ea_ip(ys_dict, ylabel, fname, title):
        fig, ax = plt.subplots(figsize=(8, 5))
        styles = {
            "Ref":     ("black", "o", "-", 2),
            "Baseline":("gray",  "s", "--", 1.5),
            "Path A":  ("blue",  "^", "-", 1.5),
            "Path B":  ("green", "D", "-", 1.5),
            "Path C":  ("red",   "v", "-", 1.5),
        }
        for label, (y, (color, marker, ls, lw)) in zip(
                ys_dict.keys(),
                [(v, styles[k]) for k, v in zip(ys_dict.keys(), styles.values())]
        ):
            y_vals = ys_dict[label]
            ax.plot(ns, y_vals, color=color, marker=marker, linestyle=ls,
                    linewidth=lw, label=label)
        ax.set_xlabel("Cluster size n")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.set_xticks(ns)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / fname, dpi=120)
        plt.close(fig)
        print(f"  Saved: {RESULTS_DIR / fname}")

    # 1. EA vs n
    _plot_ea_ip({
        "Ref":      ea_ref,
        "Baseline": base_ea,
        "Path A":   pathA_ea,
        "Path B":   pathB_ea,
        "Path C":   pathC_ea,
    }, "EA (kcal/mol)", "ea_vs_n.png", "Electron Affinity vs Cluster Size")

    # 2. IP vs n
    _plot_ea_ip({
        "Ref":      ip_ref,
        "Baseline": base_ip,
        "Path A":   pathA_ip,
        "Path B":   pathB_ip,
        "Path C":   pathC_ip,
    }, "IP (kcal/mol)", "ip_vs_n.png", "Ionization Potential vs Cluster Size")

    # 3. EA residual
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, base_ea_err,  "gray",  marker="s", ls="--", label="Baseline")
    ax.plot(ns, pathA_ea_err, "blue",  marker="^", ls="-",  label="Path A")
    ax.plot(ns, pathB_ea_err, "green", marker="D", ls="-",  label="Path B")
    ax.plot(ns, pathC_ea_err, "red",   marker="v", ls="-",  label="Path C")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Cluster size n"); ax.set_ylabel("EA error (kcal/mol)")
    ax.set_title("EA Residuals"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_xticks(ns)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "ea_residual_vs_n.png", dpi=120)
    plt.close(fig)
    print(f"  Saved: {RESULTS_DIR / 'ea_residual_vs_n.png'}")

    # 4. IP residual
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, base_ip_err,  "gray",  marker="s", ls="--", label="Baseline")
    ax.plot(ns, pathA_ip_err, "blue",  marker="^", ls="-",  label="Path A")
    ax.plot(ns, pathB_ip_err, "green", marker="D", ls="-",  label="Path B")
    ax.plot(ns, pathC_ip_err, "red",   marker="v", ls="-",  label="Path C")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Cluster size n"); ax.set_ylabel("IP error (kcal/mol)")
    ax.set_title("IP Residuals"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_xticks(ns)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "ip_residual_vs_n.png", dpi=120)
    plt.close(fig)
    print(f"  Saved: {RESULTS_DIR / 'ip_residual_vs_n.png'}")

    # 5. EA residual vs parity
    fig, ax = plt.subplots(figsize=(6, 5))
    colors_par = ["red" if p == 1 else "blue" for p in parity]
    ax.scatter(ns, pathC_ea_err, c=colors_par, s=80, zorder=5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Cluster size n"); ax.set_ylabel("Path C EA error (kcal/mol)")
    ax.set_title("EA Residual vs Parity")
    ax.set_xticks(ns)
    patches = [mpatches.Patch(color="red", label="Even N_e (anion)"),
               mpatches.Patch(color="blue", label="Odd N_e (anion)")]
    ax.legend(handles=patches); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "residual_vs_parity.png", dpi=120)
    plt.close(fig)
    print(f"  Saved: {RESULTS_DIR / 'residual_vs_parity.png'}")

    # 6. Shell energy vs n
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, shell_n_A, "blue",  marker="o", ls="-",  label="A neutral")
    ax.plot(ns, shell_a_A, "blue",  marker="^", ls="--", label="A anion")
    ax.plot(ns, shell_c_A, "blue",  marker="s", ls=":",  label="A cation")
    ax.plot(ns, shell_n_C, "red",   marker="o", ls="-",  label="C neutral")
    ax.plot(ns, shell_a_C, "red",   marker="^", ls="--", label="C anion")
    ax.plot(ns, shell_c_C, "red",   marker="s", ls=":",  label="C cation")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("n"); ax.set_ylabel("Shell energy (kcal/mol)")
    ax.set_title("Shell Correction Energy vs n")
    ax.legend(fontsize=8); ax.set_xticks(ns); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "shell_energy_vs_n.png", dpi=120)
    plt.close(fig)
    print(f"  Saved: {RESULTS_DIR / 'shell_energy_vs_n.png'}")

    # 7. Per-atom shell energy
    fig, ax = plt.subplots(figsize=(8, 5))
    shell_pa_A = [v / n if v is not None else None for v, n in zip(shell_n_A, ns)]
    shell_pa_C = [v / n if v is not None else None for v, n in zip(shell_n_C, ns)]
    ax.plot(ns, shell_pa_A, "blue", marker="o", label="A per atom")
    ax.plot(ns, shell_pa_C, "red",  marker="o", label="C per atom")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("n"); ax.set_ylabel("Shell energy / atom (kcal/mol)")
    ax.set_title("Per-Atom Shell Correction")
    ax.legend(); ax.set_xticks(ns); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "shell_energy_per_atom_vs_n.png", dpi=120)
    plt.close(fig)
    print(f"  Saved: {RESULTS_DIR / 'shell_energy_per_atom_vs_n.png'}")

    # 8. TB gap vs n
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, tb_gap, "purple", marker="o", ls="-", label="TB HOMO-LUMO gap")
    ax.set_xlabel("n"); ax.set_ylabel("Gap (eV)")
    ax.set_title("TB HOMO-LUMO Gap vs Cluster Size")
    ax.set_xticks(ns); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "tb_gap_vs_n.png", dpi=120)
    plt.close(fig)
    print(f"  Saved: {RESULTS_DIR / 'tb_gap_vs_n.png'}")

    # 9. TB HOMO/LUMO levels vs n
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, tb_homo, "blue",   marker="o", label="HOMO")
    ax.plot(ns, tb_lumo, "orange", marker="s", label="LUMO")
    ax.fill_between(ns,
                    [h if h is not None else float("nan") for h in tb_homo],
                    [l if l is not None else float("nan") for l in tb_lumo],
                    alpha=0.15, color="green", label="gap")
    ax.set_xlabel("n"); ax.set_ylabel("Energy (eV)")
    ax.set_title("TB HOMO/LUMO Levels vs n")
    ax.set_xticks(ns); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "tb_occupations_vs_n.png", dpi=120)
    plt.close(fig)
    print(f"  Saved: {RESULTS_DIR / 'tb_occupations_vs_n.png'}")

    # 10. Force smoothness: |dE_shell/dR| vs n for a bond-stretch perturbation
    from aurora_tb_shell import TBShellCorrection
    from ag_clusters_dft import COORDS

    model_C_params = {}
    try:
        import json
        with open(RESULTS_DIR / "path_C_params.json") as f:
            model_C_params = json.load(f)
    except Exception:
        pass

    model_for_force = TBShellCorrection(w_tb=model_C_params.get("w_tb", 1.0))

    force_norms = []
    for n in ns:
        coords = COORDS.get((n, 0))
        if coords is None:
            force_norms.append(None)
            continue
        try:
            pos = torch.tensor(coords, dtype=torch.float32, requires_grad=True)
            out = model_for_force(pos, n, 0)
            E = out["energy"]
            grads = torch.autograd.grad(E, pos, create_graph=False)[0]
            force_norms.append(float(grads.norm().detach()))
        except Exception as e:
            force_norms.append(None)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, force_norms, "teal", marker="o")
    ax.set_xlabel("n"); ax.set_ylabel("|dE_shell/dR| (kcal/mol/Å)")
    ax.set_title("Force Smoothness vs Cluster Size (Path C)")
    ax.set_xticks(ns); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "force_smoothness.png", dpi=120)
    plt.close(fig)
    print(f"  Saved: {RESULTS_DIR / 'force_smoothness.png'}")

    print("\n[Done] All plots saved.")
    return 0


if __name__ == "__main__":
    # Add paths for standalone execution
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "data"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
