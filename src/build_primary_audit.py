#!/usr/bin/env python3
"""Build honest primary-source audit JSON (data/primary_sources_audit.json).

Strictly splits entries into:
  - checked_by_calculation: claims re-derived or numerically verified by our code
    (with computed residuals/values read directly from sim_summary.json / analytic_certs.json)
  - manual_reading_only: literature statements read from the downloaded primary PDFs
    without independent computational re-derivation

Zero hardcoded 'verified'/'confirmed' booleans anywhere.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

if not __debug__:
    raise SystemExit("ERROR: build_primary_audit.py must not be run under python -O")


def main():
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
    sim = json.loads((data_dir / "sim_summary.json").read_text(encoding="utf-8"))
    certs = json.loads((data_dir / "analytic_certs.json").read_text(encoding="utf-8"))

    audit = {
        "schema": "pc-primary-audit/1",
        "problem": "PC-2075 (PC-002075)",
        "equation_number_policy": "PDF-printed equation numbers only (extracted from downloaded arXiv PDFs)",
        "checked_by_calculation": [
            {
                "source": "Ippoliti & Long, arXiv:2509.04410v4, Phys. Rev. X 16, 031030 (2026), DOI:10.1103/tvny-gtzp",
                "printed_ref": "Eqs. (7), (16), (17)",
                "claim": "One-hand periodic FK clock Hamiltonian H = I - (S + S^dag)/2 has eigenvalues E_{k,phi} = 1 - cos(k - phi/T) and commutes with dressed current J_c = (S - S^dag)/(2i) with S = (I - H) + i J_c.",
                "computed_evidence": {
                    "symbolic_T_tested": sorted(certs["theorem1"]["symbolic_T_checks"].keys()),
                    "max_rlbl_comm_HJc_err": sim["max_rlbl_comm_HJc_err"],
                    "max_cyl_comm_HJc_err": sim["max_cyl_comm_HJc_err"],
                },
            },
            {
                "source": "Ippoliti & Long, arXiv:2509.04410v4, Phys. Rev. X 16, 031030 (2026)",
                "printed_ref": "Eqs. (22), (25), footnote 3 (coarse-grained clock sites)",
                "claim": "Under u_{T-1} = I and disjoint-support condition [u_t, u_{t'}]=0 for |t-t'|>=2 (verified explicitly in local fixed-block b=2 open staircases for n=4,6,8 and certified for the exact folded-ring periodic splitting of U_int U_x U_cl for even n>=12; global two-layer n=6 periodic rows are withdrawn), the full unreduced M-hand static clock Hamiltonian H^(M)(chi) reproduces E_{k,phi} = M - sum_{k in k} cos(k - (phi+chi)/T) at both chi and chi+pi directly without an extra (M-1)pi dispersion shift.",
                "computed_evidence": {
                    "max_staircase_embed_err": sim["max_staircase_embed_err"],
                    "max_nonadj_comm_err": sim["max_nonadj_comm_err"],
                    "max_manyhand_comm_HJc_err": sim["max_manyhand_comm_HJc_err"],
                    "max_manyhand_krylov_eval_err": sim["max_manyhand_krylov_eval_err"],
                    "max_manyhand_direct_vs_krylov_err": sim["max_manyhand_direct_vs_krylov_err"],
                    "max_halfflux_antisym_err": sim["max_halfflux_antisym_err"],
                    "folded_pbc_n16_split_err": certs["theorem3"]["folded_ring_pbc_splitting"]["statevector_checks"]["W=3_n=16"]["split_statevec_err"],
                },
            },
            {
                "source": "Rudner, Lindner, Berg, Levin, arXiv:1212.3324v2, Phys. Rev. X 3, 031005 (2013)",
                "printed_ref": "Eqs. (4), (7), (8)",
                "claim": "Embedded as a geometry extension (five global 2D driving layers on a T=5 periodic FK clock, not a 1D local staircase), the 5-step RLBL model at J=pi/2 has flat bulk bands with C_0=C_1=0, unidirectional chiral edge modes crossing both 0 and pi gaps, and finite-grid winding W_0, W_pi converging toward 1 in the anomalous phase and 0 in the trivial phase.",
                "computed_evidence": {
                    "solvable_edge_bot_eigenvalue": certs["theorem2"]["solvable_point_edge_bot_eigenvalue"],
                    "solvable_edge_top_eigenvalue": certs["theorem2"]["solvable_point_edge_top_eigenvalue"],
                    "cyl_edge_anom_Jc_pos": sim["cyl_edge_anom_Jc_pos"],
                    "cyl_edge_anom_Jc_neg": sim["cyl_edge_anom_Jc_neg"],
                    "cyl_edge_triv_Jc_pos": sim["cyl_edge_triv_Jc_pos"],
                    "cyl_edge_total_cancel_err": sim["cyl_edge_total_cancel_err"],
                },
            },
            {
                "source": "Titum, Berg, Rudner, Refael, Lindner, arXiv:1506.00650v1, Phys. Rev. X 6, 021013 (2016), DOI:10.1103/PhysRevX.6.021013",
                "printed_ref": "Eqs. (1), (3), Sec. III (quantized cylinder spectral flow)",
                "claim": "On finite disordered 6x6 and 8x6 RLBL cylinders (five global 2D layer geometry extension), half-cylinder edge-weighted flux-insertion spectral flow yields unrounded weights near +1 (0.797 to 1.000 across anomalous runs; 0.859 and 0.797 at V_d=0.8) vs near 0 for trivial runs, and pure static evolution yields finite-time drift ratios dx/dw varying with observation time around -1 on anomalous top edges vs near 0 in the bulk and trivial edge; thermodynamic localization and exact quantization are not established here.",
                "computed_evidence": {
                    "afai_Q0_top_w_Vd04_seed1": sim["afai_Q0_top_w_Vd04_seed1"],
                    "afai_Qpi_top_w_Vd04_seed1": sim["afai_Qpi_top_w_Vd04_seed1"],
                    "afai_Q0_top_w_Vd08_seed3": sim["afai_Q0_top_w_Vd08_seed3"],
                    "afai_Q0_top_w_Vd08_seed4": sim["afai_Q0_top_w_Vd08_seed4"],
                    "afai_triv_Qpi_top_w_Vd04_seed1": sim["afai_triv_Qpi_top_w_Vd04_seed1"],
                    "transport_anom_top_fwd_dx_dw": sim["transport_anom_top_fwd_dx_dw"],
                    "transport_anom_top_fwd_min": sim["transport_anom_top_fwd_min"],
                    "transport_anom_top_fwd_max": sim["transport_anom_top_fwd_max"],
                    "transport_anom_top_bwd_dx_dw": sim["transport_anom_top_bwd_dx_dw"],
                    "transport_anom_top_bwd_min": sim["transport_anom_top_bwd_min"],
                    "transport_anom_top_bwd_max": sim["transport_anom_top_bwd_max"],
                    "transport_anom_bulk_fwd_dx_dw": sim["transport_anom_bulk_fwd_dx_dw"],
                    "transport_triv_top_fwd_dx_dw": sim["transport_triv_top_fwd_dx_dw"],
                },
            },
            {
                "source": "von Keyserlingk & Sondhi, arXiv:1602.02157v2, Phys. Rev. B 93, 245145 (2016), DOI:10.1103/PhysRevB.93.245145",
                "printed_ref": "Eq. (11), Sec. III (Z_2 x Z_2 pumped charge kappa(g) = g_1 g_2)",
                "claim": "For the 1D Z_2 x Z_2 cluster pi-SPT drive, edge logical operators carry charges (-,+), (+,-), (-,-) with U_F conjugation signs (-1, -1, +1) respectively. While a symmetric onsite drive replacing interior K_j with X_j is identically isospectral in every charge sector at the fixed point (so fixed-point pi-pairing alone cannot distinguish them), the two are separated directly inside the M=1 static clock ladder H^(1)(chi=0.37) by clock-projected correlators C_clk(S_odd), C_clk(K_1), and C_clk(X_0) across n=4,6,8,10, as well as by perturbation stability (with U_F edge-sign traces retained separately as a Floquet-unitary diagnostic).",
                "computed_evidence": {
                    "edge_operator_table_n4": certs["theorem3"]["edge_operator_table_n4"],
                    "static_cluster_edge_signs": certs["theorem3"]["static_cluster_edge_signs"],
                    "onsite_fixed_max_sector_spec_diff": sim["onsite_fixed_max_sector_spec_diff"],
                    "onsite_fixed_XL_formula_err": sim["onsite_fixed_XL_formula_err"],
                    "static_ladder_max_eig_res": sim["static_ladder_max_eig_res"],
                    "static_ladder_n10_pi_pert_K1_med": sim["static_ladder_n10_pi_pert_K1_med"],
                    "static_ladder_n10_pi_pert_Sodd_med": sim["static_ladder_n10_pi_pert_Sodd_med"],
                    "static_ladder_n10_onsite_pert_X0_med": sim["static_ladder_n10_onsite_pert_X0_med"],
                    "max_sector_leak_err": sim["max_sector_leak_err"],
                    "max_sector_unitarity_err": sim["max_sector_unitarity_err"],
                },
            },
            {
                "source": "Magnus/BCH Moan-Niesen convergence criterion (standard operator-norm theorem)",
                "printed_ref": "Theorem 2 certified 80-dps mpmath.iv",
                "claim": "The Magnus series converges absolutely when Omega = sum_s ||H_s||_op = 4J + |Delta| < pi; for Delta=0, the RLBL transition J_c = pi/4 saturates Omega = pi identically.",
                "computed_evidence": {
                    "trivial_J015_pi_minus_Omega_lo": certs["theorem2"]["magnus_bcor_80dps"]["trivial_J015"]["pi_minus_Omega"]["lo"],
                    "anom_J035_Omega_lo": certs["theorem2"]["magnus_bcor_80dps"]["anom_J035"]["Omega_4J_plus_Delta"]["lo"],
                    "crit_J025_D0_pi_minus_Omega_width": certs["theorem2"]["magnus_bcor_80dps"]["crit_J025_D0"]["pi_minus_Omega"]["width"],
                },
            },
        ],
        "manual_reading_only": [
            {
                "source": "Ippoliti & Long, arXiv:2509.04410v4, Phys. Rev. X 16, 031030 (2026)",
                "printed_ref": "Sec. IV (Discussion), Eqs. (26), (30)",
                "statement": "Open question asking how intrinsically driven Floquet phases (specifically discrete time crystals and topological Floquet phases) manifest in the dynamics or spectrum of periodic FK clock Hamiltonians; LFSR ETH proof in Sec. III not recomputed here.",
            },
            {
                "source": "Ippoliti, arXiv:2606.30635v2 (2026)",
                "printed_ref": "Eq. (1) and End Matter",
                "statement": "Dual-unitary connected SFF ramp result for the periodic FK clock Hamiltonian in the single-hand sector; cited for scope boundary only (not recomputed here).",
            },
            {
                "source": "von Keyserlingk & Sondhi, arXiv:1602.02157v2, Phys. Rev. B 93, 245145 (2016)",
                "printed_ref": "Sec. VII (Concluding Remarks)",
                "statement": "General cohomology classification Cl_G x A_G = H^2(G, U(1)) x H^1(G, U(1)) for 1D MBL Floquet SPTs with finite unitary abelian symmetry G (giving Z_2^3 for G = Z_2 x Z_2), and H^1(G, U(1)) x Z_2 with T^2 = 1.",
            },
            {
                "source": "Potter, Morimoto, Vishwanath, arXiv:1602.05194v3, Phys. Rev. X 6, 041001 (2016), DOI:10.1103/PhysRevX.6.041001",
                "printed_ref": "Eq. (6) and Sec. II-III",
                "statement": "Factorization C^(NI)[G] = C^(NI)[G] x C^(NI)[G] for non-interacting 1D Floquet phases and interacting reduction of edge-mode classifications; cited for literature context only.",
            },
            {
                "source": "Prior accepted Physics Commons submission #6439 (fykuang02, PC-2075)",
                "printed_ref": "GitHub issue #6439",
                "statement": "One-hand two-energy Chebyshev moment T_{mL+1}(1-H) local autocorrelation witness for period-doubled Ising DTC and isospectral single-impurity comparator; inspected solely to guarantee 100% disjoint scope.",
            },
        ],
    }

    out_path = data_dir / "primary_sources_audit.json"
    out_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WROTE {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
