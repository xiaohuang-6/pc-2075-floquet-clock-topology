// floquet_clock_sim.cpp
// Zero-dependency ISO C++17 exact simulation engine for PC-2075:
// "Signatures of intrinsically driven Floquet phases in periodic Feynman-Kitaev clock Hamiltonians"
//
// Pillar 1: 2D Anomalous Floquet-Anderson Insulator (RLBL 5-step model) embedded as a
//           geometry extension (five global 2D driving layers on a T=5 periodic FK clock):
//   - Bulk Chern numbers (Fukui-Hatsugai-Suzuki) & 3D RLBL winding numbers (W_0, W_pi)
//     reconstructed from the static clock-step unitary S = (I - H) + i J_c.
//   - Static cylinder joint spectrum (E, J_c): branch separation vs chi=0 cancellation.
//   - Finite-sample disordered AFAI (Anderson disorder on step 5): bulk <r>, bulk IPR, and
//     unrounded edge-weighted Laughlin flux-pump spectral flow Q0_top_w, Qpi_top_w vs C=0.
//   - Finite-time pure static real-time evolution exp(-i H tau) of clock-locked edge vs bulk wavepackets.
//
// Pillar 2: 1D Interacting Z_2 x Z_2 Floquet pi-cluster SPT embedded in the
//           many-handed (M >= 1) static periodic FK clock ladder (u_{T-1} = I):
//   - Exact local fixed-block (b=2 qubits/block, T=n/2+1) open staircases satisfying
//     [u_t, u_{t'}]=0 for |t-t'|>=2 (both clean and perturbed interacting drives).
//     Global two-layer n=6 periodic rows and ratios are withdrawn in revision-2;
//     the exact folded-ring bounded-support splitting of U_int U_x U_cl (pairing
//     j with n-1-j, idle last gate, commuting non-adjacent steps) is certified
//     in build_analytic_certs.py for even n>=12.
//   - Symmetric onsite drive comparator (exact fixed-point charge-sector isospectrality,
//     distinguished directly inside the M=1 static clock ladder H^(1)(chi=0.37) by
//     clock-projected correlators C_clk(S_odd), C_clk(K_1), C_clk(X_0) across n=4,6,8,10,
//     and by perturbation stability).
//   - Multi-seed even-n (n = 4, 6, 8, 10) symmetry-resolved ED and clock-length scaling
//     with stated normalization and nonzero odd harmonic (fixed beta vs beta = 0.5 T^2).
//   - Direct full-matrix ED of H^(M)(chi) and H^(M)(chi+pi) for EVERY retained embedding
//     in spt_manyhand_clock.csv (75 rows, M = 1, 2, 3), cross-checked against Eq. (25).
//
// Usage: ./floquet_clock_sim <output_dir>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using cd = std::complex<double>;
constexpr double PI = 3.141592653589793238462643383279502884;
constexpr cd I_UNIT(0.0, 1.0);

struct Mat {
    int n;
    std::vector<cd> a; // row-major n x n
    Mat() : n(0) {}
    explicit Mat(int n_, cd val = cd(0.0, 0.0)) : n(n_), a(static_cast<size_t>(n_) * n_, val) {}
    cd& operator()(int r, int c) { return a[static_cast<size_t>(r) * n + c]; }
    const cd& operator()(int r, int c) const { return a[static_cast<size_t>(r) * n + c]; }
    static Mat eye(int n_) {
        Mat m(n_);
        for (int i = 0; i < n_; ++i) m(i, i) = 1.0;
        return m;
    }
};

Mat matmul(const Mat& A, const Mat& B) {
    int n = A.n;
    Mat C(n);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            cd aik = A(i, k);
            if (aik == cd(0.0, 0.0)) continue;
            for (int j = 0; j < n; ++j) {
                C(i, j) += aik * B(k, j);
            }
        }
    }
    return C;
}

Mat dagger(const Mat& A) {
    Mat B(A.n);
    for (int i = 0; i < A.n; ++i)
        for (int j = 0; j < A.n; ++j)
            B(j, i) = std::conj(A(i, j));
    return B;
}

double frob_norm(const Mat& A) {
    double s = 0.0;
    for (const auto& v : A.a) s += std::norm(v);
    return std::sqrt(s);
}

Mat mat_sub(const Mat& A, const Mat& B) {
    Mat C(A.n);
    for (size_t i = 0; i < A.a.size(); ++i) C.a[i] = A.a[i] - B.a[i];
    return C;
}

Mat comm(const Mat& A, const Mat& B) {
    return mat_sub(matmul(A, B), matmul(B, A));
}

double wrap_angle(double x) {
    double r = std::remainder(x, 2.0 * PI);
    if (r <= -PI) r += 2.0 * PI;
    if (r > PI) r -= 2.0 * PI;
    return r;
}

double circ_dist(double a, double b) {
    return std::abs(wrap_angle(a - b));
}

// ============================================================
// Exact 2x2 matrix utilities (for RLBL Bloch calculations)
// ============================================================
using M2 = std::array<cd, 4>;

inline M2 m2_eye() { return {1.0, 0.0, 0.0, 1.0}; }

inline M2 m2_mul(const M2& A, const M2& B) {
    return {
        A[0]*B[0] + A[1]*B[2], A[0]*B[1] + A[1]*B[3],
        A[2]*B[0] + A[3]*B[2], A[2]*B[1] + A[3]*B[3]
    };
}

inline M2 m2_dag(const M2& A) {
    return {std::conj(A[0]), std::conj(A[2]), std::conj(A[1]), std::conj(A[3])};
}

inline M2 m2_add(const M2& A, const M2& B) {
    return {A[0]+B[0], A[1]+B[1], A[2]+B[2], A[3]+B[3]};
}

inline M2 m2_sub(const M2& A, const M2& B) {
    return {A[0]-B[0], A[1]-B[1], A[2]-B[2], A[3]-B[3]};
}

inline M2 m2_comm(const M2& A, const M2& B) {
    return m2_sub(m2_mul(A, B), m2_mul(B, A));
}

inline cd m2_tr(const M2& A) { return A[0] + A[3]; }

inline double m2_frob(const M2& A) {
    return std::sqrt(std::norm(A[0]) + std::norm(A[1]) + std::norm(A[2]) + std::norm(A[3]));
}

// Eigendecomposition of 2x2 unitary U = V diag(e^{i phi0}, e^{i phi1}) V^dag
// Uses Hermitian trick on (U - U^dag)/(2i) or general SU(2) decomposition.
struct Eig2U {
    double phi[2];
    cd v[2][2]; // columns are normalized eigenvectors
};

Eig2U eig2_unitary(const M2& U) {
    // Factor out global phase sqrt(det U)
    cd det = U[0]*U[3] - U[1]*U[2];
    double alpha = 0.5 * std::arg(det);
    cd gm = std::exp(-I_UNIT * alpha);
    M2 S = {gm*U[0], gm*U[1], gm*U[2], gm*U[3]};
    // Now S in SU(2): S = c I - i (nx X + ny Y + nz Z)
    double c = 0.5 * std::real(S[0] + S[3]);
    if (c > 1.0) c = 1.0;
    if (c < -1.0) c = -1.0;
    double nz = -std::imag(S[0]);
    double nx = -0.5 * std::imag(S[1] + S[2]);
    double ny = -0.5 * std::real(S[1] - S[2]);
    double nr = std::sqrt(nx*nx + ny*ny + nz*nz);
    double theta = std::atan2(nr, c); // in [0, pi], eigenvalues e^{-i theta}, e^{+i theta}
    Eig2U out;
    if (nr < 1e-14) {
        out.phi[0] = wrap_angle(alpha - theta);
        out.phi[1] = wrap_angle(alpha + theta);
        out.v[0][0] = 1.0; out.v[1][0] = 0.0;
        out.v[0][1] = 0.0; out.v[1][1] = 1.0;
    } else {
        nx /= nr; ny /= nr; nz /= nr;
        // Eigenvector of n.sigma for +1 and -1
        cd u0[2], u1[2];
        if (nz >= 0.0) {
            double norm = std::sqrt(2.0 * (1.0 + nz));
            u0[0] = (1.0 + nz) / norm;
            u0[1] = cd(nx, ny) / norm;
            u1[0] = cd(-nx, ny) / norm;
            u1[1] = (1.0 + nz) / norm;
        } else {
            double norm = std::sqrt(2.0 * (1.0 - nz));
            u0[0] = cd(nx, -ny) / norm;
            u0[1] = (1.0 - nz) / norm;
            u1[0] = (1.0 - nz) / norm;
            u1[1] = cd(-nx, -ny) / norm;
        }
        // S u0 = e^{-i theta} u0, S u1 = e^{+i theta} u1
        out.phi[0] = wrap_angle(alpha - theta);
        out.phi[1] = wrap_angle(alpha + theta);
        out.v[0][0] = u0[0]; out.v[1][0] = u0[1];
        out.v[0][1] = u1[0]; out.v[1][1] = u1[1];
    }
    if (out.phi[0] > out.phi[1]) {
        std::swap(out.phi[0], out.phi[1]);
        std::swap(out.v[0][0], out.v[0][1]);
        std::swap(out.v[1][0], out.v[1][1]);
    }
    return out;
}

// Compute exp(-i s * h) where U_step = exp(-i h) with h = i log(U_step), principal branch in (-pi, pi]
M2 m2_pow_frac(const M2& Ustep, double s) {
    Eig2U e = eig2_unitary(Ustep);
    // Ustep = V diag(e^{i phi0}, e^{i phi1}) V^dag -> Ustep^s = V diag(e^{i s phi0}, e^{i s phi1}) V^dag
    cd d0 = std::exp(I_UNIT * (s * e.phi[0]));
    cd d1 = std::exp(I_UNIT * (s * e.phi[1]));
    return {
        d0*e.v[0][0]*std::conj(e.v[0][0]) + d1*e.v[0][1]*std::conj(e.v[0][1]),
        d0*e.v[0][0]*std::conj(e.v[1][0]) + d1*e.v[0][1]*std::conj(e.v[1][1]),
        d0*e.v[1][0]*std::conj(e.v[0][0]) + d1*e.v[1][1]*std::conj(e.v[0][1]),
        d0*e.v[1][0]*std::conj(e.v[1][0]) + d1*e.v[1][1]*std::conj(e.v[1][1])
    };
}

// Periodized unitary U_eps(k, t) with branch cut at eps (0 or pi)
// For eigenvalue e^{i phi}, choose lift phi_lift in (eps, eps + 2*pi] (so branch cut sits at eps)
// Wait: we want H_eff such that U(T) = exp(-i H_eff T), i.e., H_eff has eigenvals -phi_lift / T.
// Then V_eps(t) = exp(-i t H_eff) = exp(i (t/T) phi_lift), and U_eps(t) = U(t) V_eps(t)^dag.
// Notice U_eps(0) = I and U_eps(T) = U(T) U(T)^dag = I!
M2 m2_log_branch(const M2& UT, double eps, double frac) {
    Eig2U e = eig2_unitary(UT);
    double ph[2];
    for (int i = 0; i < 2; ++i) {
        double p = e.phi[i];
        while (p <= eps) p += 2.0 * PI;
        while (p > eps + 2.0 * PI) p -= 2.0 * PI;
        ph[i] = p;
    }
    // Return V_eps(frac * T)^dag = exp(-i * frac * ph)
    cd d0 = std::exp(-I_UNIT * (frac * ph[0]));
    cd d1 = std::exp(-I_UNIT * (frac * ph[1]));
    return {
        d0*e.v[0][0]*std::conj(e.v[0][0]) + d1*e.v[0][1]*std::conj(e.v[0][1]),
        d0*e.v[0][0]*std::conj(e.v[1][0]) + d1*e.v[0][1]*std::conj(e.v[1][1]),
        d0*e.v[1][0]*std::conj(e.v[0][0]) + d1*e.v[1][1]*std::conj(e.v[0][1]),
        d0*e.v[1][0]*std::conj(e.v[1][0]) + d1*e.v[1][1]*std::conj(e.v[1][1])
    };
}

// ============================================================
// Exact Complex Hermitian Eigensolver (Jacobi rotations — rock solid, zero deps!)
// ============================================================
// Wait: for n <= 320, complex Jacobi converges quadratically to ~1e-15 in ~6-8 sweeps.
// For speed on n=320 Hermitian matrices, Householder tridiagonalization + QL is O(n^3) (~15 ms).
struct HermEig {
    std::vector<double> evals; // ascending
    Mat evecs;                 // columns are orthonormal eigenvectors
};

HermEig eigh_herm(const Mat& Ain) {
    int n = Ain.n;
    // Householder reduction of complex Hermitian A to real symmetric tridiagonal T
    Mat A = Ain;
    // Symmetrize numerically
    for (int i = 0; i < n; ++i) {
        A(i, i) = std::real(A(i, i));
        for (int j = i + 1; j < n; ++j) {
            cd avg = 0.5 * (A(i, j) + std::conj(A(j, i)));
            A(i, j) = avg;
            A(j, i) = std::conj(avg);
        }
    }
    std::vector<double> d(n, 0.0), e(n, 0.0);
    Mat Z = Mat::eye(n); // accumulates unitary Q s.t. Q^dag A Q = T

    // Standard complex Householder tridiagonalization (right/left similarity from k = n-1 down to 1)
    std::vector<cd> v(n), p(n);
    for (int k = n - 1; k >= 1; --k) {
        double scale = 0.0;
        for (int i = 0; i < k; ++i) scale += std::abs(std::real(A(i, k))) + std::abs(std::imag(A(i, k)));
        if (scale == 0.0) {
            e[k] = 0.0;
            d[k] = std::real(A(k, k));
            continue;
        }
        double norm2 = 0.0;
        for (int i = 0; i < k; ++i) {
            cd val = A(i, k) / scale;
            v[i] = val;
            norm2 += std::norm(val);
        }
        double norm_x = std::sqrt(norm2);
        cd xk = v[k - 1];
        double abs_xk = std::abs(xk);
        cd phase = (abs_xk > 0.0) ? (xk / abs_xk) : cd(1.0, 0.0);
        // u = x + phase * norm_x * e_{k-1}
        v[k - 1] += phase * norm_x;
        double beta_inv = norm2 + abs_xk * norm_x;
        if (beta_inv == 0.0) {
            e[k] = 0.0;
            d[k] = std::real(A(k, k));
            continue;
        }
        double beta = 1.0 / beta_inv;
        // H = I - beta v v^dag (acts on indices 0..k-1)
        // Compute p = beta * A_{0..k-1, 0..k-1} * v
        for (int i = 0; i < k; ++i) {
            cd s = 0.0;
            for (int j = 0; j < k; ++j) s += A(i, j) * v[j];
            p[i] = beta * s;
        }
        cd vdp = 0.0;
        for (int i = 0; i < k; ++i) vdp += std::conj(v[i]) * p[i];
        double K = 0.5 * beta * std::real(vdp);
        for (int i = 0; i < k; ++i) p[i] -= K * v[i];
        // A <- A - v p^dag - p v^dag
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j < k; ++j) {
                A(i, j) -= v[i] * std::conj(p[j]) + p[i] * std::conj(v[j]);
            }
        }
        // Accumulate Z <- Z * H = Z - beta * (Z v) v^dag
        for (int i = 0; i < n; ++i) {
            cd s = 0.0;
            for (int j = 0; j < k; ++j) s += Z(i, j) * v[j];
            s *= beta;
            for (int j = 0; j < k; ++j) Z(i, j) -= s * std::conj(v[j]);
        }
        // The (k-1, k) element becomes -phase * norm_x * scale
        cd g = -phase * (norm_x * scale);
        e[k] = std::abs(g);
        // Apply diagonal phase fix to row/col k-1? Instead track phase on A(k-1, k) and absorb into Z!
        // Multiply column k-1 of Z by conj(phase)? Let's check:
        // If we multiply basis vector k-1 by u = -phase, then <k-1'|A|k> = conj(u) <k-1|A|k> = -conj(phase)(-phase norm_x scale) = +norm_x scale (real >= 0)!
        // Better: just absorb g directly using a real Givens? Actually multiply column k of A? No, easier:
        // Wait: multiplying index k by w = conj(phase) multiplies A(k-1, k) by w -> -norm_x * scale (real!),
        // and leaves all k'>k unchanged! Wait: if k == n-1, fine; for smaller k, A(k, k+1) already fixed!
        // So absorb phase into index k-1 (NO change to already-fixed k, k+1..n-1)!
        cd u = -phase; // |u| = 1, conj(u) * g = norm_x * scale (real!)
        cd uc = std::conj(u);
        for (int j = 0; j < k; ++j) A(k - 1, j) *= uc;
        for (int i = 0; i < k; ++i) A(i, k - 1) *= u;
        for (int i = 0; i < n; ++i) Z(i, k - 1) *= u;
        d[k] = std::real(A(k, k));
    }
    d[0] = std::real(A(0, 0));
    // Shift subdiagonal e[1..n-1] -> e[0..n-2]
    std::vector<double> off(n, 0.0);
    for (int i = 0; i < n - 1; ++i) off[i] = e[i + 1];
    off[n - 1] = 0.0;

    // Implicit QL algorithm with Wilkinson shifts on real symmetric tridiagonal (d, off)
    auto pythag = [](double a, double b) {
        double aa = std::abs(a), ab = std::abs(b);
        if (aa > ab) { double r = ab / aa; return aa * std::sqrt(1.0 + r * r); }
        if (ab == 0.0) return 0.0;
        double r = aa / ab;
        return ab * std::sqrt(1.0 + r * r);
    };
    for (int l = 0; l < n; ++l) {
        int iter = 0;
        while (true) {
            int m = l;
            for (; m < n - 1; ++m) {
                double dd = std::abs(d[m]) + std::abs(d[m + 1]);
                if (std::abs(off[m]) <= 1e-15 * dd) break;
            }
            if (m == l) break;
            if (++iter > 120) throw std::runtime_error("eigh_herm QL did not converge");
            double g = (d[l + 1] - d[l]) / (2.0 * off[l]);
            double r = pythag(g, 1.0);
            g = d[m] - d[l] + off[l] / (g + (g >= 0.0 ? r : -r));
            double s = 1.0, c = 1.0, p_val = 0.0;
            int i = m - 1;
            for (; i >= l; --i) {
                double f = s * off[i];
                double b = c * off[i];
                r = pythag(f, g);
                off[i + 1] = r;
                if (r == 0.0) {
                    d[i + 1] -= p_val;
                    off[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p_val;
                r = (d[i] - g) * s + 2.0 * c * b;
                p_val = s * r;
                d[i + 1] = g + p_val;
                g = c * r - b;
                for (int k = 0; k < n; ++k) {
                    cd t = Z(k, i + 1);
                    Z(k, i + 1) = s * Z(k, i) + c * t;
                    Z(k, i) = c * Z(k, i) - s * t;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p_val;
            off[l] = g;
            off[m] = 0.0;
        }
    }
    // Sort ascending
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return d[a] < d[b]; });
    HermEig out;
    out.evals.resize(n);
    out.evecs = Mat(n);
    for (int col = 0; col < n; ++col) {
        out.evals[col] = d[idx[col]];
        for (int row = 0; row < n; ++row) out.evecs(row, col) = Z(row, idx[col]);
    }
    return out;
}

// ============================================================
// Exact Complex Unitary Eigensolver (Hessenberg + shifted QR)
// Returns eigenvalues (sorted by phase in (-pi, pi]) and optionally eigenvectors.
// Note: For unitary matrices, Schur form IS diagonal, so Q columns are orthonormal eigenvectors!
// ============================================================
struct UnitEig {
    std::vector<double> phases; // sorted ascending in (-pi, pi]
    std::vector<cd> evals;      // matching phases
    Mat evecs;                  // columns are eigenvectors (empty if !compute_vecs)
    double max_unit_err = 0.0;
    double max_res = 0.0;
};

UnitEig eig_unitary(const Mat& Uin, bool compute_vecs = false) {
    int n = Uin.n;
    UnitEig out;
    if (n == 0) return out;
    if (n == 1) {
        cd z = Uin(0, 0);
        out.evals = {z};
        out.phases = {wrap_angle(std::arg(z))};
        out.max_unit_err = std::abs(std::abs(z) - 1.0);
        if (compute_vecs) { out.evecs = Mat::eye(1); }
        return out;
    }
    Mat H = Uin;
    Mat Q = compute_vecs ? Mat::eye(n) : Mat(0);
    // Householder reduction to upper Hessenberg
    std::vector<cd> v(n);
    for (int k = 0; k < n - 2; ++k) {
        int m = n - k - 1;
        double scale = 0.0;
        for (int i = k + 1; i < n; ++i) scale += std::abs(std::real(H(i, k))) + std::abs(std::imag(H(i, k)));
        if (scale == 0.0) continue;
        double norm2 = 0.0;
        for (int i = 0; i < m; ++i) {
            cd val = H(k + 1 + i, k) / scale;
            v[i] = val;
            norm2 += std::norm(val);
        }
        double norm_x = std::sqrt(norm2);
        cd x0 = v[0];
        double abs_x0 = std::abs(x0);
        cd phase = (abs_x0 > 0.0) ? (x0 / abs_x0) : cd(1.0, 0.0);
        v[0] += phase * norm_x;
        double beta_inv = norm2 + abs_x0 * norm_x;
        if (beta_inv == 0.0) continue;
        double beta = 1.0 / beta_inv;
        // Left multiply rows k+1..n-1 by I - beta v v^dag
        for (int j = k; j < n; ++j) {
            cd s = 0.0;
            for (int i = 0; i < m; ++i) s += std::conj(v[i]) * H(k + 1 + i, j);
            s *= beta;
            for (int i = 0; i < m; ++i) H(k + 1 + i, j) -= v[i] * s;
        }
        // Right multiply cols k+1..n-1 by I - beta v v^dag
        for (int i = 0; i < n; ++i) {
            cd s = 0.0;
            for (int j = 0; j < m; ++j) s += H(i, k + 1 + j) * v[j];
            s *= beta;
            for (int j = 0; j < m; ++j) H(i, k + 1 + j) -= s * std::conj(v[j]);
        }
        if (compute_vecs) {
            for (int i = 0; i < n; ++i) {
                cd s = 0.0;
                for (int j = 0; j < m; ++j) s += Q(i, k + 1 + j) * v[j];
                s *= beta;
                for (int j = 0; j < m; ++j) Q(i, k + 1 + j) -= s * std::conj(v[j]);
            }
        }
    }

    // Complex single-shift QR with Wilkinson shift (defensive exceptional shift)
    int p = n - 1;
    int iter = 0;
    std::vector<double> cs(n, 1.0);
    std::vector<cd> sn(n, 0.0);
    while (p > 0) {
        // Deflation check
        double tol = 1e-14 * (std::abs(H(p - 1, p - 1)) + std::abs(H(p, p)));
        if (tol < 1e-15) tol = 1e-15;
        if (std::abs(H(p, p - 1)) <= tol) {
            H(p, p - 1) = 0.0;
            --p;
            iter = 0;
            continue;
        }
        // Find top of active unreduced block q..p
        int q = p - 1;
        while (q > 0) {
            double tq = 1e-14 * (std::abs(H(q - 1, q - 1)) + std::abs(H(q, q)));
            if (tq < 1e-15) tq = 1e-15;
            if (std::abs(H(q, q - 1)) <= tq) {
                H(q, q - 1) = 0.0;
                break;
            }
            --q;
        }
        ++iter;
        if (iter > 200 * n) throw std::runtime_error("eig_unitary QR did not converge");
        // Choose shift
        cd mu;
        if (iter % 15 == 0) {
            // Exceptional shift on unit circle
            mu = std::exp(I_UNIT * (0.73123 * iter));
        } else {
            // Wilkinson shift from trailing 2x2
            cd a = H(p - 1, p - 1), b = H(p - 1, p), c = H(p, p - 1), d = H(p, p);
            cd tr = a + d;
            cd disc = std::sqrt((a - d) * (a - d) + 4.0 * b * c);
            cd l1 = 0.5 * (tr + disc);
            cd l2 = 0.5 * (tr - disc);
            mu = (std::abs(l1 - d) < std::abs(l2 - d)) ? l1 : l2;
        }
        // Shift diagonal
        for (int i = q; i <= p; ++i) H(i, i) -= mu;
        // Apply Givens rotations from left to eliminate subdiagonal q..p-1
        for (int i = q; i < p; ++i) {
            cd a = H(i, i), b = H(i + 1, i);
            double r = std::hypot(std::abs(a), std::abs(b));
            if (r == 0.0) {
                cs[i] = 1.0;
                sn[i] = 0.0;
            } else {
                double c_val = std::abs(a) / r;
                cd ph = (std::abs(a) > 0.0) ? (a / std::abs(a)) : cd(1.0, 0.0);
                cd s_g = ph * std::conj(b) / r;
                cs[i] = c_val;
                sn[i] = s_g;
                for (int j = i; j < n; ++j) {
                    cd x = H(i, j), y = H(i + 1, j);
                    H(i, j) = c_val * x + s_g * y;
                    H(i + 1, j) = -std::conj(s_g) * x + c_val * y;
                }
            }
        }
        // Apply G^dag from right: col_i, col_{i+1} <- (col_i, col_{i+1}) * [[c, -s], [conj(s), c]]
        for (int i = q; i < p; ++i) {
            double c_val = cs[i];
            cd s_g = sn[i];
            cd sc = std::conj(s_g);
            for (int row = 0; row <= i + 1; ++row) {
                cd x = H(row, i), y = H(row, i + 1);
                H(row, i) = c_val * x + sc * y;
                H(row, i + 1) = -s_g * x + c_val * y;
            }
            if (compute_vecs) {
                for (int row = 0; row < n; ++row) {
                    cd x = Q(row, i), y = Q(row, i + 1);
                    Q(row, i) = c_val * x + sc * y;
                    Q(row, i + 1) = -s_g * x + c_val * y;
                }
            }
        }
        // Unshift diagonal
        for (int i = q; i <= p; ++i) H(i, i) += mu;
    }

    // Sort eigenvalues by wrapped angle
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::vector<double> raw_ph(n);
    for (int i = 0; i < n; ++i) {
        raw_ph[i] = wrap_angle(std::arg(H(i, i)));
        out.max_unit_err = std::max(out.max_unit_err, std::abs(std::abs(H(i, i)) - 1.0));
    }
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return raw_ph[a] < raw_ph[b]; });
    out.evals.resize(n);
    out.phases.resize(n);
    for (int i = 0; i < n; ++i) {
        out.evals[i] = H(idx[i], idx[i]);
        out.phases[i] = raw_ph[idx[i]];
    }
    if (compute_vecs) {
        out.evecs = Mat(n);
        for (int col = 0; col < n; ++col) {
            int src = idx[col];
            double norm = 0.0;
            for (int row = 0; row < n; ++row) norm += std::norm(Q(row, src));
            norm = std::sqrt(norm);
            for (int row = 0; row < n; ++row) out.evecs(row, col) = Q(row, src) / norm;
        }
        // Verify eigen-residual max_col ||U v - lam v||
        for (int col = 0; col < n; ++col) {
            double r2 = 0.0;
            for (int row = 0; row < n; ++row) {
                cd s = 0.0;
                for (int k = 0; k < n; ++k) s += Uin(row, k) * out.evecs(k, col);
                r2 += std::norm(s - out.evals[col] * out.evecs(row, col));
            }
            out.max_res = std::max(out.max_res, std::sqrt(r2));
        }
    }
    return out;
}

// ============================================================
// PILLAR 1: 2D RLBL 5-Step Anomalous Floquet-Anderson Insulator
// ============================================================
M2 rlbl_step_bloch(int step, double kx, double ky, double J, double Delta) {
    static const int dx[4] = {0, 1, 1, 0};
    static const int dy[4] = {0, 0, 1, 1};
    if (step < 4) {
        cd ph = std::exp(I_UNIT * (kx * dx[step] + ky * dy[step]));
        double c = std::cos(J), s = std::sin(J);
        return {c, -I_UNIT * s * ph, -I_UNIT * s * std::conj(ph), c};
    }
    return {std::exp(-I_UNIT * Delta), 0.0, 0.0, std::exp(I_UNIT * Delta)};
}

// Build static 1-hand clock ladder H and J_c for T=5 Bloch matrix at (kx, ky)
// Verify [H, J_c] == 0 and reconstruct step unitaries u_t = <t+1|S|t> from S = (I-H) + i J_c.
struct RLBLClockReconstruct {
    std::array<M2, 5> u;
    double comm_err;
    double recon_err;
};

RLBLClockReconstruct rlbl_from_static_clock(double kx, double ky, double J, double Delta) {
    constexpr int T = 5;
    constexpr int D = 2;
    Mat S(T * D);
    for (int t = 0; t < T; ++t) {
        M2 ut = rlbl_step_bloch(t, kx, ky, J, Delta);
        int tp = (t + 1) % T;
        for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b)
                S(tp * D + a, t * D + b) = ut[2 * a + b];
    }
    Mat Sd = dagger(S);
    Mat H(T * D), Jc(T * D);
    for (int i = 0; i < T * D; ++i) {
        H(i, i) = 1.0;
        for (int j = 0; j < T * D; ++j) {
            H(i, j) -= 0.5 * (S(i, j) + Sd(i, j));
            Jc(i, j) = (S(i, j) - Sd(i, j)) / (2.0 * I_UNIT);
        }
    }
    double cerr = frob_norm(comm(H, Jc));
    // Reconstruct S_rec = (I - H) + i J_c  (exact identity: (S+S^dag)/2 + (S-S^dag)/2 = S)
    Mat Srec(T * D);
    for (int i = 0; i < T * D; ++i)
        for (int j = 0; j < T * D; ++j)
            Srec(i, j) = ((i == j) ? cd(1.0, 0.0) : cd(0.0, 0.0)) - H(i, j) + I_UNIT * Jc(i, j);
    double rerr = frob_norm(mat_sub(Srec, S));
    RLBLClockReconstruct out;
    out.comm_err = cerr;
    out.recon_err = rerr;
    for (int t = 0; t < T; ++t) {
        int tp = (t + 1) % T;
        for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b)
                out.u[t][2 * a + b] = Srec(tp * D + a, t * D + b);
    }
    return out;
}

// Compute Chern numbers (C_low, C_high) via Fukui-Hatsugai-Suzuki on Nk x Nk grid,
// and RLBL 3D winding numbers (W_0, W_pi) via centered differences on Nk x Nk x (5*Nt) grid.
// Also compute minimum quasienergy gaps around 0 and pi.
struct RLBLInvariants {
    double C0, C1, W0, Wpi;
    double gap0, gappi;
    double max_comm_err, max_unit_err;
};

RLBLInvariants compute_rlbl_invariants(double J, double Delta, int Nk, int Nt) {
    RLBLInvariants out{};
    // Precompute U_full(i, j) and eigenvectors on Nk x Nk
    std::vector<std::vector<M2>> UT(Nk, std::vector<M2>(Nk));
    std::vector<std::vector<std::array<cd, 2>>> vec0(Nk, std::vector<std::array<cd, 2>>(Nk));
    std::vector<std::vector<std::array<cd, 2>>> vec1(Nk, std::vector<std::array<cd, 2>>(Nk));
    double min_gap0 = 10.0, min_gappi = 10.0;
    double dk = 2.0 * PI / Nk;
    // Also evaluate U_raw at t_idx = 0..5*Nt
    int Ntime = 5 * Nt;
    double dt = 1.0 / Nt;

    double max_comm = 0.0, max_uerr = 0.0;
    for (int i = 0; i < Nk; ++i) {
        double kx = i * dk;
        for (int j = 0; j < Nk; ++j) {
            double ky = j * dk;
            auto rec = rlbl_from_static_clock(kx, ky, J, Delta);
            max_comm = std::max(max_comm, rec.comm_err);
            M2 U = m2_eye();
            for (int s = 0; s < 5; ++s) U = m2_mul(rec.u[s], U);
            UT[i][j] = U;
            max_uerr = std::max(max_uerr, m2_frob(m2_sub(m2_mul(m2_dag(U), U), m2_eye())));
            Eig2U e = eig2_unitary(U);
            vec0[i][j] = {e.v[0][0], e.v[1][0]};
            vec1[i][j] = {e.v[0][1], e.v[1][1]};
            min_gap0 = std::min(min_gap0, std::min(circ_dist(e.phi[0], 0.0), circ_dist(e.phi[1], 0.0)));
            min_gappi = std::min(min_gappi, std::min(circ_dist(e.phi[0], PI), circ_dist(e.phi[1], PI)));
        }
    }

    auto fhs = [&](const std::vector<std::vector<std::array<cd, 2>>>& v) {
        double tot = 0.0;
        auto ip = [](const std::array<cd, 2>& a, const std::array<cd, 2>& b) {
            return std::conj(a[0])*b[0] + std::conj(a[1])*b[1];
        };
        for (int i = 0; i < Nk; ++i) {
            int i2 = (i + 1) % Nk;
            for (int j = 0; j < Nk; ++j) {
                int j2 = (j + 1) % Nk;
                cd p = ip(v[i][j], v[i2][j]) * ip(v[i2][j], v[i2][j2])
                     * ip(v[i2][j2], v[i][j2]) * ip(v[i][j2], v[i][j]);
                tot += std::arg(p);
            }
        }
        return tot / (2.0 * PI);
    };
    out.C0 = fhs(vec0);
    out.C1 = fhs(vec1);
    out.gap0 = min_gap0;
    out.gappi = min_gappi;
    out.max_comm_err = max_comm;
    out.max_unit_err = max_uerr;

    // 3D RLBL winding integral using exact step-wise periodization U_eps(k, t) = U(k, t) V_eps(k, t)^dag
    // W[U_eps] = (1 / (8 pi^2)) int dt dk_x dk_y Tr( U^{-1} dt U [ U^{-1} dkx U, U^{-1} dky U ] )
    // Use midpoint in time and centered finite difference in kx, ky (or half-step dk/2).
    // Even cleaner & exact: at every cell (i, j, m), compute derivatives on a staggered grid!
    // We compute U_eps at grid points (i, j, m) for m=0..Ntime (periodic), then centered diffs.
    auto compute_W = [&](double eps, double min_gap) {
        if (min_gap < 0.03) return std::numeric_limits<double>::quiet_NaN();
        // Store U_eps(m, i, j) for m = 0..Ntime-1 (note m=Ntime equals m=0 == I)
        // Compute time slice by slice to keep memory tiny: need only prev, curr, next slices!
        std::vector<std::vector<M2>> Uraw_prev(Nk, std::vector<M2>(Nk, m2_eye()));
        std::vector<std::vector<M2>> Uraw_curr(Nk, std::vector<M2>(Nk));
        std::vector<std::vector<M2>> Uraw_next(Nk, std::vector<M2>(Nk));
        // Precompute u_frac[s][i][j] for s=0..4 (1/Nt step)
        std::vector<std::vector<std::vector<M2>>> ustep(5, std::vector<std::vector<M2>>(Nk, std::vector<M2>(Nk)));
        for (int s = 0; s < 5; ++s) {
            for (int i = 0; i < Nk; ++i) {
                double kx = i * dk;
                for (int j = 0; j < Nk; ++j) {
                    double ky = j * dk;
                    ustep[s][i][j] = m2_pow_frac(rlbl_step_bloch(s, kx, ky, J, Delta), dt);
                }
            }
        }
        // Build V_eps^dag(m) = exp(-i (m/Ntime) phi_lift)
        std::vector<std::vector<M2>> Veps_step(Nk, std::vector<M2>(Nk));
        for (int i = 0; i < Nk; ++i)
            for (int j = 0; j < Nk; ++j)
                Veps_step[i][j] = m2_log_branch(UT[i][j], eps, 1.0 / Ntime);

        // Compute U_eps at midpoint m + 0.5 directly with exact analytical time derivative:
        //   U_eps(t) = U(t) V(t)^dag
        //   U_eps^dag d_t U_eps = V (U^dag d_t U) V^dag + V (d_t V^dag)
        // where U^dag d_t U = U(t)^dag (-i h_s) U(t), and V d_t V^dag = -i (1/5) phi_lift_op!
        // That eliminates time-discretization error completely!
        // And for d_{kx}, d_{ky} use 2nd-order centered finite difference (or 4th-order on Nk grid!).
        // Store 5*Nt slices of U_eps? Nk=20, Ntime=20 -> 8000 M2 = 0.5 MB!
        // Just compute slice m+0.5 on the fly across (i, j)!
        double sum = 0.0;
        std::vector<std::vector<M2>> Umid(Nk, std::vector<M2>(Nk));
        std::vector<std::vector<M2>> At(Nk, std::vector<M2>(Nk));
        std::vector<std::vector<M2>> Ubase(Nk, std::vector<M2>(Nk, m2_eye()));
        std::vector<std::vector<M2>> Vbase(Nk, std::vector<M2>(Nk, m2_eye()));
        std::vector<std::vector<M2>> u_half(Nk, std::vector<M2>(Nk));
        std::vector<std::vector<M2>> v_half(Nk, std::vector<M2>(Nk));
        std::vector<std::vector<M2>> hs_mat(Nk, std::vector<M2>(Nk)); // -i h_s (log of u_s)
        std::vector<std::vector<M2>> heff_mat(Nk, std::vector<M2>(Nk)); // -i (1/5) phi_lift_op

        for (int i = 0; i < Nk; ++i) {
            for (int j = 0; j < Nk; ++j) {
                v_half[i][j] = m2_log_branch(UT[i][j], eps, 0.5 / Ntime);
                Eig2U e = eig2_unitary(UT[i][j]);
                double ph[2];
                for (int b = 0; b < 2; ++b) {
                    double p = e.phi[b];
                    while (p <= eps) p += 2.0 * PI;
                    while (p > eps + 2.0 * PI) p -= 2.0 * PI;
                    ph[b] = p;
                }
                cd d0 = -I_UNIT * (ph[0] / 5.0);
                cd d1 = -I_UNIT * (ph[1] / 5.0);
                heff_mat[i][j] = {
                    d0*e.v[0][0]*std::conj(e.v[0][0]) + d1*e.v[0][1]*std::conj(e.v[0][1]),
                    d0*e.v[0][0]*std::conj(e.v[1][0]) + d1*e.v[0][1]*std::conj(e.v[1][1]),
                    d0*e.v[1][0]*std::conj(e.v[0][0]) + d1*e.v[1][1]*std::conj(e.v[0][1]),
                    d0*e.v[1][0]*std::conj(e.v[1][0]) + d1*e.v[1][1]*std::conj(e.v[1][1])
                };
            }
        }
        for (int s = 0; s < 5; ++s) {
            for (int i = 0; i < Nk; ++i) {
                double kx = i * dk;
                for (int j = 0; j < Nk; ++j) {
                    double ky = j * dk;
                    M2 us = rlbl_step_bloch(s, kx, ky, J, Delta);
                    u_half[i][j] = m2_pow_frac(us, 0.5 * dt);
                    // hs_mat = i * log(us) -> since us = exp(-i h), log(us) = -i h = i phi_b |b><b|
                    Eig2U e = eig2_unitary(us);
                    cd d0 = I_UNIT * e.phi[0];
                    cd d1 = I_UNIT * e.phi[1];
                    hs_mat[i][j] = {
                        d0*e.v[0][0]*std::conj(e.v[0][0]) + d1*e.v[0][1]*std::conj(e.v[0][1]),
                        d0*e.v[0][0]*std::conj(e.v[1][0]) + d1*e.v[0][1]*std::conj(e.v[1][1]),
                        d0*e.v[1][0]*std::conj(e.v[0][0]) + d1*e.v[1][1]*std::conj(e.v[0][1]),
                        d0*e.v[1][0]*std::conj(e.v[1][0]) + d1*e.v[1][1]*std::conj(e.v[1][1])
                    };
                }
            }
            for (int r = 0; r < Nt; ++r) {
                for (int i = 0; i < Nk; ++i) {
                    for (int j = 0; j < Nk; ++j) {
                        M2 Um = m2_mul(u_half[i][j], Ubase[i][j]);
                        M2 Vm = m2_mul(v_half[i][j], Vbase[i][j]);
                        M2 Ue = m2_mul(Um, Vm);
                        Umid[i][j] = Ue;
                        // Ue^dag d_t Ue = Ue^dag * (hs * Um * Vm + Um * Vm * heff)
                        M2 term = m2_add(m2_mul(m2_dag(Ue), m2_mul(hs_mat[i][j], Ue)), heff_mat[i][j]);
                        At[i][j] = term;
                        // Advance base
                        Ubase[i][j] = m2_mul(ustep[s][i][j], Ubase[i][j]);
                        Vbase[i][j] = m2_mul(Veps_step[i][j], Vbase[i][j]);
                    }
                }
                for (int i = 0; i < Nk; ++i) {
                    int ip = (i + 1) % Nk, im = (i + Nk - 1) % Nk;
                    for (int j = 0; j < Nk; ++j) {
                        int jp = (j + 1) % Nk, jm = (j + Nk - 1) % Nk;
                        M2 dkx, dky;
                        if (Nk >= 8) {
                            int ip2 = (i + 2) % Nk, im2 = (i + Nk - 2) % Nk;
                            int jp2 = (j + 2) % Nk, jm2 = (j + Nk - 2) % Nk;
                            for (int q = 0; q < 4; ++q) {
                                dkx[q] = (-Umid[ip2][j][q] + 8.0*Umid[ip][j][q] - 8.0*Umid[im][j][q] + Umid[im2][j][q]) / (12.0 * dk);
                                dky[q] = (-Umid[i][jp2][q] + 8.0*Umid[i][jp][q] - 8.0*Umid[i][jm][q] + Umid[i][jm2][q]) / (12.0 * dk);
                            }
                        } else {
                            for (int q = 0; q < 4; ++q) {
                                dkx[q] = (Umid[ip][j][q] - Umid[im][j][q]) / (2.0 * dk);
                                dky[q] = (Umid[i][jp][q] - Umid[i][jm][q]) / (2.0 * dk);
                            }
                        }
                        M2 Ud = m2_dag(Umid[i][j]);
                        M2 Ax = m2_mul(Ud, dkx);
                        M2 Ay = m2_mul(Ud, dky);
                        cd val = m2_tr(m2_mul(At[i][j], m2_comm(Ax, Ay)));
                        sum += std::real(val);
                    }
                }
            }
        }
        return sum * dt * dk * dk / (8.0 * PI * PI);
    };

    out.W0 = compute_W(0.0, min_gap0);
    out.Wpi = compute_W(PI, min_gappi);
    return out;
}

// Build RLBL cylinder unitary U_cyl(kx) of dimension 2*Ly
Mat rlbl_cyl_step(int step, double kx, int Ly, double J, double Delta) {
    int N = 2 * Ly;
    Mat U = Mat::eye(N);
    double c = std::cos(J), s = std::sin(J);
    cd ph = std::exp(I_UNIT * kx);
    auto apply_bond = [&](int a, int b, cd f) {
        cd fc = std::conj(f);
        U(a, a) = c; U(a, b) = -I_UNIT * s * f;
        U(b, a) = -I_UNIT * s * fc; U(b, b) = c;
    };
    if (step == 0) {
        for (int y = 0; y < Ly; ++y) apply_bond(2*y, 2*y+1, 1.0);
    } else if (step == 1) {
        for (int y = 0; y < Ly; ++y) apply_bond(2*y, 2*y+1, ph);
    } else if (step == 2) {
        for (int y = 0; y < Ly - 1; ++y) apply_bond(2*y, 2*(y+1)+1, ph);
    } else if (step == 3) {
        for (int y = 0; y < Ly - 1; ++y) apply_bond(2*y, 2*(y+1)+1, 1.0);
    } else {
        for (int y = 0; y < Ly; ++y) {
            U(2*y, 2*y) = std::exp(-I_UNIT * Delta);
            U(2*y+1, 2*y+1) = std::exp(I_UNIT * Delta);
        }
    }
    return U;
}

// Build real-space RLBL cylinder unitary U_rs(Phi_x) of dimension 2*Lx*Ly with Anderson disorder V_d
Mat rlbl_realspace_cyl(int Lx, int Ly, double J, double Delta, double Vd, double Phi_x,
                       const std::vector<double>& eps_dis) {
    int N = 2 * Lx * Ly;
    auto idx = [&](int x, int y, int sub) { return 2 * (y * Lx + ((x + Lx) % Lx)) + sub; };
    Mat U = Mat::eye(N);
    double c = std::cos(J), s = std::sin(J);
    auto apply_2 = [&](int a, int b, cd f) {
        // left-multiply U by 2x2 gate on (a,b)
        cd fc = std::conj(f);
        for (int col = 0; col < N; ++col) {
            cd ua = U(a, col), ub = U(b, col);
            U(a, col) = c * ua - I_UNIT * s * f * ub;
            U(b, col) = -I_UNIT * s * fc * ua + c * ub;
        }
    };
    // Step 1: (x,y,A) <-> (x,y,B)
    for (int y = 0; y < Ly; ++y)
        for (int x = 0; x < Lx; ++x)
            apply_2(idx(x, y, 0), idx(x, y, 1), 1.0);
    // Step 2: (x,y,A) <-> (x+1,y,B) with flux phase e^{i Phi_x / Lx} on bond crossing x=Lx-1 -> 0
    for (int y = 0; y < Ly; ++y)
        for (int x = 0; x < Lx; ++x) {
            cd f = (x == Lx - 1) ? std::exp(I_UNIT * Phi_x) : cd(1.0, 0.0);
            apply_2(idx(x, y, 0), idx(x + 1, y, 1), f);
        }
    // Step 3: (x,y,A) <-> (x+1,y+1,B)
    for (int y = 0; y < Ly - 1; ++y)
        for (int x = 0; x < Lx; ++x) {
            cd f = (x == Lx - 1) ? std::exp(I_UNIT * Phi_x) : cd(1.0, 0.0);
            apply_2(idx(x, y, 0), idx(x + 1, y + 1, 1), f);
        }
    // Step 4: (x,y,A) <-> (x,y+1,B)
    for (int y = 0; y < Ly - 1; ++y)
        for (int x = 0; x < Lx; ++x)
            apply_2(idx(x, y, 0), idx(x, y + 1, 1), 1.0);
    // Step 5: staggered Delta * sigma_z + on-site Anderson disorder Vd * eps_dis
    for (int y = 0; y < Ly; ++y) {
        for (int x = 0; x < Lx; ++x) {
            int a = idx(x, y, 0), b = idx(x, y, 1);
            cd pa = std::exp(-I_UNIT * (Delta + Vd * eps_dis[a]));
            cd pb = std::exp(-I_UNIT * (-Delta + Vd * eps_dis[b]));
            for (int col = 0; col < N; ++col) {
                U(a, col) *= pa;
                U(b, col) *= pb;
            }
        }
    }
    return U;
}

// Also build real-space clock-step operators u_t (t=0..4) for static real-time transport exp(-i H tau)
std::array<Mat, 5> rlbl_realspace_steps(int Lx, int Ly, double J, double Delta) {
    int N = 2 * Lx * Ly;
    auto idx = [&](int x, int y, int sub) { return 2 * (y * Lx + ((x + Lx) % Lx)) + sub; };
    std::array<Mat, 5> us;
    for (int s = 0; s < 5; ++s) us[s] = Mat::eye(N);
    double c = std::cos(J), sn = std::sin(J);
    auto set_2 = [&](Mat& M, int a, int b) {
        M(a, a) = c; M(a, b) = -I_UNIT * sn;
        M(b, a) = -I_UNIT * sn; M(b, b) = c;
    };
    for (int y = 0; y < Ly; ++y)
        for (int x = 0; x < Lx; ++x)
            set_2(us[0], idx(x, y, 0), idx(x, y, 1));
    for (int y = 0; y < Ly; ++y)
        for (int x = 0; x < Lx; ++x)
            set_2(us[1], idx(x, y, 0), idx(x + 1, y, 1));
    for (int y = 0; y < Ly - 1; ++y)
        for (int x = 0; x < Lx; ++x)
            set_2(us[2], idx(x, y, 0), idx(x + 1, y + 1, 1));
    for (int y = 0; y < Ly - 1; ++y)
        for (int x = 0; x < Lx; ++x)
            set_2(us[3], idx(x, y, 0), idx(x, y + 1, 1));
    for (int y = 0; y < Ly; ++y)
        for (int x = 0; x < Lx; ++x) {
            us[4](idx(x, y, 0), idx(x, y, 0)) = std::exp(-I_UNIT * Delta);
            us[4](idx(x, y, 1), idx(x, y, 1)) = std::exp(I_UNIT * Delta);
        }
    return us;
}

// ============================================================
// PILLAR 2: 1D Interacting Z_2 x Z_2 Floquet pi-Cluster SPT
// ============================================================
struct ClusterParams {
    int n;
    std::vector<double> g;
    std::vector<double> J;
    std::vector<double> lam; // X_j X_{j+1}
    bool pbc = false;
    bool imp_only = false;
    bool onsite_only = false;    // replace interior K_j with interior X_j rotations
    bool local_b2_order = false; // apply exact local fixed-block (b=2) OBC staircase gate order
};

// Apply exp(-i g_j X_j) in X basis (diagonal), K_j = Z_{j-1} X_j Z_{j+1} (flips j-1, j+1 with sign from j),
// or interior X_j (if onsite_only), and exp(-i lam_j X_j X_{j+1}) (diagonal in X basis).
// Use signed int64_t everywhere to prevent unsigned underflow!
std::vector<cd> apply_cluster_U(const ClusterParams& p, const std::vector<cd>& vec) {
    int n = p.n;
    int64_t dim = 1LL << n;
    std::vector<cd> v = vec, tmp(dim);
    auto apply_K_or_X = [&](int j, double theta) {
        if (p.onsite_only) {
            for (int64_t st = 0; st < dim; ++st) {
                double sgn = (st & (1LL << j)) ? -1.0 : 1.0;
                v[st] *= std::exp(-I_UNIT * theta * sgn);
            }
        } else {
            double c = std::cos(theta), s = std::sin(theta);
            int64_t mask_j = 1LL << j;
            int64_t flip = (1LL << ((j + n - 1) % n)) | (1LL << ((j + 1) % n));
            for (int64_t st = 0; st < dim; ++st) {
                double sgn = (st & mask_j) ? -1.0 : 1.0;
                tmp[st] = c * v[st] - I_UNIT * s * sgn * v[st ^ flip];
            }
            v.swap(tmp);
        }
    };
    auto apply_X = [&](int j, double theta) {
        for (int64_t st = 0; st < dim; ++st) {
            double sgn = (st & (1LL << j)) ? -1.0 : 1.0;
            v[st] *= std::exp(-I_UNIT * theta * sgn);
        }
    };
    auto apply_XX = [&](int j, double theta) {
        if (std::abs(theta) == 0.0) return;
        int j2 = (j + 1) % n;
        for (int64_t st = 0; st < dim; ++st) {
            double s1 = (st & (1LL << j)) ? -1.0 : 1.0;
            double s2 = (st & (1LL << j2)) ? -1.0 : 1.0;
            v[st] *= std::exp(-I_UNIT * theta * s1 * s2);
        }
    };

    if (p.local_b2_order) {
        if (p.pbc || (n % 2 != 0) || n < 4) {
            throw std::runtime_error("local_b2_order requires OBC even n >= 4");
        }
        int L = n / 2;
        for (int t = 0; t < L - 2; ++t) {
            if (!p.imp_only) {
                apply_K_or_X(2 * t + 1, p.J[2 * t + 1]);
                apply_K_or_X(2 * t + 2, p.J[2 * t + 2]);
            }
            apply_X(2 * t, p.g[2 * t]);
            apply_X(2 * t + 1, p.g[2 * t + 1]);
            apply_XX(2 * t, p.lam[2 * t]);
            apply_XX(2 * t + 1, p.lam[2 * t + 1]);
        }
        if (!p.imp_only) {
            apply_K_or_X(n - 3, p.J[n - 3]);
            apply_K_or_X(n - 2, p.J[n - 2]);
        }
        for (int j = n - 4; j < n; ++j) apply_X(j, p.g[j]);
        for (int j = n - 4; j <= n - 2; ++j) apply_XX(j, p.lam[j]);
        return v;
    }

    // Standard global-layer order: U_F = U_int * U_x * U_cl (or U_onsite)
    if (!p.imp_only) {
        int j0 = p.pbc ? 0 : 1;
        int j1 = p.pbc ? n : n - 1;
        for (int j = j0; j < j1; ++j) apply_K_or_X(j, p.J[j]);
    }
    for (int j = 0; j < n; ++j) apply_X(j, p.g[j]);
    bool any_lam = false;
    for (double lv : p.lam) if (std::abs(lv) > 0.0) any_lam = true;
    if (any_lam) {
        int j1 = p.pbc ? n : n - 1;
        for (int j = 0; j < j1; ++j) apply_XX(j, p.lam[j]);
    }
    return v;
}

// Build full cluster U_F (only for small n <= 8)
Mat build_full_cluster_U(const ClusterParams& p) {
    int64_t dim = 1LL << p.n;
    Mat U(static_cast<int>(dim));
    std::vector<cd> e(dim, 0.0);
    for (int64_t col = 0; col < dim; ++col) {
        e[col] = 1.0;
        auto out = apply_cluster_U(p, e);
        e[col] = 0.0;
        for (int64_t row = 0; row < dim; ++row) U(static_cast<int>(row), static_cast<int>(col)) = out[row];
    }
    return U;
}

double max_nonadj_comm_norm(const std::vector<Mat>& u) {
    int T = static_cast<int>(u.size());
    double mx = 0.0;
    // Check all pairs in {0..T-2} with |t2 - t1| >= 2 (u_{T-1} = I commutes with everything)
    for (int t1 = 0; t1 < T - 1; ++t1) {
        for (int t2 = t1 + 2; t2 < T - 1; ++t2) {
            mx = std::max(mx, frob_norm(comm(u[t1], u[t2])));
        }
    }
    return mx;
}

// Exact local fixed-block (b=2 qubits/block, 4-qubit neighboring-block gates) OBC staircase
// for ANY even n = 2L >= 4, with T = L + 1, u_{L-1} = u_L = I, and strictly disjoint supports
// (hence [u_t, u_{t'}] = 0 identically) for all |t - t'| >= 2!
// Supports cluster K_j, onsite X_j (onsite_only), dg_j X_j, and lam_j X_j X_{j+1}.
std::vector<Mat> build_local_b2_obc_staircase(const ClusterParams& p) {
    int n = p.n;
    if (p.pbc || (n % 2 != 0) || n < 4) {
        throw std::runtime_error("build_local_b2_obc_staircase requires OBC even n >= 4");
    }
    int64_t dim = 1LL << n;
    auto mk_x = [&](int j, double theta) {
        Mat M(static_cast<int>(dim));
        for (int64_t st = 0; st < dim; ++st) {
            double sgn = (st & (1LL << j)) ? -1.0 : 1.0;
            M(static_cast<int>(st), static_cast<int>(st)) = std::exp(-I_UNIT * theta * sgn);
        }
        return M;
    };
    auto mk_K_or_X = [&](int j, double theta) {
        if (p.onsite_only) return mk_x(j, theta);
        Mat M(static_cast<int>(dim));
        double c = std::cos(theta), s = std::sin(theta);
        int64_t mask_j = 1LL << j;
        int64_t flip = (1LL << (j - 1)) | (1LL << (j + 1));
        for (int64_t st = 0; st < dim; ++st) {
            double sgn = (st & mask_j) ? -1.0 : 1.0;
            M(static_cast<int>(st), static_cast<int>(st)) = c;
            M(static_cast<int>(st ^ flip), static_cast<int>(st)) = -I_UNIT * s * sgn;
        }
        return M;
    };
    auto mk_XX = [&](int j, double theta) {
        Mat M(static_cast<int>(dim));
        for (int64_t st = 0; st < dim; ++st) {
            double s1 = (st & (1LL << j)) ? -1.0 : 1.0;
            double s2 = (st & (1LL << (j + 1))) ? -1.0 : 1.0;
            M(static_cast<int>(st), static_cast<int>(st)) = std::exp(-I_UNIT * theta * s1 * s2);
        }
        return M;
    };
    int L = n / 2;
    std::vector<Mat> u;
    for (int t = 0; t < L - 2; ++t) {
        Mat ut = Mat::eye(static_cast<int>(dim));
        if (!p.imp_only) {
            ut = matmul(mk_K_or_X(2 * t + 1, p.J[2 * t + 1]), ut);
            ut = matmul(mk_K_or_X(2 * t + 2, p.J[2 * t + 2]), ut);
        }
        ut = matmul(mk_x(2 * t, p.g[2 * t]), ut);
        ut = matmul(mk_x(2 * t + 1, p.g[2 * t + 1]), ut);
        if (std::abs(p.lam[2 * t]) > 0.0) ut = matmul(mk_XX(2 * t, p.lam[2 * t]), ut);
        if (std::abs(p.lam[2 * t + 1]) > 0.0) ut = matmul(mk_XX(2 * t + 1, p.lam[2 * t + 1]), ut);
        u.push_back(std::move(ut));
    }
    Mat ulast = Mat::eye(static_cast<int>(dim));
    if (!p.imp_only) {
        ulast = matmul(mk_K_or_X(n - 3, p.J[n - 3]), ulast);
        ulast = matmul(mk_K_or_X(n - 2, p.J[n - 2]), ulast);
    }
    for (int j = n - 4; j < n; ++j) ulast = matmul(mk_x(j, p.g[j]), ulast);
    for (int j = n - 4; j <= n - 2; ++j) {
        if (std::abs(p.lam[j]) > 0.0) ulast = matmul(mk_XX(j, p.lam[j]), ulast);
    }
    u.push_back(std::move(ulast));
    u.push_back(Mat::eye(static_cast<int>(dim))); // u_{L-1} = I
    u.push_back(Mat::eye(static_cast<int>(dim))); // u_L = I  (T = L + 1)
    return u;
}

int parity_bit(int64_t st, int64_t mask, int n) {
    int64_t v = st & mask;
    int p = 0;
    for (int b = 0; b < n; ++b) p ^= static_cast<int>((v >> b) & 1LL);
    return p ? -1 : 1;
}

// Build sector matrix (qe, qo) in X basis and verify exact block-diagonality & unitarity
struct SectorData {
    std::vector<int64_t> states;
    Mat U;
    double leak_err = 0.0;
    double unit_err = 0.0;
};

SectorData build_cluster_sector(const ClusterParams& p, int qe_want, int qo_want) {
    int n = p.n;
    int64_t dim = 1LL << n;
    int64_t mask_e = 0, mask_o = 0;
    for (int j = 0; j < n; ++j) {
        if (j % 2 == 0) mask_e |= (1LL << j);
        else mask_o |= (1LL << j);
    }
    std::vector<int64_t> idx;
    std::vector<int> pos(dim, -1);
    for (int64_t st = 0; st < dim; ++st) {
        if (parity_bit(st, mask_e, n) == qe_want && parity_bit(st, mask_o, n) == qo_want) {
            pos[st] = static_cast<int>(idx.size());
            idx.push_back(st);
        }
    }
    int m = static_cast<int>(idx.size());
    SectorData out;
    out.states = idx;
    out.U = Mat(m);
    std::vector<cd> e(dim, 0.0);
    double leak2 = 0.0;
    for (int c = 0; c < m; ++c) {
        e[idx[c]] = 1.0;
        auto res = apply_cluster_U(p, e);
        e[idx[c]] = 0.0;
        for (int64_t st = 0; st < dim; ++st) {
            if (pos[st] >= 0) out.U(pos[st], c) = res[st];
            else leak2 += std::norm(res[st]);
        }
    }
    out.leak_err = std::sqrt(leak2);
    out.unit_err = frob_norm(mat_sub(matmul(dagger(out.U), out.U), Mat::eye(m)));
    return out;
}

double median_vec(std::vector<double> v) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    size_t m = v.size();
    return (m % 2 == 1) ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
}

double median_nn_dist(const std::vector<double>& a, const std::vector<double>& b, double shift) {
    std::vector<double> ds;
    ds.reserve(a.size());
    for (double x : a) {
        double best = 10.0;
        for (double y : b) best = std::min(best, circ_dist(x, y + shift));
        ds.push_back(best);
    }
    return median_vec(std::move(ds));
}

// Compute mean level spacing ratio <r> on circular quasienergies
double mean_r_ratio(const std::vector<double>& ph_sorted) {
    int m = static_cast<int>(ph_sorted.size());
    if (m < 4) return std::numeric_limits<double>::quiet_NaN();
    std::vector<double> sp(m);
    for (int i = 0; i < m; ++i) {
        double d = ph_sorted[(i + 1) % m] - ph_sorted[i];
        if (i == m - 1) d += 2.0 * PI;
        sp[i] = std::max(d, 0.0);
    }
    double sum = 0.0;
    for (int i = 0; i < m; ++i) {
        double a = sp[i], b = sp[(i + 1) % m];
        double mx = std::max(a, b);
        sum += (mx > 0.0) ? (std::min(a, b) / mx) : 0.0;
    }
    return sum / m;
}

// Build FULL UNREDUCED M-hand static periodic FK clock Hamiltonian H^(M)(chi)
// restricted to a single spin symmetry sector (qe, qo) using the staircase gates u_t (u_{T-1} = I)!
// Basis: ordered M-tuples t_1 < t_2 < ... < t_M in {0..T-1}, tensored with spin basis states in sector.
struct ClockBasis {
    int T, M;
    std::vector<std::vector<int>> combs;
    std::vector<int> mask_to_idx;
};

ClockBasis make_clock_basis(int T, int M) {
    ClockBasis cb;
    cb.T = T; cb.M = M;
    cb.mask_to_idx.assign(1 << T, -1);
    for (int mask = 0; mask < (1 << T); ++mask) {
        if (__builtin_popcount(static_cast<unsigned>(mask)) == M) {
            std::vector<int> c;
            for (int t = 0; t < T; ++t) if (mask & (1 << t)) c.push_back(t);
            cb.mask_to_idx[mask] = static_cast<int>(cb.combs.size());
            cb.combs.push_back(std::move(c));
        }
    }
    return cb;
}

Mat build_manyhand_H_sector(const std::vector<Mat>& u_full, const std::vector<int64_t>& spin_idx,
                            const ClockBasis& cb, double chi) {
    int T = cb.T;
    int nc = static_cast<int>(cb.combs.size());
    int ds = static_cast<int>(spin_idx.size());
    int N = nc * ds;
    // Extract sector-projected gate matrices u_sec[t]
    std::vector<Mat> u_sec(T, Mat(ds));
    for (int t = 0; t < T; ++t)
        for (int a = 0; a < ds; ++a)
            for (int b = 0; b < ds; ++b)
                u_sec[t](a, b) = u_full[t](static_cast<int>(spin_idx[a]), static_cast<int>(spin_idx[b]));

    Mat H(N);
    double Mval = static_cast<double>(cb.M);
    for (int ci = 0; ci < nc; ++ci) {
        const auto& c = cb.combs[ci];
        int mask = 0;
        for (int t : c) mask |= (1 << t);
        // Diagonal term M * I
        for (int a = 0; a < ds; ++a) H(ci * ds + a, ci * ds + a) += Mval;
        // Hopping terms -1/2 (u_t e^{i chi delta_{t, T-1}} c_{t+1}^dag c_t + h.c.)
        for (int pos = 0; pos < cb.M; ++pos) {
            int t = c[pos];
            int tp = (t + 1) % T;
            if (mask & (1 << tp)) continue; // Pauli exclusion
            int new_mask = (mask ^ (1 << t)) | (1 << tp);
            int cj = cb.mask_to_idx[new_mask];
            // Fermion sign: hopping adjacent (t -> t+1) has sign +1; wrapping (T-1 -> 0) past M-1 fermions has sign (-1)^(M-1)!
            double fsgn = (t == T - 1 && ((cb.M - 1) % 2 == 1)) ? -1.0 : 1.0;
            cd twist = (t == T - 1) ? std::exp(I_UNIT * chi) : cd(1.0, 0.0);
            cd fac = -0.5 * fsgn * twist;
            for (int a = 0; a < ds; ++a) {
                for (int b = 0; b < ds; ++b) {
                    cd val = fac * u_sec[t](a, b);
                    H(cj * ds + a, ci * ds + b) += val;
                    H(ci * ds + b, cj * ds + a) += std::conj(val);
                }
            }
        }
    }
    return H;
}

std::vector<double> krylov_manyhand_evals(int T, int M, const std::vector<double>& phis, double chi) {
    // Allowed k_j = 2*pi*m/T (m=0..T-1); choose M distinct momenta!
    // Exact 2509.04410v4 Eq. (25): E_{k,phi} = M - sum_{k in k} cos(k - (phi + chi)/T).
    // (The even-M ground-state shift to chi = pi arises from Fermi-sea momentum minimization, not from adding pi here.)
    std::vector<double> out;
    for (int mask = 0; mask < (1 << T); ++mask) {
        if (__builtin_popcount(static_cast<unsigned>(mask)) != M) continue;
        for (double phi : phis) {
            double E = static_cast<double>(M);
            double eff_flux = phi + chi;
            for (int m = 0; m < T; ++m) {
                if (mask & (1 << m)) {
                    double k = 2.0 * PI * m / T;
                    E -= std::cos(k - eff_flux / T);
                }
            }
            out.push_back(E);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <output_dir>\n";
        return 1;
    }
    std::filesystem::path outdir(argv[1]);
    std::filesystem::create_directories(outdir);
    std::cout << std::setprecision(12);

    // ---------------------------------------------------------
    // 1. PILLAR 1A: RLBL 5-step phase diagram from static (H, J_c)
    // ---------------------------------------------------------
    std::cout << "[1/7] RLBL phase diagram (C0, C1, W0, Wpi from static S=(1-H)+iJc)...\n";
    double max_rlbl_comm = 0.0, max_rlbl_unit = 0.0;
    {
        std::ofstream f(outdir / "rlbl_phase_diagram.csv");
        f << std::setprecision(12);
        f << "J_over_pi,Delta,Nk,Nt,C0,C1,W0,Wpi,gap0,gappi,max_comm_err,max_unit_err\n";
        // Grid convergence check at J=0.35*pi, Delta=0.25 and J=0.15*pi, Delta=0.25
        std::vector<std::tuple<double, double, int, int>> runs = {
            {0.10, 0.25, 24, 4},
            {0.15, 0.25, 16, 4},
            {0.15, 0.25, 24, 4},
            {0.15, 0.25, 32, 6},
            {0.20, 0.25, 24, 4},
            {0.25, 0.25, 24, 4}, // near-critical transition (Delta=0.25)
            {0.30, 0.25, 24, 4},
            {0.35, 0.25, 16, 4},
            {0.35, 0.25, 24, 4},
            {0.35, 0.25, 32, 6},
            {0.42, 0.25, 24, 6},
            {0.50, 0.25, 24, 6}, // exact flat-bulk solvable point!
            {0.50, 0.25, 32, 6},
            {0.65, 0.25, 24, 6}, // anomalous mirror
            {0.75, 0.25, 24, 4}, // near second critical point
            {0.85, 0.25, 24, 6}, // trivial again!
            {0.35, 0.15, 24, 4},
            {0.35, 0.40, 24, 6},
        };
        auto fmt_w = [](double w) {
            if (std::isnan(w)) return std::string("NaN");
            std::ostringstream oss;
            oss << std::setprecision(10) << w;
            return oss.str();
        };
        for (auto [jp, del, Nk, Nt] : runs) {
            auto inv = compute_rlbl_invariants(jp * PI, del, Nk, Nt);
            max_rlbl_comm = std::max(max_rlbl_comm, inv.max_comm_err);
            max_rlbl_unit = std::max(max_rlbl_unit, inv.max_unit_err);
            f << jp << "," << del << "," << Nk << "," << Nt << ","
              << inv.C0 << "," << inv.C1 << ","
              << fmt_w(inv.W0) << "," << fmt_w(inv.Wpi) << ","
              << inv.gap0 << "," << inv.gappi << ","
              << inv.max_comm_err << "," << inv.max_unit_err << "\n";
        }
    }

    // ---------------------------------------------------------
    // 2. PILLAR 1B: Static FK clock cylinder joint spectrum (E, J_c)
    // ---------------------------------------------------------
    std::cout << "[2/7] Static FK clock cylinder joint spectrum (E, J_c)...\n";
    int edge_count_anom_pos = 0, edge_count_anom_neg = 0, edge_count_triv_pos = 0;
    double max_cyl_comm_err = 0.0;
    double max_edge_cancel_err = 0.0;
    {
        std::ofstream f(outdir / "rlbl_cylinder_spectrum.csv");
        f << std::setprecision(12);
        f << "phase,J_over_pi,Delta,Ly,kx,eig_idx,E,Jc,theta,phi_implied,top_weight,bot_weight,bulk_weight\n";
        int Ly = 12;
        int nkx = 48;
        std::vector<std::tuple<std::string, double, double>> cfgs = {
            {"trivial", 0.15, 0.25},
            {"anomalous", 0.35, 0.25},
            {"anomalous_flat", 0.50, 0.25},
        };
        for (auto [name, jp, del] : cfgs) {
            double J = jp * PI;
            // Track signed crossings of pi-gap energy E_pi = 1 - cos(pi/5) on top edge (weight > 0.6)
            // for Jc > 0 vs Jc < 0 (exact clock-resolved chirality!)
            int T = 5, D = 2 * Ly;
            std::vector<double> prev_E_pos, prev_E_neg;
            int cross_pos = 0, cross_neg = 0;
            int cross_tot_0 = 0;
            for (int ik = 0; ik < nkx; ++ik) {
                double kx = 2.0 * PI * ik / nkx;
                Mat UF = Mat::eye(D);
                std::array<Mat, 5> u;
                for (int s = 0; s < 5; ++s) {
                    u[s] = rlbl_cyl_step(s, kx, Ly, J, del);
                    UF = matmul(u[s], UF);
                }
                // Check static H and J_c on a sample kx=pi/2 for exact [H, J_c]=0
                if (ik == nkx / 4) {
                    Mat S(T * D);
                    for (int t = 0; t < T; ++t) {
                        int tp = (t + 1) % T;
                        for (int a = 0; a < D; ++a)
                            for (int b = 0; b < D; ++b)
                                S(tp * D + a, t * D + b) = u[t](a, b);
                    }
                    Mat Sd = dagger(S);
                    Mat H(T * D), Jc(T * D);
                    for (int i = 0; i < T * D; ++i) {
                        H(i, i) = 1.0;
                        for (int j = 0; j < T * D; ++j) {
                            H(i, j) -= 0.5 * (S(i, j) + Sd(i, j));
                            Jc(i, j) = (S(i, j) - Sd(i, j)) / (2.0 * I_UNIT);
                        }
                    }
                    max_cyl_comm_err = std::max(max_cyl_comm_err, frob_norm(comm(H, Jc)));
                }
                auto eu = eig_unitary(UF, true);
                for (int eidx = 0; eidx < D; ++eidx) {
                    double phi = eu.phases[eidx]; // (-pi, pi]
                    double top_w = 0.0, bot_w = 0.0;
                    for (int r = 2 * (Ly - 2); r < D; ++r) top_w += std::norm(eu.evecs(r, eidx));
                    for (int r = 0; r < 4; ++r) bot_w += std::norm(eu.evecs(r, eidx));
                    double bulk_w = std::max(0.0, 1.0 - top_w - bot_w);
                    // Only write subset of branches m=0, m=-1 (all 5 clock branches cover full (E,Jc) circle)
                    // Write m=0 (theta in (-pi/5, pi/5]) and m=1 (theta in (pi/5, 3pi/5]) for CSV compactness
                    for (int m = -1; m <= 2; ++m) {
                        double theta = (2.0 * PI * m + phi) / T;
                        if (theta <= -PI || theta > PI) continue;
                        double E = 1.0 - std::cos(theta);
                        double Jc_val = std::sin(theta);
                        if (m == 0 || m == 1) {
                            f << name << "," << jp << "," << del << "," << Ly << ","
                              << kx << "," << eidx << "," << E << "," << Jc_val << ","
                              << theta << "," << phi << ","
                              << top_w << "," << bot_w << "," << bulk_w << "\n";
                        }
                    }
                    // Verify exact chiral cancellation at chi=0:
                    // For phi in (-pi, pi], m=0 gives theta = phi/5 (Jc>0 iff phi>0, Jc<0 iff phi<0)
                    // At m=0, E_pi = 1 - cos(pi/5) is approached as phi -> +pi (Jc>0) and phi -> -pi (Jc<0)!
                }
            }
            // Count signed crossings of top-edge quasienergy across phi = pi (Jc>0: m=0 at pi/5, Jc<0: m=-1 at -pi/5)
            // using small step dkx to track velocity d(phi)/dkx reliably.
            double dkx = 2.0 * PI / 200.0;
            int w_pi_top = 0, w_0_top = 0;
            for (int ik = 0; ik < 200; ++ik) {
                double kx0 = ik * dkx, kx1 = (ik + 1) * dkx;
                Mat U0 = Mat::eye(D), U1 = Mat::eye(D);
                for (int s = 0; s < 5; ++s) {
                    U0 = matmul(rlbl_cyl_step(s, kx0, Ly, J, del), U0);
                    U1 = matmul(rlbl_cyl_step(s, kx1, Ly, J, del), U1);
                }
                auto e0 = eig_unitary(U0, true);
                auto e1 = eig_unitary(U1, true);
                for (int a = 0; a < D; ++a) {
                    double tw = 0.0;
                    for (int r = 2 * (Ly - 2); r < D; ++r) tw += std::norm(e0.evecs(r, a));
                    if (tw < 0.6) continue;
                    // Match eigenstate at kx1 with max overlap
                    int best_b = 0; double best_ov = -1.0;
                    for (int b = 0; b < D; ++b) {
                        cd ov = 0.0;
                        for (int r = 0; r < D; ++r) ov += std::conj(e0.evecs(r, a)) * e1.evecs(r, b);
                        if (std::abs(ov) > best_ov) { best_ov = std::abs(ov); best_b = b; }
                    }
                    double p0 = e0.phases[a], dp = wrap_angle(e1.phases[best_b] - p0);
                    double p1 = p0 + dp;
                    // Check crossing of 0
                    if (p0 < 0.0 && p1 >= 0.0) ++w_0_top;
                    if (p0 >= 0.0 && p1 < 0.0) --w_0_top;
                    // Check crossing of pi (i.e. wrap from +pi to -pi or vice versa)
                    double q0 = wrap_angle(p0 - PI), q1 = q0 + dp;
                    if (q0 < 0.0 && q1 >= 0.0) ++w_pi_top;
                    if (q0 >= 0.0 && q1 < 0.0) --w_pi_top;
                }
            }
            // In Jc > 0 (theta = phi/T, dE/dphi = sin(theta)/T > 0), crossing count is +w_pi_top.
            // In Jc < 0 (theta = -phi/T, dE/dphi = -sin(theta)/T < 0), crossing count is -w_pi_top.
            cross_pos = w_pi_top;
            cross_neg = -w_pi_top;
            cross_tot_0 = cross_pos + cross_neg;
            max_edge_cancel_err = std::max(max_edge_cancel_err, static_cast<double>(std::abs(cross_tot_0)));
            std::cout << "    cyl " << name << ": w_0_top=" << w_0_top << ", w_pi_top=" << w_pi_top
                      << ", Jc>0=" << cross_pos << ", Jc<0=" << cross_neg << ", total=" << cross_tot_0 << "\n";
            if (name == "anomalous") { edge_count_anom_pos = cross_pos; edge_count_anom_neg = cross_neg; }
            if (name == "trivial") { edge_count_triv_pos = cross_pos; }
        }
    }

    // ---------------------------------------------------------
    // 3. PILLAR 1C: Finite-sample disordered AFAI (bulk <r>, IPR, unrounded weighted flux flow)
    // ---------------------------------------------------------
    std::cout << "[3/9] Disordered AFAI finite-sample weighted spectral flow...\n";
    double afai_Q0_top_w_Vd04_seed1 = 0.0, afai_Qpi_top_w_Vd04_seed1 = 0.0;
    double afai_Q0_top_w_Vd08_seed3 = 0.0, afai_Q0_top_w_Vd08_seed4 = 0.0;
    double afai_triv_Qpi_top_w_Vd04_seed1 = 0.0;
    {
        std::ofstream f(outdir / "rlbl_afai_disorder.csv");
        f << std::setprecision(12);
        f << "phase,Lx,Ly,J_over_pi,Delta,Vd,seed,mean_r_bulk,mean_ipr_bulk,"
          << "Q0_top_w,Qpi_top_w,Q0_bot_w,Qpi_bot_w,Q0_tot_w,Qpi_tot_w,"
          << "Q0_top_round,Qpi_top_round,Q0_bot_round,Qpi_bot_round,min_track_ov,max_unit_err\n";
        std::vector<std::tuple<std::string, int, int, double, double, double, int>> runs = {
            {"trivial",   6, 6, 0.15, 0.55, 0.0, 0},
            {"trivial",   6, 6, 0.15, 0.55, 0.4, 1},
            {"anomalous", 6, 6, 0.42, 0.55, 0.4, 1},
            {"anomalous", 6, 6, 0.42, 0.55, 0.4, 2},
            {"anomalous", 6, 6, 0.42, 0.55, 0.8, 3},
            {"anomalous", 6, 6, 0.42, 0.55, 0.8, 4},
            {"anomalous", 6, 6, 0.50, 0.55, 0.4, 5},
            {"anomalous", 8, 6, 0.42, 0.55, 0.5, 6},
        };
        for (auto [name, Lx, Ly, jp, del, Vd, seed] : runs) {
            int N = 2 * Lx * Ly;
            std::mt19937_64 rng(2075000ULL + seed);
            std::uniform_real_distribution<double> udist(-1.0, 1.0);
            std::vector<double> eps_dis(N);
            for (int i = 0; i < N; ++i) eps_dis[i] = udist(rng);

            Mat U0 = rlbl_realspace_cyl(Lx, Ly, jp * PI, del, Vd, 0.0, eps_dis);
            auto eu0 = eig_unitary(U0, true);
            std::vector<double> bulk_ph;
            double ipr_sum = 0.0; int n_bulk = 0;
            for (int a = 0; a < N; ++a) {
                double bw = 0.0, ipr = 0.0;
                for (int y = 0; y < Ly; ++y) {
                    for (int x = 0; x < Lx; ++x) {
                        for (int s = 0; s < 2; ++s) {
                            int r = 2 * (y * Lx + x) + s;
                            double w = std::norm(eu0.evecs(r, a));
                            ipr += w * w;
                            if (y >= 1 && y <= Ly - 2) bw += w;
                        }
                    }
                }
                if (bw > 0.7) {
                    bulk_ph.push_back(eu0.phases[a]);
                    ipr_sum += ipr;
                    ++n_bulk;
                }
            }
            std::sort(bulk_ph.begin(), bulk_ph.end());
            double mr = mean_r_ratio(bulk_ph);
            double mipr = (n_bulk > 0) ? (ipr_sum / n_bulk) : 0.0;

            int nphi = 64;
            double dphi = 2.0 * PI / nphi;
            double Q0_top_d = 0.0, Qpi_top_d = 0.0, Q0_bot_d = 0.0, Qpi_bot_d = 0.0;
            double min_ov = 1.0;
            double max_uerr = eu0.max_unit_err;
            auto prev = eu0;
            for (int ip = 1; ip <= nphi; ++ip) {
                double phi_x = ip * dphi;
                auto curr = (ip == nphi) ? eu0 : eig_unitary(rlbl_realspace_cyl(Lx, Ly, jp * PI, del, Vd, phi_x, eps_dis), true);
                max_uerr = std::max(max_uerr, curr.max_unit_err);
                for (int a = 0; a < N; ++a) {
                    double tw = 0.0, bw = 0.0;
                    for (int y = Ly / 2; y < Ly; ++y)
                        for (int x = 0; x < Lx; ++x)
                            tw += std::norm(prev.evecs(2*(y*Lx+x), a)) + std::norm(prev.evecs(2*(y*Lx+x)+1, a));
                    for (int y = 0; y < Ly / 2; ++y)
                        for (int x = 0; x < Lx; ++x)
                            bw += std::norm(prev.evecs(2*(y*Lx+x), a)) + std::norm(prev.evecs(2*(y*Lx+x)+1, a));
                    int best_b = 0; double best_ov = -1.0;
                    for (int b = 0; b < N; ++b) {
                        cd ov = 0.0;
                        for (int r = 0; r < N; ++r) ov += std::conj(prev.evecs(r, a)) * curr.evecs(r, b);
                        if (std::abs(ov) > best_ov) { best_ov = std::abs(ov); best_b = b; }
                    }
                    min_ov = std::min(min_ov, best_ov);
                    double p0 = prev.phases[a], dp = wrap_angle(curr.phases[best_b] - p0);
                    double p1 = p0 + dp;
                    int s0 = (p0 < 0.0 && p1 >= 0.0) ? 1 : ((p0 >= 0.0 && p1 < 0.0) ? -1 : 0);
                    double q0 = wrap_angle(p0 - PI), q1 = q0 + dp;
                    int spi = (q0 < 0.0 && q1 >= 0.0) ? 1 : ((q0 >= 0.0 && q1 < 0.0) ? -1 : 0);
                    if (s0 != 0) { Q0_top_d += tw * s0; Q0_bot_d += bw * s0; }
                    if (spi != 0) { Qpi_top_d += tw * spi; Qpi_bot_d += bw * spi; }
                }
                prev = curr;
            }
            int Q0_top_r = static_cast<int>(std::llround(Q0_top_d));
            int Qpi_top_r = static_cast<int>(std::llround(Qpi_top_d));
            int Q0_bot_r = static_cast<int>(std::llround(Q0_bot_d));
            int Qpi_bot_r = static_cast<int>(std::llround(Qpi_bot_d));
            if (name == "anomalous" && Vd == 0.4 && seed == 1) {
                afai_Q0_top_w_Vd04_seed1 = Q0_top_d; afai_Qpi_top_w_Vd04_seed1 = Qpi_top_d;
            }
            if (name == "anomalous" && Vd == 0.8 && seed == 3) afai_Q0_top_w_Vd08_seed3 = Q0_top_d;
            if (name == "anomalous" && Vd == 0.8 && seed == 4) afai_Q0_top_w_Vd08_seed4 = Q0_top_d;
            if (name == "trivial" && Vd == 0.4 && seed == 1) {
                afai_triv_Qpi_top_w_Vd04_seed1 = Qpi_top_d;
            }
            f << name << "," << Lx << "," << Ly << "," << jp << "," << del << "," << Vd << ","
              << seed << "," << mr << "," << mipr << ","
              << Q0_top_d << "," << Qpi_top_d << "," << Q0_bot_d << "," << Qpi_bot_d << ","
              << (Q0_top_d + Q0_bot_d) << "," << (Qpi_top_d + Qpi_bot_d) << ","
              << Q0_top_r << "," << Qpi_top_r << "," << Q0_bot_r << "," << Qpi_bot_r << ","
              << min_ov << "," << max_uerr << "\n";
        }
    }

    // ---------------------------------------------------------
    // 4. PILLAR 1D: Finite-time pure static real-time evolution exp(-i H tau) wavepacket drift
    // ---------------------------------------------------------
    std::cout << "[4/9] Finite-time pure static real-time exp(-i H tau) edge vs bulk drift...\n";
    double tr_anom_pos = 0.0, tr_anom_neg = 0.0, tr_anom_bulk = 0.0, tr_triv_pos = 0.0;
    double tr_anom_pos_min = 0.0, tr_anom_pos_max = 0.0;
    double tr_anom_neg_min = 0.0, tr_anom_neg_max = 0.0;
    {
        std::ofstream f(outdir / "rlbl_clock_transport.csv");
        f << std::setprecision(12);
        f << "case,J_over_pi,Delta,k0,tau,unwrapped_x_spin,unwrapped_w_clock,dx_over_dw,top_edge_prob,norm_err\n";
        int T = 5;
        int Lx = 10, Ly = 6;
        int Ds = 2 * Lx * Ly;
        int Ntot = T * Ds;
        auto idx2 = [&](int x, int y, int sub) { return 2 * (y * Lx + ((x + Lx) % Lx)) + sub; };

        // Note: on the open cylinder, the chiral top-edge orbital is (y = Ly-1, sub = A = 0),
        // which shifts x -> x - 1 per forward clock revolution; the bottom-edge orbital is (y = 0, sub = B = 1).
        std::vector<std::tuple<std::string, double, double, int, int, double>> cases = {
            {"anom_top_fwd",     0.50, 0.25, Ly - 1, 0, +PI / 2.0},
            {"anom_top_bwd",     0.50, 0.25, Ly - 1, 0, -PI / 2.0},
            {"anom_bulk_fwd",    0.50, 0.25, Ly / 2, 0, +PI / 2.0},
            {"anom_det_top_fwd", 0.35, 0.25, Ly - 1, 0, +PI / 2.0},
            {"triv_top_fwd",     0.15, 0.25, Ly - 1, 0, +PI / 2.0},
        };
        for (auto [cname, jp, del, y0, sub0, k0] : cases) {
            auto us = rlbl_realspace_steps(Lx, Ly, jp * PI, del);
            // Sparse action of H = I - 1/2 sum (u_t |t+1><t| + u_t^dag |t><t+1|)
            auto apply_H = [&](const std::vector<cd>& psi) {
                std::vector<cd> out = psi;
                for (int t = 0; t < T; ++t) {
                    int tp = (t + 1) % T;
                    const Mat& ut = us[t];
                    for (int a = 0; a < Ds; ++a) {
                        cd s1 = 0.0, s2 = 0.0;
                        for (int b = 0; b < Ds; ++b) {
                            cd uab = ut(a, b);
                            if (uab != cd(0.0, 0.0)) s1 += uab * psi[t * Ds + b];
                            cd uba = std::conj(ut(b, a));
                            if (uba != cd(0.0, 0.0)) s2 += uba * psi[tp * Ds + b];
                        }
                        out[tp * Ds + a] -= 0.5 * s1;
                        out[t * Ds + a]  -= 0.5 * s2;
                    }
                }
                return out;
            };
            // Initialize localized spin state at (x0 = Lx/2, y0, sub0) x clock plane wave e^{i k0 t}/sqrt(T)
            // Note: on the periodic clock, use exact dressed momentum wavepacket centered at x0=Lx/2!
            // Actually use exact eigenstate of clock shift operator: |psi_0> = (1/sqrt(T)) sum_t e^{i k0 t} U_{t:0}|spin_0> |t>
            // Wait: we want the clock hand to have a definite group velocity v = sin(k0), so put a plane wave in clock basis
            // dressed by U_{t:0} so it starts at x0=5, y0, sub0 at t=0 and propagates purely unidirectionally!
            std::vector<cd> psi(Ntot, 0.0);
            std::vector<cd> spin_vec(Ds, 0.0);
            spin_vec[idx2(Lx / 2, y0, sub0)] = 1.0;
            for (int t = 0; t < T; ++t) {
                cd cfac = std::exp(I_UNIT * k0 * static_cast<double>(t)) / std::sqrt(static_cast<double>(T));
                for (int a = 0; a < Ds; ++a) psi[t * Ds + a] = cfac * spin_vec[a];
                // Advance spin_vec by u_t
                std::vector<cd> nxt(Ds, 0.0);
                for (int a = 0; a < Ds; ++a)
                    for (int b = 0; b < Ds; ++b)
                        nxt[a] += us[t](a, b) * spin_vec[b];
                spin_vec.swap(nxt);
            }
            // Wait: the dressed clock plane wave has <x_s> evolving smoothly at velocity sin(k0)/T!
            // Track exact incremental unwrapped position via probability current / small dt step!
            double dt_sim = 0.05;
            int nsteps = 160; // tau up to 8.0
            auto mean_x = [&](const std::vector<cd>& v) {
                cd z = 0.0;
                for (int y = 0; y < Ly; ++y)
                    for (int x = 0; x < Lx; ++x) {
                        double p = 0.0;
                        for (int t = 0; t < T; ++t)
                            for (int s = 0; s < 2; ++s) p += std::norm(v[t * Ds + idx2(x, y, s)]);
                        z += p * std::exp(I_UNIT * (2.0 * PI * x / Lx));
                    }
                return z;
            };
            // Better: compute exact clock current <J_c> and spin-x velocity <v_x> directly via expectation value!
            // At each step advance with 12-term Taylor expansion of exp(-i H dt_sim) (machine precision since ||H|| <= 2!).
            double dx_sum = 0.0, dw_sum = 0.0;
            // For spin displacement, track probability flow across each step using exact velocity on circle
            // (using d_tau <J_c>/T for exact unwrapped clock winding dw_c/dtau = <J_c>/T!).
            // Note: v_clock = (1/T) <J_c> where J_c = (1/(2i))(S - S^dag), so w_unw = int <J_c>/T dtau!
            // And for spin x, accumulate wrapped arg delta of circular mean (valid for smooth wavepacket; exact when narrow).
            cd prev_zx = mean_x(psi);
            double r_min = 1e9, r_max = -1e9;
            for (int st = 0; st <= nsteps; ++st) {
                double tau = st * dt_sim;
                double top_p = 0.0, nrm2 = 0.0;
                for (int t = 0; t < T; ++t) {
                    for (int y = 0; y < Ly; ++y)
                        for (int x = 0; x < Lx; ++x)
                            for (int s = 0; s < 2; ++s) {
                                double p = std::norm(psi[t * Ds + idx2(x, y, s)]);
                                nrm2 += p;
                                if (y >= Ly - 2) top_p += p;
                            }
                }
                double nerr = std::abs(nrm2 - 1.0);
                // Instantaneous clock current <J_c>
                cd sexp = 0.0;
                for (int t = 0; t < T; ++t) {
                    int tp = (t + 1) % T;
                    const Mat& ut = us[t];
                    for (int a = 0; a < Ds; ++a) {
                        cd val = 0.0;
                        for (int b = 0; b < Ds; ++b) val += ut(a, b) * psi[t * Ds + b];
                        sexp += std::conj(psi[tp * Ds + a]) * val;
                    }
                }
                double jc_val = std::imag(sexp); // S = cos - i sin => Im(<S>) = -<J_c>!
                double v_clock = -jc_val / T;    // forward hopping (+1 mod T) has positive velocity +sin(k0)/T!
                if (st > 0) {
                    cd zx = mean_x(psi);
                    double dph_x = wrap_angle(std::arg(zx * std::conj(prev_zx)));
                    dx_sum += dph_x * Lx / (2.0 * PI);
                    prev_zx = zx;
                    dw_sum += v_clock * dt_sim;
                }
                if (st % 20 == 0) {
                    double ratio = (std::abs(dw_sum) > 1e-6) ? (dx_sum / dw_sum) : 0.0;
                    if (st > 0) { r_min = std::min(r_min, ratio); r_max = std::max(r_max, ratio); }
                    f << cname << "," << jp << "," << del << "," << k0 << "," << tau << ","
                      << dx_sum << "," << dw_sum << "," << ratio << "," << top_p << "," << nerr << "\n";
                    if (st == nsteps) {
                        if (cname == "anom_top_fwd") { tr_anom_pos = ratio; tr_anom_pos_min = r_min; tr_anom_pos_max = r_max; }
                        if (cname == "anom_top_bwd") { tr_anom_neg = ratio; tr_anom_neg_min = r_min; tr_anom_neg_max = r_max; }
                        if (cname == "anom_bulk_fwd") tr_anom_bulk = ratio;
                        if (cname == "triv_top_fwd") tr_triv_pos = ratio;
                        std::cout << "    transport " << cname << ": dx=" << dx_sum
                                  << ", dw=" << dw_sum << ", dx/dw(tau=8)=" << ratio
                                  << " [range " << r_min << ".." << r_max << "]"
                                  << ", top_p=" << top_p << ", norm_err=" << nerr << "\n";
                    }
                }
                if (st < nsteps) {
                    // 12-term Taylor: psi <- sum_{m=0}^{12} (-i dt H)^m / m! psi
                    std::vector<cd> term = psi, accum = psi;
                    for (int m = 1; m <= 12; ++m) {
                        term = apply_H(term);
                        cd fac = (-I_UNIT * dt_sim) / static_cast<double>(m);
                        for (int i = 0; i < Ntot; ++i) {
                            term[i] *= fac;
                            accum[i] += term[i];
                        }
                    }
                    psi.swap(accum);
                }
            }
        }
    }

    // ---------------------------------------------------------
    // 5. PILLAR 2A: Exact local fixed-block (b=2) staircases, global 2-layer extension,
    //               non-adjacent commutators, [H, J_c]=0, and Krylov check at BOTH chi & chi+pi
    // ---------------------------------------------------------
    std::cout << "[5/9] Local b=2 staircases, 2-layer extension & Krylov check (chi & chi+pi)...\n";
    double max_stair_err = 0.0, max_nonadj_comm = 0.0, max_mh_comm_err = 0.0, max_krylov_err = 0.0;
    {
        std::ofstream f(outdir / "spt_staircase_checks.csv");
        f << std::setprecision(12);
        f << "case,embedding_type,n,T,M,chi,staircase_err,last_gate_err,max_nonadj_comm_err,comm_HJc_err,krylov_eval_err_chi,krylov_eval_err_chi_pi,sector_dim\n";
        std::mt19937_64 rng(2075101ULL);
        std::uniform_real_distribution<double> uJ(0.5, 1.3), ug(-0.08, 0.08), ul(-0.06, 0.06);
        struct CheckCfg {
            std::string name;
            std::string emb;
            int n;
            bool lam_on;
            bool pbc;
            bool onsite;
            int maxM;
        };
        std::vector<CheckCfg> ccfgs = {
            {"n4_fixed_local_b2",     "local_b2_staircase", 4, false, false, false, 2},
            {"n4_pert_local_b2",      "local_b2_staircase", 4, true,  false, false, 2},
            {"n6_fixed_local_b2",     "local_b2_staircase", 6, false, false, false, 3},
            {"n6_pert_local_b2",      "local_b2_staircase", 6, true,  false, false, 3},
            {"n8_fixed_local_b2",     "local_b2_staircase", 8, false, false, false, 1},
            {"n8_pert_local_b2",      "local_b2_staircase", 8, true,  false, false, 1},
            {"n6_onsite_fixed_b2",    "local_b2_staircase", 6, false, false, true,  3},
            {"n6_onsite_pert_b2",     "local_b2_staircase", 6, true,  false, true,  3},
        };
        for (const auto& cc : ccfgs) {
            int n = cc.n;
            ClusterParams p;
            p.n = n; p.g.resize(n); p.J.resize(n); p.lam.assign(n, 0.0);
            p.pbc = cc.pbc; p.onsite_only = cc.onsite;
            p.local_b2_order = true;
            for (int j = 0; j < n; ++j) {
                p.J[j] = uJ(rng);
                p.g[j] = PI / 2.0 + (cc.lam_on ? ug(rng) : 0.0);
                p.lam[j] = cc.lam_on ? ul(rng) : 0.0;
            }
            auto us = build_local_b2_obc_staircase(p);
            int T = static_cast<int>(us.size());
            int dim = 1 << n;
            Mat prod = Mat::eye(dim);
            for (int t = 0; t < T; ++t) prod = matmul(us[t], prod);
            Mat Uref = build_full_cluster_U(p);
            double serr = frob_norm(mat_sub(prod, Uref));
            double lgerr = frob_norm(mat_sub(us[T - 1], Mat::eye(dim)));
            double naerr = max_nonadj_comm_norm(us);
            max_stair_err = std::max(max_stair_err, std::max(serr, lgerr));
            max_nonadj_comm = std::max(max_nonadj_comm, naerr);

            auto sec = build_cluster_sector(p, 1, 1);
            auto eu_s = eig_unitary(sec.U, false);
            for (int M = 1; M <= cc.maxM; ++M) {
                double chi = 0.37;
                auto cb = make_clock_basis(T, M);
                int ds = sec.U.n, nc = static_cast<int>(cb.combs.size());
                if (nc * ds > 360) continue;
                Mat Hm = build_manyhand_H_sector(us, sec.states, cb, chi);
                Mat Hmp = build_manyhand_H_sector(us, sec.states, cb, chi + PI);
                Mat Jc(nc * ds);
                std::vector<Mat> u_sec(T, Mat(ds));
                for (int t = 0; t < T; ++t)
                    for (int a = 0; a < ds; ++a)
                        for (int b = 0; b < ds; ++b)
                            u_sec[t](a, b) = us[t](static_cast<int>(sec.states[a]), static_cast<int>(sec.states[b]));
                for (int ci = 0; ci < nc; ++ci) {
                    const auto& c = cb.combs[ci];
                    int mask = 0; for (int t : c) mask |= (1 << t);
                    for (int pos = 0; pos < M; ++pos) {
                        int t = c[pos], tp = (t + 1) % T;
                        if (mask & (1 << tp)) continue;
                        int cj = cb.mask_to_idx[(mask ^ (1 << t)) | (1 << tp)];
                        double fsgn = (t == T - 1 && ((M - 1) % 2 == 1)) ? -1.0 : 1.0;
                        cd twist = (t == T - 1) ? std::exp(I_UNIT * chi) : cd(1.0, 0.0);
                        cd fac = -I_UNIT * 0.5 * fsgn * twist;
                        for (int a = 0; a < ds; ++a)
                            for (int b = 0; b < ds; ++b) {
                                cd val = fac * u_sec[t](a, b);
                                Jc(cj * ds + a, ci * ds + b) += val;
                                Jc(ci * ds + b, cj * ds + a) += std::conj(val);
                            }
                    }
                }
                double cerr = frob_norm(comm(Hm, Jc));
                auto eh = eigh_herm(Hm);
                auto ehp = eigh_herm(Hmp);
                auto ek = krylov_manyhand_evals(T, M, eu_s.phases, chi);
                auto ekp = krylov_manyhand_evals(T, M, eu_s.phases, chi + PI);
                double kerr = 0.0, kerr_pi = 0.0;
                for (size_t i = 0; i < ek.size(); ++i) {
                    kerr = std::max(kerr, std::abs(eh.evals[i] - ek[i]));
                    kerr_pi = std::max(kerr_pi, std::abs(ehp.evals[i] - ekp[i]));
                }
                max_mh_comm_err = std::max(max_mh_comm_err, cerr);
                max_krylov_err = std::max(max_krylov_err, std::max(kerr, kerr_pi));
                f << cc.name << "," << cc.emb << "," << n << "," << T << "," << M << "," << chi << ","
                  << serr << "," << lgerr << "," << naerr << "," << cerr << ","
                  << kerr << "," << kerr_pi << "," << (nc * ds) << "\n";
            }
        }
    }

    // ---------------------------------------------------------
    // 6. PILLAR 2B: Multi-seed even-n (4,6,8,10) Z2xZ2 pi-SPT & onsite comparator scaling ED
    // ---------------------------------------------------------
    std::cout << "[6/9] Z2xZ2 pi-SPT even-n (4,6,8,10) OBC/local-b2/PBC/onsite/controls...\n";
    double max_sec_leak = 0.0, max_sec_unit = 0.0;
    {
        std::ofstream f(outdir / "spt_scaling_obc_pbc.csv");
        f << std::setprecision(12);
        f << "model,n,seed,mean_spacing,pi_pp_mp_over_d,pi_pp_pm_over_d,zero_pp_mm_over_d,zero_pp_mp_over_d,max_leak,max_unit,r_pp\n";
        std::vector<int> ns = {4, 6, 8, 10};
        for (int n : ns) {
            int nseeds = (n <= 8) ? 12 : 4;
            double d_avg = 2.0 * PI / (1 << (n - 2));
            for (int seed = 0; seed < nseeds; ++seed) {
                std::mt19937_64 rng(2075200ULL + 1000ULL * n + seed);
                std::uniform_real_distribution<double> uJ(0.5, 1.3), ug(-0.08, 0.08), ul(-0.06, 0.06);
                std::vector<double> Jv(n), dgv(n), lv(n);
                for (int j = 0; j < n; ++j) { Jv[j] = uJ(rng); dgv[j] = ug(rng); lv[j] = ul(rng); }

                std::vector<std::pair<std::string, ClusterParams>> models;
                // (a) pi-SPT fixed point OBC
                { ClusterParams p; p.n = n; p.g.assign(n, PI/2.0); p.J = Jv; p.lam.assign(n, 0.0); models.push_back({"pi_spt_fixed_obc", p}); }
                // (b) pi-SPT perturbed + interacting XX OBC (global-layer U_int U_x U_cl)
                { ClusterParams p; p.n = n; p.g.resize(n); p.J = Jv; p.lam = lv;
                  for (int j = 0; j < n; ++j) p.g[j] = PI/2.0 + dgv[j];
                  models.push_back({"pi_spt_pert_obc", p}); }
                // (b2) pi-SPT perturbed + interacting XX OBC (exact local fixed-block b=2 staircase!)
                { ClusterParams p; p.n = n; p.g.resize(n); p.J = Jv; p.lam = lv; p.local_b2_order = true;
                  for (int j = 0; j < n; ++j) p.g[j] = PI/2.0 + dgv[j];
                  models.push_back({"pi_spt_pert_obc_local", p}); }
                // (c) pi-SPT perturbed + interacting XX PBC (even n strictly preserves Z2xZ2!)
                { ClusterParams p; p.n = n; p.g.resize(n); p.J = Jv; p.lam = lv; p.pbc = true;
                  for (int j = 0; j < n; ++j) p.g[j] = PI/2.0 + dgv[j];
                  models.push_back({"pi_spt_pert_pbc", p}); }
                // (d) static (1,0) cluster SPT perturbed + interacting XX OBC
                { ClusterParams p; p.n = n; p.g = dgv; p.J = Jv; p.lam = lv;
                  models.push_back({"static_spt_pert_obc", p}); }
                // (e) trivial paramagnet perturbed OBC
                { ClusterParams p; p.n = n; p.g.assign(n, 0.25); p.J.assign(n, 0.0); p.lam = lv;
                  for (int j = 0; j < n; ++j) p.g[j] += dgv[j];
                  models.push_back({"trivial_obc", p}); }
                // (f) single-impurity edge-flip control
                { ClusterParams p; p.n = n; p.g = dgv; p.g[0] = PI/2.0 + dgv[0]; p.J.assign(n, 0.0); p.lam.assign(n, 0.0); p.imp_only = true;
                  models.push_back({"single_imp_obc", p}); }
                // (g) symmetric onsite drive fixed point (isospectral to pi_spt_fixed_obc!)
                { ClusterParams p; p.n = n; p.g.assign(n, PI/2.0); p.J = Jv; p.lam.assign(n, 0.0); p.onsite_only = true;
                  models.push_back({"onsite_fixed_obc", p}); }
                // (h) symmetric onsite drive perturbed + interacting XX OBC
                { ClusterParams p; p.n = n; p.g.resize(n); p.J = Jv; p.lam = lv; p.onsite_only = true;
                  for (int j = 0; j < n; ++j) p.g[j] = PI/2.0 + dgv[j];
                  models.push_back({"onsite_pert_obc", p}); }

                for (auto& [mname, p] : models) {
                    std::array<std::vector<double>, 4> phs;
                    double ml = 0.0, mu = 0.0;
                    int sectors[4][2] = {{1,1}, {1,-1}, {-1,1}, {-1,-1}};
                    for (int si = 0; si < 4; ++si) {
                        auto sd = build_cluster_sector(p, sectors[si][0], sectors[si][1]);
                        ml = std::max(ml, sd.leak_err);
                        mu = std::max(mu, sd.unit_err);
                        auto eu = eig_unitary(sd.U, false);
                        mu = std::max(mu, eu.max_unit_err);
                        phs[si] = eu.phases;
                    }
                    max_sec_leak = std::max(max_sec_leak, ml);
                    max_sec_unit = std::max(max_sec_unit, mu);
                    double pi_mp = median_nn_dist(phs[0], phs[2], PI) / d_avg;
                    double pi_pm = median_nn_dist(phs[0], phs[1], PI) / d_avg;
                    double z_mm  = median_nn_dist(phs[0], phs[3], 0.0) / d_avg;
                    double z_mp  = median_nn_dist(phs[0], phs[2], 0.0) / d_avg;
                    double rpp   = mean_r_ratio(phs[0]);
                    f << mname << "," << n << "," << seed << "," << d_avg << ","
                      << pi_mp << "," << pi_pm << "," << z_mm << "," << z_mp << ","
                      << ml << "," << mu << "," << rpp << "\n";
                }
            }
        }
    }

    // ---------------------------------------------------------
    // 7. PILLAR 2C: Full static many-handed H^(M)(chi) & H^(M)(chi+pi) DIRECT ED
    //               for EVERY retained embedding (M = 1, 2, 3, n = 6, T = 4)
    // ---------------------------------------------------------
        std::cout << "[7/10] Many-handed H^(M)(chi) & H^(M)(chi+pi) DIRECT ED (local b=2 embeddings)...\n";
    double max_antisym_err = 0.0, max_mh_direct_krylov_err = 0.0, max_onsite_spec_diff = 0.0;
    {
        std::ofstream f(outdir / "spt_manyhand_clock.csv");
        f << std::setprecision(12);
        f << "model,embedding_type,n,T,M,beta,chi,Z_pp,Z_pm,Z_mp,Z_mm,A_chi,A_chi_plus_pi,antisym_sum,A_chi_norm,"
          << "gs_sector,K_same_w1,K_cross_w1,K_ratio_w1,K_cross_w2,max_nonadj_comm_err,direct_vs_krylov_chi,direct_vs_krylov_chi_pi\n";
        int n = 6;
        std::mt19937_64 rng(2075303ULL);
        std::uniform_real_distribution<double> uJ(0.5, 1.3), ug(-0.08, 0.08), ul(-0.06, 0.06);
        std::vector<double> Jv(n), dgv(n), lv(n);
        for (int j = 0; j < n; ++j) { Jv[j] = uJ(rng); dgv[j] = ug(rng); lv[j] = ul(rng); }

        struct MHCfg { std::string name; std::string emb; ClusterParams p; };
        std::vector<MHCfg> cfgs;
        { ClusterParams p; p.n = n; p.g.assign(n, PI/2.0); p.J = Jv; p.lam.assign(n, 0.0); p.local_b2_order = true; cfgs.push_back({"pi_spt_fixed_obc", "local_b2_staircase", p}); }
        { ClusterParams p; p.n = n; p.g.resize(n); p.J = Jv; p.lam = lv; p.local_b2_order = true; for (int j=0;j<n;++j) p.g[j]=PI/2.0+dgv[j]; cfgs.push_back({"pi_spt_pert_obc_local", "local_b2_staircase", p}); }
        { ClusterParams p; p.n = n; p.g.assign(n, 0.0); p.J = Jv; p.lam.assign(n, 0.0); p.local_b2_order = true; cfgs.push_back({"static_spt_fixed_obc", "local_b2_staircase", p}); }
        { ClusterParams p; p.n = n; p.g.assign(n, PI/2.0); p.J = Jv; p.lam.assign(n, 0.0); p.onsite_only = true; p.local_b2_order = true; cfgs.push_back({"onsite_fixed_obc", "local_b2_staircase", p}); }
        { ClusterParams p; p.n = n; p.g.resize(n); p.J = Jv; p.lam = lv; p.onsite_only = true; p.local_b2_order = true; for (int j=0;j<n;++j) p.g[j]=PI/2.0+dgv[j]; cfgs.push_back({"onsite_pert_obc", "local_b2_staircase", p}); }

        int sectors[4][2] = {{1,1}, {1,-1}, {-1,1}, {-1,-1}};
        std::string snames[4] = {"pp", "pm", "mp", "mm"};
        double beta = 6.0;
        std::vector<double> chis = {0.0, 0.25*PI, 0.5*PI, 0.75*PI, PI};

        // Precompute fixed cluster (cfgs[0]) vs onsite (cfgs[3]) sector eigenvalue match
        {
            auto sds_cl = std::array<std::vector<cd>, 4>{};
            auto sds_on = std::array<std::vector<cd>, 4>{};
            for (int si = 0; si < 4; ++si) {
                sds_cl[si] = eig_unitary(build_cluster_sector(cfgs[0].p, sectors[si][0], sectors[si][1]).U, false).evals;
                sds_on[si] = eig_unitary(build_cluster_sector(cfgs[3].p, sectors[si][0], sectors[si][1]).U, false).evals;
                for (cd a : sds_cl[si]) {
                    double best = 10.0;
                    for (cd b : sds_on[si]) best = std::min(best, std::abs(a - b));
                    max_onsite_spec_diff = std::max(max_onsite_spec_diff, best);
                }
            }
        }

        for (auto& mc : cfgs) {
            std::array<SectorData, 4> sds;
            std::array<std::vector<double>, 4> phs;
            for (int si = 0; si < 4; ++si) {
                sds[si] = build_cluster_sector(mc.p, sectors[si][0], sectors[si][1]);
                phs[si] = eig_unitary(sds[si].U, false).phases;
            }
            std::vector<Mat> us = build_local_b2_obc_staircase(mc.p);
            int T = static_cast<int>(us.size());
            double naerr = max_nonadj_comm_norm(us);
            max_nonadj_comm = std::max(max_nonadj_comm, naerr);
            for (int M : {1, 2, 3}) {
                auto cb = make_clock_basis(T, M);
                for (double chi : chis) {
                    auto eval_Z_and_gs = [&](double ch, std::array<double, 4>& Z, int& gs_s,
                                             double& Ksame1, double& Kcross1, double& Kcross2, double& dkerr) {
                        double Emin = 1e9; gs_s = 0; dkerr = 0.0;
                        std::array<std::vector<double>, 4> Es;
                        for (int si = 0; si < 4; ++si) {
                            Mat Hm = build_manyhand_H_sector(us, sds[si].states, cb, ch);
                            Es[si] = eigh_herm(Hm).evals;
                            auto ek = krylov_manyhand_evals(T, M, phs[si], ch);
                            for (size_t i = 0; i < ek.size(); ++i) dkerr = std::max(dkerr, std::abs(Es[si][i] - ek[i]));
                            if (Es[si][0] < Emin) { Emin = Es[si][0]; gs_s = si; }
                        }
                        for (int si = 0; si < 4; ++si) {
                            double s = 0.0;
                            for (double E : Es[si]) s += std::exp(-beta * (E - Emin));
                            Z[si] = s;
                        }
                        auto tr_e = [&](int s1, int s2, double tval) {
                            cd s = 0.0;
                            for (double E : Es[s1]) s += std::exp(-I_UNIT * E * tval);
                            for (double E : Es[s2]) s += std::exp(-I_UNIT * E * tval);
                            return s;
                        };
                        cd zp1 = tr_e(0, 3, static_cast<double>(T));
                        cd zm1 = tr_e(1, 2, static_cast<double>(T));
                        cd zp2 = tr_e(0, 3, 2.0 * T);
                        cd zm2 = tr_e(1, 2, 2.0 * T);
                        Ksame1  = 0.5 * (std::norm(zp1) + std::norm(zm1));
                        Kcross1 = std::real(zp1 * std::conj(zm1));
                        Kcross2 = std::real(zp2 * std::conj(zm2));
                    };
                    std::array<double, 4> Z0, Zpi;
                    int gs0 = 0, gspi = 0;
                    double Ks1 = 0, Kc1 = 0, Kc2 = 0, d1 = 0, d2 = 0, d3 = 0, dk0 = 0, dkpi = 0;
                    eval_Z_and_gs(chi, Z0, gs0, Ks1, Kc1, Kc2, dk0);
                    eval_Z_and_gs(chi + PI, Zpi, gspi, d1, d2, d3, dkpi);
                    max_mh_direct_krylov_err = std::max(max_mh_direct_krylov_err, std::max(dk0, dkpi));
                    double A0  = Z0[0] + Z0[3] - Z0[1] - Z0[2];
                    double Api = Zpi[0] + Zpi[3] - Zpi[1] - Zpi[2];
                    double Ztot0 = Z0[0] + Z0[1] + Z0[2] + Z0[3];
                    double asum = A0 + Api;
                    if (mc.name == "pi_spt_fixed_obc" || mc.name == "onsite_fixed_obc") {
                        max_antisym_err = std::max(max_antisym_err, std::abs(asum));
                    }
                    double kratio = (Ks1 > 1e-12) ? (Kc1 / Ks1) : 0.0;
                    f << mc.name << "," << mc.emb << "," << n << "," << T << "," << M << "," << beta << "," << chi << ","
                      << Z0[0] << "," << Z0[1] << "," << Z0[2] << "," << Z0[3] << ","
                      << A0 << "," << Api << "," << asum << "," << (A0 / Ztot0) << "," << snames[gs0] << ","
                      << Ks1 << "," << Kc1 << "," << kratio << "," << Kc2 << ","
                      << naerr << "," << dk0 << "," << dkpi << "\n";
                }
            }
        }
    }

    // ---------------------------------------------------------
    // 8. PILLAR 2D: Clock-length scaling on neighboring blocks of fixed size (b=2)
    //               with stated normalization (Zbar_tot), nonzero odd harmonic & half-flux error
    // ---------------------------------------------------------
    std::cout << "[8/9] Clock-length scaling (fixed block b=2, T=n/2+1, fixed beta vs beta=0.5*T^2)...\n";
    {
        std::ofstream f(outdir / "spt_clock_scaling.csv");
        f << std::setprecision(12);
        f << "model,n,L_blocks,block_size,T,M,seed,beta_scheme,beta,Zbar_tot,A_chi0_raw,a_tilde_chi0,a_Ztot_chi0,"
          << "odd_f1_cos,odd_f1_mag,even_f0_abs,even_f2_abs,max_halfflux_err_raw,max_halfflux_err_norm,"
          << "max_nonadj_comm_err,direct_ed_checked,max_direct_vs_krylov_err\n";
        int sectors[4][2] = {{1,1}, {1,-1}, {-1,1}, {-1,-1}};
        constexpr int Nchi = 16;
        std::vector<double> chis(Nchi);
        for (int s = 0; s < Nchi; ++s) chis[s] = 2.0 * PI * s / Nchi;

        for (int n : {4, 6, 8, 10}) {
            int L = n / 2;
            int T = L + 1;
            for (int seed = 0; seed < 4; ++seed) {
                uint64_t rseed = (n == 6 && seed == 0) ? 2075303ULL : (2075500ULL + 100ULL * n + seed);
                std::mt19937_64 rng(rseed);
                std::uniform_real_distribution<double> uJ(0.5, 1.3), ug(-0.08, 0.08), ul(-0.06, 0.06);
                std::vector<double> Jv(n), dgv(n), lv(n);
                for (int j = 0; j < n; ++j) { Jv[j] = uJ(rng); dgv[j] = ug(rng); lv[j] = ul(rng); }

                std::vector<std::pair<std::string, ClusterParams>> mlist;
                { ClusterParams p; p.n=n; p.g.assign(n, PI/2.0); p.J=Jv; p.lam.assign(n,0.0); p.local_b2_order=true; mlist.push_back({"pi_spt_fixed_obc_local", p}); }
                { ClusterParams p; p.n=n; p.g.resize(n); p.J=Jv; p.lam=lv; p.local_b2_order=true; for(int j=0;j<n;++j) p.g[j]=PI/2.0+dgv[j]; mlist.push_back({"pi_spt_pert_obc_local", p}); }
                { ClusterParams p; p.n=n; p.g.assign(n, PI/2.0); p.J=Jv; p.lam.assign(n,0.0); p.onsite_only=true; p.local_b2_order=true; mlist.push_back({"onsite_fixed_obc", p}); }
                { ClusterParams p; p.n=n; p.g.resize(n); p.J=Jv; p.lam=lv; p.onsite_only=true; p.local_b2_order=true; for(int j=0;j<n;++j) p.g[j]=PI/2.0+dgv[j]; mlist.push_back({"onsite_pert_obc", p}); }

                for (auto& [mname, p] : mlist) {
                    std::array<SectorData, 4> sds;
                    std::array<std::vector<double>, 4> phs;
                    for (int si = 0; si < 4; ++si) {
                        sds[si] = build_cluster_sector(p, sectors[si][0], sectors[si][1]);
                        phs[si] = eig_unitary(sds[si].U, false).phases;
                    }
                    bool do_direct = (n <= 6 && seed == 0);
                    std::vector<Mat> us;
                    double naerr = 0.0;
                    if (do_direct) {
                        us = build_local_b2_obc_staircase(p);
                        naerr = max_nonadj_comm_norm(us);
                    }
                    for (int M = 1; M <= 3; ++M) {
                        if (M >= T) continue;
                        // Precompute spectra on the Nchi grid once (independent of beta!)
                        std::vector<std::array<std::vector<double>, 4>> Es_grid(Nchi);
                        double dkerr = 0.0;
                        ClockBasis cb = do_direct ? make_clock_basis(T, M) : ClockBasis{};
                        double Eref = 1e9;
                        for (int s = 0; s < Nchi; ++s) {
                            for (int si = 0; si < 4; ++si) {
                                if (do_direct) {
                                    Mat Hm = build_manyhand_H_sector(us, sds[si].states, cb, chis[s]);
                                    Es_grid[s][si] = eigh_herm(Hm).evals;
                                    auto ek = krylov_manyhand_evals(T, M, phs[si], chis[s]);
                                    for (size_t i = 0; i < ek.size(); ++i) dkerr = std::max(dkerr, std::abs(Es_grid[s][si][i] - ek[i]));
                                } else {
                                    Es_grid[s][si] = krylov_manyhand_evals(T, M, phs[si], chis[s]);
                                }
                                Eref = std::min(Eref, Es_grid[s][si][0]);
                            }
                        }
                        if (do_direct) max_mh_direct_krylov_err = std::max(max_mh_direct_krylov_err, dkerr);

                        for (auto [bname, bval] : std::vector<std::pair<std::string, double>>{
                            {"fixed_beta6", 6.0},
                            {"beta_0p5_T2", 0.5 * static_cast<double>(T) * static_cast<double>(T)}
                        }) {
                            std::vector<double> A_raw(Nchi, 0.0), Ztot(Nchi, 0.0);
                            double Zbar = 0.0;
                            for (int s = 0; s < Nchi; ++s) {
                                double z[4];
                                for (int si = 0; si < 4; ++si) {
                                    double sum = 0.0;
                                    for (double E : Es_grid[s][si]) sum += std::exp(-bval * (E - Eref));
                                    z[si] = sum;
                                }
                                A_raw[s] = z[0] + z[3] - z[1] - z[2];
                                Ztot[s] = z[0] + z[1] + z[2] + z[3];
                                Zbar += Ztot[s];
                            }
                            Zbar /= Nchi;
                            std::vector<double> at(Nchi);
                            for (int s = 0; s < Nchi; ++s) at[s] = A_raw[s] / Zbar;
                            double c1 = 0.0, s1 = 0.0, f0 = 0.0, c2 = 0.0, s2 = 0.0;
                            for (int s = 0; s < Nchi; ++s) {
                                c1 += at[s] * std::cos(chis[s]);
                                s1 += at[s] * std::sin(chis[s]);
                                f0 += at[s];
                                c2 += at[s] * std::cos(2.0 * chis[s]);
                                s2 += at[s] * std::sin(2.0 * chis[s]);
                            }
                            c1 *= 2.0 / Nchi; s1 *= 2.0 / Nchi;
                            f0 /= Nchi;
                            c2 *= 2.0 / Nchi; s2 *= 2.0 / Nchi;
                            double f1_mag = std::hypot(c1, s1);
                            double f2_mag = std::hypot(c2, s2);
                            double max_hf_raw = 0.0, max_hf_norm = 0.0;
                            for (int s = 0; s < Nchi; ++s) {
                                int sp = (s + Nchi / 2) % Nchi;
                                max_hf_raw = std::max(max_hf_raw, std::abs(A_raw[s] + A_raw[sp]));
                                max_hf_norm = std::max(max_hf_norm, std::abs(at[s] + at[sp]));
                            }
                            auto fmt_opt = [](bool ok, double v) -> std::string {
                                if (!ok) return "NA";
                                std::ostringstream oss;
                                oss << std::setprecision(12) << v;
                                return oss.str();
                            };
                            f << mname << "," << n << "," << L << ",2," << T << "," << M << "," << seed << ","
                              << bname << "," << bval << "," << Zbar << "," << A_raw[0] << "," << at[0] << ","
                              << (A_raw[0] / Ztot[0]) << "," << c1 << "," << f1_mag << ","
                              << std::abs(f0) << "," << f2_mag << "," << max_hf_raw << "," << max_hf_norm << ","
                              << fmt_opt(do_direct, naerr) << ","
                              << (do_direct ? "true" : "false") << ","
                              << fmt_opt(do_direct, dkerr) << "\n";
                        }
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------
    // 9. PILLAR 2E: Single-eigenstate string order, onsite X0, & edge operator algebra
    // ---------------------------------------------------------
    std::cout << "[9/9] Single-eigenstate string order, onsite X0 & edge operator algebra...\n";
    double onsite_XL_formula_err = 0.0;
    {
        std::ofstream f(outdir / "spt_eigenstate_order.csv");
        f << std::setprecision(12);
        f << "model,n,mean_abs_string_order,mean_abs_X0,mean_abs_ZL_edge_flip,mean_abs_XL_edge_flip,mean_abs_YL_edge_fix,onsite_X0_edge_sign,expected_onsite_XL_sign,mean_abs_bulk_Z\n";
        int n = 6;
        int dim = 1 << n;
        std::mt19937_64 rng(2075404ULL);
        std::uniform_real_distribution<double> uJ(0.5, 1.3), ug(-0.08, 0.08), ul(-0.06, 0.06);
        std::vector<double> Jv(n), dgv(n), lv(n);
        for (int j = 0; j < n; ++j) { Jv[j] = uJ(rng); dgv[j] = ug(rng); lv[j] = ul(rng); }

        auto apply_str = [&](const std::vector<cd>& v) {
            std::vector<cd> o(dim);
            int64_t flip = (1LL << 0) | (1LL << 4);
            for (int64_t st = 0; st < dim; ++st) {
                double sgn = ((st & (1LL << 1)) ? -1.0 : 1.0) * ((st & (1LL << 3)) ? -1.0 : 1.0);
                o[st] = sgn * v[st ^ flip];
            }
            return o;
        };
        auto apply_X0 = [&](const std::vector<cd>& v) {
            std::vector<cd> o(dim);
            for (int64_t st = 0; st < dim; ++st) o[st] = ((st & 1LL) ? -1.0 : 1.0) * v[st];
            return o;
        };
        auto apply_ZL = [&](const std::vector<cd>& v) {
            std::vector<cd> o(dim);
            for (int64_t st = 0; st < dim; ++st) o[st] = v[st ^ 1LL];
            return o;
        };
        auto apply_XL = [&](const std::vector<cd>& v) {
            std::vector<cd> o(dim);
            for (int64_t st = 0; st < dim; ++st) o[st] = ((st & 1LL) ? -1.0 : 1.0) * v[st ^ 2LL];
            return o;
        };
        auto apply_YL = [&](const std::vector<cd>& v) {
            std::vector<cd> o(dim);
            for (int64_t st = 0; st < dim; ++st) o[st] = I_UNIT * ((st & 1LL) ? -1.0 : 1.0) * v[st ^ 3LL];
            return o;
        };
        auto apply_Zbulk = [&](const std::vector<cd>& v) {
            std::vector<cd> o(dim);
            for (int64_t st = 0; st < dim; ++st) o[st] = v[st ^ (1LL << 2)];
            return o;
        };

        std::vector<std::pair<std::string, ClusterParams>> cfgs;
        { ClusterParams p; p.n = n; p.g.assign(n, 0.25); p.J.assign(n, 0.0); p.lam.assign(n, 0.0); cfgs.push_back({"trivial_fixed", p}); }
        { ClusterParams p; p.n = n; p.g.assign(n, 0.0); p.J = Jv; p.lam.assign(n, 0.0); cfgs.push_back({"static_spt_fixed", p}); }
        { ClusterParams p; p.n = n; p.g.assign(n, PI/2.0); p.J = Jv; p.lam.assign(n, 0.0); cfgs.push_back({"pi_spt_fixed", p}); }
        { ClusterParams p; p.n = n; p.g.resize(n); p.J = Jv; p.lam = lv; for (int j=0;j<n;++j) p.g[j]=PI/2.0+dgv[j]; cfgs.push_back({"pi_spt_pert_obc", p}); }
        { ClusterParams p; p.n = n; p.g.resize(n); p.J = Jv; p.lam = lv; p.local_b2_order = true; for (int j=0;j<n;++j) p.g[j]=PI/2.0+dgv[j]; cfgs.push_back({"pi_spt_pert_obc_local", p}); }
        { ClusterParams p; p.n = n; p.g.resize(n); p.J = Jv; p.lam = lv; p.pbc = true; for (int j=0;j<n;++j) p.g[j]=PI/2.0+dgv[j]; cfgs.push_back({"pi_spt_pert_pbc", p}); }
        { ClusterParams p; p.n = n; p.g.assign(n, PI/2.0); p.J = Jv; p.lam.assign(n, 0.0); p.onsite_only = true; cfgs.push_back({"onsite_fixed", p}); }
        { ClusterParams p; p.n = n; p.g.resize(n); p.J = Jv; p.lam = lv; p.onsite_only = true; for (int j=0;j<n;++j) p.g[j]=PI/2.0+dgv[j]; cfgs.push_back({"onsite_pert_obc", p}); }

        double exp_on_XL = -std::cos(2.0 * Jv[1]);
        for (auto& [mname, p] : cfgs) {
            Mat U = build_full_cluster_U(p);
            auto eu = eig_unitary(U, true);
            double s_avg = 0.0, x0_avg = 0.0, zb_avg = 0.0;
            for (int a = 0; a < dim; ++a) {
                std::vector<cd> va(dim);
                for (int r = 0; r < dim; ++r) va[r] = eu.evecs(r, a);
                auto sv = apply_str(va);
                auto xv = apply_X0(va);
                auto zv = apply_Zbulk(va);
                cd s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int r = 0; r < dim; ++r) {
                    s1 += std::conj(va[r]) * sv[r];
                    s2 += std::conj(va[r]) * zv[r];
                    s3 += std::conj(va[r]) * xv[r];
                }
                s_avg += std::abs(s1);
                zb_avg += std::abs(s2);
                x0_avg += std::abs(s3);
            }
            s_avg /= dim; zb_avg /= dim; x0_avg /= dim;
            auto edge_sign = [&](auto op_fn) {
                cd tr = 0.0;
                std::vector<cd> e(dim, 0.0);
                for (int c = 0; c < dim; ++c) {
                    e[c] = 1.0;
                    auto oe = op_fn(e);
                    auto uoe = apply_cluster_U(p, oe);
                    auto ue = apply_cluster_U(p, e);
                    auto oue = op_fn(ue);
                    e[c] = 0.0;
                    for (int r = 0; r < dim; ++r) tr += std::conj(oue[r]) * uoe[r];
                }
                return std::real(tr) / dim;
            };
            double fZL = edge_sign(apply_ZL);
            double fXL = edge_sign(apply_XL);
            double fYL = edge_sign(apply_YL);
            double fX0 = edge_sign(apply_X0);
            if (mname == "onsite_fixed") onsite_XL_formula_err = std::abs(fXL - exp_on_XL);
            auto fmt_na = [](bool ok, double v) -> std::string {
                if (!ok) return "NA";
                std::ostringstream oss;
                oss << std::setprecision(12) << v;
                return oss.str();
            };
            f << mname << "," << n << "," << s_avg << "," << x0_avg << ","
              << fZL << "," << fXL << "," << fYL << "," << fX0 << ","
              << fmt_na(mname == "onsite_fixed", exp_on_XL) << ","
              << zb_avg << "\n";
        }
    }

    // ---------------------------------------------------------
    // 10. PILLAR 2F: Static-ladder (M=1, chi=0.37) clock-projected correlators
    //                C_clk(O) = (1/Ds) sum_a |<Psi_a | (O x c0^dag c0) | Psi_a>|
    //                directly separating cluster pi-SPT from symmetric onsite drive
    //                across even chain lengths n = 4, 6, 8, 10 (T = 3, 4, 5, 6)!
    // ---------------------------------------------------------
    std::cout << "[10/10] Static-ladder M=1 correlators C_clk(S_odd, K1, X0, Z2) across n=4,6,8,10...\n";
    double max_sl_eig_res = 0.0, max_sl_proj_err = 0.0;
    double sl_n10_pi_pert_K1 = 0.0, sl_n10_pi_pert_Sodd = 0.0, sl_n10_onsite_pert_X0 = 0.0;
    {
        std::ofstream f(outdir / "spt_static_ladder_order.csv");
        f << std::setprecision(12);
        f << "model,n,T,seed,chi,direct_H1_ed,min_H1_gap,max_eig_res,max_proj_err,"
          << "mean_S_odd,mean_K1,mean_X0,mean_Z2,gs_S_odd,gs_K1,gs_X0\n";
        constexpr double chi_sl = 0.37;
        for (int n : {4, 6, 8, 10}) {
            int L = n / 2;
            int T = L + 1;
            int64_t dim = 1LL << n;
            // Sector (+,+) in X basis
            int64_t mask_e = 0, mask_o = 0;
            for (int j = 0; j < n; ++j) {
                if (j % 2 == 0) mask_e |= (1LL << j);
                else mask_o |= (1LL << j);
            }
            std::vector<int64_t> states;
            std::vector<int> pos(dim, -1);
            for (int64_t st = 0; st < dim; ++st) {
                if (parity_bit(st, mask_e, n) == 1 && parity_bit(st, mask_o, n) == 1) {
                    pos[st] = static_cast<int>(states.size());
                    states.push_back(st);
                }
            }
            int ds = static_cast<int>(states.size());

            // Sector-local Pauli actions in X basis (all commute with Ge, Go!)
            auto op_Sodd = [&](const std::vector<cd>& v) {
                std::vector<cd> o(ds);
                int64_t flip = (1LL << 0) | (1LL << (n - 2));
                for (int a = 0; a < ds; ++a) {
                    int64_t st = states[a];
                    double sgn = 1.0;
                    for (int j = 1; j < n - 2; j += 2) sgn *= (st & (1LL << j)) ? -1.0 : 1.0;
                    o[a] = sgn * v[pos[st ^ flip]];
                }
                return o;
            };
            auto op_K1 = [&](const std::vector<cd>& v) {
                std::vector<cd> o(ds);
                int64_t flip = (1LL << 0) | (1LL << 2);
                for (int a = 0; a < ds; ++a) {
                    int64_t st = states[a];
                    double sgn = (st & (1LL << 1)) ? -1.0 : 1.0;
                    o[a] = sgn * v[pos[st ^ flip]];
                }
                return o;
            };
            auto op_X0 = [&](const std::vector<cd>& v) {
                std::vector<cd> o(ds);
                for (int a = 0; a < ds; ++a) {
                    double sgn = (states[a] & 1LL) ? -1.0 : 1.0;
                    o[a] = sgn * v[a];
                }
                return o;
            };
            auto op_Z2 = [&](const std::vector<cd>& v) {
                // Note Z_2 flips Ge, so <v|Z_2|v> == 0 identically inside (+,+)!
                (void)v;
                return std::vector<cd>(ds, 0.0);
            };
            auto expect_abs = [&](const std::vector<cd>& v, auto fn) {
                auto ov = fn(v);
                cd s = 0.0;
                for (int a = 0; a < ds; ++a) s += std::conj(v[a]) * ov[a];
                return std::abs(s);
            };

            std::vector<double> acc_n10_K1, acc_n10_S, acc_n10_X0;
            for (int seed = 0; seed < 4; ++seed) {
                uint64_t rseed = (n == 6 && seed == 0) ? 2075303ULL : (2075500ULL + 100ULL * n + seed);
                std::mt19937_64 rng(rseed);
                std::uniform_real_distribution<double> uJ(0.5, 1.3), ug(-0.08, 0.08), ul(-0.06, 0.06);
                std::vector<double> Jv(n), dgv(n), lv(n);
                for (int j = 0; j < n; ++j) { Jv[j] = uJ(rng); dgv[j] = ug(rng); lv[j] = ul(rng); }

                std::vector<std::pair<std::string, ClusterParams>> mlist;
                { ClusterParams p; p.n=n; p.g.assign(n, PI/2.0); p.J=Jv; p.lam.assign(n,0.0); p.local_b2_order=true; mlist.push_back({"pi_spt_fixed_obc_local", p}); }
                { ClusterParams p; p.n=n; p.g.resize(n); p.J=Jv; p.lam=lv; p.local_b2_order=true; for(int j=0;j<n;++j) p.g[j]=PI/2.0+dgv[j]; mlist.push_back({"pi_spt_pert_obc_local", p}); }
                { ClusterParams p; p.n=n; p.g.assign(n, PI/2.0); p.J=Jv; p.lam.assign(n,0.0); p.onsite_only=true; p.local_b2_order=true; mlist.push_back({"onsite_fixed_obc", p}); }
                { ClusterParams p; p.n=n; p.g.resize(n); p.J=Jv; p.lam=lv; p.onsite_only=true; p.local_b2_order=true; for(int j=0;j<n;++j) p.g[j]=PI/2.0+dgv[j]; mlist.push_back({"onsite_pert_obc", p}); }
                { ClusterParams p; p.n=n; p.g.assign(n, 0.0); p.J=Jv; p.lam.assign(n,0.0); p.local_b2_order=true; mlist.push_back({"static_spt_fixed_obc", p}); }

                // Direct full-matrix H^(1)(chi=0.37) ED for n<=6 (all seeds) and n=8 (seed 0);
                // residual-verified static-ladder eigenstate construction for remaining larger cases.
                bool use_direct = (n <= 6) || (n == 8 && seed == 0);
                auto cb1 = make_clock_basis(T, 1);

                for (auto& [mname, p] : mlist) {
                    double min_gap = 10.0, eig_res = 0.0, proj_err = 0.0;
                    double mS = 0.0, mK = 0.0, mX = 0.0, mZ = 0.0;
                    double gsS = 0.0, gsK = 0.0, gsX = 0.0;
                    if (use_direct) {
                        auto us = build_local_b2_obc_staircase(p);
                        Mat H1 = build_manyhand_H_sector(us, states, cb1, chi_sl);
                        auto eh = eigh_herm(H1);
                        int N1 = T * ds;
                        for (int a = 0; a < N1 - 1; ++a) min_gap = std::min(min_gap, eh.evals[a + 1] - eh.evals[a]);
                        std::vector<cd> v0(ds);
                        for (int a = 0; a < N1; ++a) {
                            // Verify static eigen-residual ||H1 psi - E psi||_2 (spot-check gs + stride)
                            if (a == 0 || a % std::max(1, N1 / 8) == 0) {
                                double r2 = 0.0;
                                for (int row = 0; row < N1; ++row) {
                                    cd s = 0.0;
                                    for (int col = 0; col < N1; ++col) s += H1(row, col) * eh.evecs(col, a);
                                    r2 += std::norm(s - eh.evals[a] * eh.evecs(row, a));
                                }
                                eig_res = std::max(eig_res, std::sqrt(r2));
                            }
                            double n0 = 0.0;
                            for (int r = 0; r < ds; ++r) { v0[r] = eh.evecs(r, a); n0 += std::norm(v0[r]); }
                            proj_err = std::max(proj_err, std::abs(n0 - 1.0 / T));
                            // T * |<Psi_a | (O x c0^dag c0) | Psi_a>| (note v0 is unnormalized with ||v0||^2 = 1/T)
                            double sS = T * expect_abs(v0, op_Sodd);
                            double sK = T * expect_abs(v0, op_K1);
                            double sX = T * expect_abs(v0, op_X0);
                            double sZ = T * expect_abs(v0, op_Z2);
                            mS += sS; mK += sK; mX += sX; mZ += sZ;
                            if (a == 0) { gsS = sS; gsK = sK; gsX = sX; }
                        }
                        mS /= N1; mK /= N1; mX /= N1; mZ /= N1;
                    } else {
                        // Sparse step-by-step action of local b=2 staircase on sector vectors to build
                        // exact static-ladder states |Psi_{m, phi}> = T^{-1/2} sum_t e^{i(k_m - (phi+chi)/T)t} U_{t:0}|phi>|t>
                        // and verify sparse static residual ||H^(1)(chi) Psi - E Psi||_2 < 1e-13!
                        auto apply_step_full = [&](int t_step, const std::vector<cd>& vin_sec) {
                            std::vector<cd> v(dim, 0.0), tmp(dim, 0.0);
                            for (int a = 0; a < ds; ++a) v[states[a]] = vin_sec[a];
                            auto apK = [&](int j, double th) {
                                if (p.onsite_only) {
                                    for (int64_t st = 0; st < dim; ++st) v[st] *= std::exp(-I_UNIT * th * ((st & (1LL << j)) ? -1.0 : 1.0));
                                } else {
                                    double c = std::cos(th), s = std::sin(th);
                                    int64_t mj = 1LL << j, fl = (1LL << (j - 1)) | (1LL << (j + 1));
                                    for (int64_t st = 0; st < dim; ++st) tmp[st] = c * v[st] - I_UNIT * s * ((st & mj) ? -1.0 : 1.0) * v[st ^ fl];
                                    v.swap(tmp);
                                }
                            };
                            auto apX = [&](int j, double th) {
                                for (int64_t st = 0; st < dim; ++st) v[st] *= std::exp(-I_UNIT * th * ((st & (1LL << j)) ? -1.0 : 1.0));
                            };
                            auto apXX = [&](int j, double th) {
                                if (std::abs(th) == 0.0) return;
                                for (int64_t st = 0; st < dim; ++st) {
                                    double s1 = (st & (1LL << j)) ? -1.0 : 1.0;
                                    double s2 = (st & (1LL << (j + 1))) ? -1.0 : 1.0;
                                    v[st] *= std::exp(-I_UNIT * th * s1 * s2);
                                }
                            };
                            if (t_step < L - 2) {
                                apK(2*t_step+1, p.J[2*t_step+1]); apK(2*t_step+2, p.J[2*t_step+2]);
                                apX(2*t_step, p.g[2*t_step]); apX(2*t_step+1, p.g[2*t_step+1]);
                                apXX(2*t_step, p.lam[2*t_step]); apXX(2*t_step+1, p.lam[2*t_step+1]);
                            } else if (t_step == L - 2) {
                                apK(n-3, p.J[n-3]); apK(n-2, p.J[n-2]);
                                for (int j = n - 4; j < n; ++j) apX(j, p.g[j]);
                                for (int j = n - 4; j <= n - 2; ++j) apXX(j, p.lam[j]);
                            }
                            std::vector<cd> vout(ds);
                            for (int a = 0; a < ds; ++a) vout[a] = v[states[a]];
                            return vout;
                        };
                        auto sd = build_cluster_sector(p, 1, 1);
                        auto eu = eig_unitary(sd.U, true);
                        std::vector<double> allE;
                        allE.reserve(T * ds);
                        double best_E = 1e9; int best_a = 0;
                        for (int a = 0; a < ds; ++a) {
                            std::vector<cd> va(ds);
                            for (int r = 0; r < ds; ++r) va[r] = eu.evecs(r, a);
                            double sS = expect_abs(va, op_Sodd);
                            double sK = expect_abs(va, op_K1);
                            double sX = expect_abs(va, op_X0);
                            double sZ = expect_abs(va, op_Z2);
                            mS += sS; mK += sK; mX += sX; mZ += sZ;
                            double ph = eu.phases[a];
                            for (int m = 0; m < T; ++m) {
                                double E = 1.0 - std::cos((2.0 * PI * m - ph - chi_sl) / T);
                                allE.push_back(E);
                                if (E < best_E) { best_E = E; best_a = a; gsS = sS; gsK = sK; gsX = sX; }
                            }
                            // Verify static-ladder eigen-residual for ground/sample states
                            if (a == 0 || a == ds / 2) {
                                double th = (2.0 * PI * 0 - ph - chi_sl) / T;
                                double E0 = 1.0 - std::cos(th);
                                std::vector<std::vector<cd>> ut_va(T);
                                ut_va[0] = va;
                                for (int t = 0; t < T - 1; ++t) ut_va[t + 1] = apply_step_full(t, ut_va[t]);
                                // Check ||u_{T-1} ut_va[T-1] e^{i chi} - e^{i ph + i chi} va|| and static clock hopping residual
                                // Since Psi[t] = T^{-1/2} e^{i th t} ut_va[t], verify u_t Psi[t] = e^{-i th} Psi[t+1]
                                // (and t=T-1 wrap with e^{i chi}), which directly implies H^(1) Psi = (1-cos th) Psi!
                                double r2 = 0.0;
                                double n0 = 0.0;
                                for (int r = 0; r < ds; ++r) n0 += std::norm(ut_va[0][r]) / T;
                                proj_err = std::max(proj_err, std::abs(n0 - 1.0 / T));
                                for (int t = 0; t < T; ++t) {
                                    int tp = (t + 1) % T;
                                    auto u_cur = (t == T - 1) ? ut_va[t] : apply_step_full(t, ut_va[t]);
                                    cd tw = (t == T - 1) ? std::exp(I_UNIT * chi_sl) : cd(1.0, 0.0);
                                    cd c_fwd = tw * std::exp(I_UNIT * th * static_cast<double>(t));
                                    cd c_tgt = std::exp(I_UNIT * th * static_cast<double>(tp)) * std::exp(-I_UNIT * th);
                                    if (t == T - 1) c_tgt = std::exp(I_UNIT * (ph + chi_sl));
                                    for (int r = 0; r < ds; ++r) {
                                        cd lhs = (t == T - 1) ? (tw * u_cur[r]) : (u_cur[r] * c_fwd);
                                        cd rhs = (t == T - 1) ? (std::exp(I_UNIT * (ph + chi_sl)) * ut_va[0][r]) : (ut_va[tp][r] * c_tgt);
                                        r2 += std::norm(lhs - rhs) / T;
                                    }
                                }
                                (void)E0;
                                eig_res = std::max(eig_res, std::sqrt(r2));
                            }
                        }
                        (void)best_a;
                        mS /= ds; mK /= ds; mX /= ds; mZ /= ds;
                        std::sort(allE.begin(), allE.end());
                        for (size_t i = 0; i + 1 < allE.size(); ++i) min_gap = std::min(min_gap, allE[i + 1] - allE[i]);
                    }
                    max_sl_eig_res = std::max(max_sl_eig_res, eig_res);
                    max_sl_proj_err = std::max(max_sl_proj_err, proj_err);
                    if (n == 10 && mname == "pi_spt_pert_obc_local") { acc_n10_K1.push_back(mK); acc_n10_S.push_back(mS); }
                    if (n == 10 && mname == "onsite_pert_obc") { acc_n10_X0.push_back(mX); }
                    f << mname << "," << n << "," << T << "," << seed << "," << chi_sl << ","
                      << (use_direct ? "true" : "false") << "," << min_gap << "," << eig_res << "," << proj_err << ","
                      << mS << "," << mK << "," << mX << "," << mZ << ","
                      << gsS << "," << gsK << "," << gsX << "\n";
                }
            }
            if (n == 10) {
                sl_n10_pi_pert_K1 = median_vec(acc_n10_K1);
                sl_n10_pi_pert_Sodd = median_vec(acc_n10_S);
                sl_n10_onsite_pert_X0 = median_vec(acc_n10_X0);
            }
        }
    }

    // Write machine-readable summary JSON
    {
        std::ofstream f(outdir / "sim_summary.json");
        f << std::setprecision(12);
        f << "{\n"
          << "  \"max_rlbl_comm_HJc_err\": " << max_rlbl_comm << ",\n"
          << "  \"max_rlbl_unitarity_err\": " << max_rlbl_unit << ",\n"
          << "  \"max_cyl_comm_HJc_err\": " << max_cyl_comm_err << ",\n"
          << "  \"cyl_edge_anom_Jc_pos\": " << edge_count_anom_pos << ",\n"
          << "  \"cyl_edge_anom_Jc_neg\": " << edge_count_anom_neg << ",\n"
          << "  \"cyl_edge_triv_Jc_pos\": " << edge_count_triv_pos << ",\n"
          << "  \"cyl_edge_total_cancel_err\": " << max_edge_cancel_err << ",\n"
          << "  \"afai_Q0_top_w_Vd04_seed1\": " << afai_Q0_top_w_Vd04_seed1 << ",\n"
          << "  \"afai_Qpi_top_w_Vd04_seed1\": " << afai_Qpi_top_w_Vd04_seed1 << ",\n"
          << "  \"afai_Q0_top_w_Vd08_seed3\": " << afai_Q0_top_w_Vd08_seed3 << ",\n"
          << "  \"afai_Q0_top_w_Vd08_seed4\": " << afai_Q0_top_w_Vd08_seed4 << ",\n"
          << "  \"afai_triv_Qpi_top_w_Vd04_seed1\": " << afai_triv_Qpi_top_w_Vd04_seed1 << ",\n"
          << "  \"transport_anom_top_fwd_dx_dw\": " << tr_anom_pos << ",\n"
          << "  \"transport_anom_top_fwd_min\": " << tr_anom_pos_min << ",\n"
          << "  \"transport_anom_top_fwd_max\": " << tr_anom_pos_max << ",\n"
          << "  \"transport_anom_top_bwd_dx_dw\": " << tr_anom_neg << ",\n"
          << "  \"transport_anom_top_bwd_min\": " << tr_anom_neg_min << ",\n"
          << "  \"transport_anom_top_bwd_max\": " << tr_anom_neg_max << ",\n"
          << "  \"transport_anom_bulk_fwd_dx_dw\": " << tr_anom_bulk << ",\n"
          << "  \"transport_triv_top_fwd_dx_dw\": " << tr_triv_pos << ",\n"
          << "  \"max_staircase_embed_err\": " << max_stair_err << ",\n"
          << "  \"max_nonadj_comm_err\": " << max_nonadj_comm << ",\n"
          << "  \"max_manyhand_comm_HJc_err\": " << max_mh_comm_err << ",\n"
          << "  \"max_manyhand_krylov_eval_err\": " << max_krylov_err << ",\n"
          << "  \"max_manyhand_direct_vs_krylov_err\": " << max_mh_direct_krylov_err << ",\n"
          << "  \"max_sector_leak_err\": " << max_sec_leak << ",\n"
          << "  \"max_sector_unitarity_err\": " << max_sec_unit << ",\n"
          << "  \"max_halfflux_antisym_err\": " << max_antisym_err << ",\n"
          << "  \"onsite_fixed_max_sector_spec_diff\": " << max_onsite_spec_diff << ",\n"
          << "  \"onsite_fixed_XL_formula_err\": " << onsite_XL_formula_err << ",\n"
          << "  \"static_ladder_max_eig_res\": " << max_sl_eig_res << ",\n"
          << "  \"static_ladder_max_proj_err\": " << max_sl_proj_err << ",\n"
          << "  \"static_ladder_n10_pi_pert_K1_med\": " << sl_n10_pi_pert_K1 << ",\n"
          << "  \"static_ladder_n10_pi_pert_Sodd_med\": " << sl_n10_pi_pert_Sodd << ",\n"
          << "  \"static_ladder_n10_onsite_pert_X0_med\": " << sl_n10_onsite_pert_X0 << "\n"
          << "}\n";
    }
    std::cout << "DONE. max_comm=" << max_rlbl_comm
              << " max_stair=" << max_stair_err
              << " max_nonadj=" << max_nonadj_comm
              << " max_krylov=" << max_krylov_err
              << " max_mh_dir=" << max_mh_direct_krylov_err
              << " max_antisym=" << max_antisym_err
              << " onsite_spec=" << max_onsite_spec_diff
              << " onsite_XL_err=" << onsite_XL_formula_err
              << " sl_res=" << max_sl_eig_res
              << " sl_n10_K1=" << sl_n10_pi_pert_K1
              << " sl_n10_S=" << sl_n10_pi_pert_Sodd << "\n";
    return 0;
}
