// Host-side frame algebra of the interaction-picture step (ip_step.cuh): free evolution of the frame, new natural-orbital frame,
// partial rotation. Compiled with g++ and Eigen (Eigen/ and unsupported/Eigen/), linked to pathtube_gpu.cu.
// All matrices row-major L x L, L = 2*Ls spin orbitals, spin-orbital index so(site, sp) = sp*Ls + site.
// Frame convention (same as the engine): b_i = sum_q C(i,q) a_q, i.e. column q of C = site coefficients of orbital q.
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <unsupported/Eigen/MatrixFunctions>
#include <complex>
#include <vector>

using cd = std::complex<double>;
using MatC = Eigen::Matrix<cd, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Mat = Eigen::MatrixXcd;

// kinetic-only evolution moves the frame and leaves determinants unchanged: C <- exp(-i tsite tau) C
void fh_free_frame(int L, const cd *tsite, double tau, cd *C) {
    Eigen::Map<const MatC> T(tsite, L, L); Eigen::Map<MatC> Cm(C, L, L);
    Mat Tm = T; Eigen::SelfAdjointEigenSolver<Mat> es(Tm);
    Mat U = es.eigenvectors() * (es.eigenvalues().cast<cd>() * cd(0, -tau)).array().exp().matrix().asDiagonal()
            * es.eigenvectors().adjoint();
    Mat Cn = U * Mat(Cm); Cm = Cn;
}

// Pipek-Mezey-like localization of a column block: maximize sum |B_ik|^4 (Riemannian ascent on U(n))
static void localize_block(Mat &B, int iters) {
    int n = int(B.cols()); if (n <= 1 || iters <= 0) return;
    auto f = [](const Mat &X) { return X.cwiseAbs2().cwiseAbs2().sum(); };
    double eta = 0.1, fv = f(B);
    for (int it = 0; it < iters; ++it) {
        Mat E = (2.0 * B.cwiseAbs2()).cast<cd>().cwiseProduct(B);
        Mat A = B.adjoint() * E - E.adjoint() * B;
        if (A.norm() < 1e-10) break;
        bool ok = false;
        for (int ls = 0; ls < 20; ++ls) {
            Mat Bn = B * (eta * A).exp(); double fn = f(Bn);
            if (fn > fv) { B = Bn; fv = fn; eta *= 1.5; ok = true; break; }
            eta *= 0.5;
        }
        if (!ok) break;
    }
}

// new frame = natural orbitals of the current state; inside the occupied-type / virtual-type slot sets of each spin
// pick the basis with maximal overlap with the previous frame (Procrustes), then localize each set.
// g = frame 1-RDM <a+_p a_q> (raw), n2 = norm^2. Outputs Cn (new frame) and G = -log(C^dag Cn) (state update
// psi_new = exp(sum_pq G_pq a+_p a_q) psi_old).
void fh_frame_update(int L, int Ls, const cd *C, const cd *g, double n2, const int *occtype, int loc_iters,
                     cd *Cn_out, cd *G_out) {
    Eigen::Map<const MatC> Cm(C, L, L), gm(g, L, L);
    Mat Cfull(Cm), Cn = Mat::Zero(L, L);
    for (int sp = 0; sp < 2; ++sp) {
        int o = sp * Ls;
        Mat Cs = Cfull.block(o, o, Ls, Ls), gs = Mat(gm).block(o, o, Ls, Ls) / n2;
        Mat gsite = Cs.conjugate() * gs * Cs.transpose();
        Eigen::SelfAdjointEigenSolver<Mat> es(gsite);
        Mat Wc = es.eigenvectors().conjugate();                       // NO coefficient columns, ascending occupation
        std::vector<int> occ, vir;
        for (int k = 0; k < Ls; ++k) (occtype[o + k] ? occ : vir).push_back(k);
        int N = int(occ.size());
        Mat newS = Mat::Zero(Ls, Ls);
        auto procrustes = [&](const Mat &Asub, const std::vector<int> &slots) {
            Mat Bp(Ls, slots.size());
            for (size_t c = 0; c < slots.size(); ++c) Bp.col(c) = Cs.col(slots[c]);
            Eigen::JacobiSVD<Mat> svd(Bp.adjoint() * Asub, Eigen::ComputeFullU | Eigen::ComputeFullV);
            Mat Nw = Asub * (svd.matrixV() * svd.matrixU().adjoint());
            localize_block(Nw, loc_iters);
            for (size_t c = 0; c < slots.size(); ++c) newS.col(slots[c]) = Nw.col(c);
        };
        if (N > 0) procrustes(Wc.rightCols(N), occ);
        if (Ls - N > 0) procrustes(Wc.leftCols(Ls - N), vir);
        Cn.block(o, o, Ls, Ls) = newS;
    }
    Mat X = Cfull.adjoint() * Cn;
    Mat G = -X.log();
    Eigen::Map<MatC>(Cn_out, L, L) = Cn;
    Eigen::Map<MatC>(G_out, L, L) = G;
}

// rate-limited realignment (GCAP): rotate only the fraction f of the way to the new frame.
// G <- f G, Cn <- C exp(-f G) (since C^dag Cn = exp(-G)); the state update exp(sum G a+a) stays consistent with the frame.
void fh_partial_frame(int L, const cd *C, cd *G, double f, cd *Cn_out) {
    Eigen::Map<const MatC> Cm(C, L, L); Eigen::Map<MatC> Gm(G, L, L);
    Mat Gs = Mat(Gm) * f; Mat Cn = Mat(Cm) * (-Gs).exp();
    Gm = Gs; Eigen::Map<MatC>(Cn_out, L, L) = Cn;
}
