// dqlct_transform.cpp — O(N²) naive + O(N log N) Bluestein Fast-DQLCT
#include "dqlct_transform.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace dqlct {

static ABCDMatrix lookup_matrix(const std::string& t) {
    auto m = create_standard_matrices();
    auto it = m.find(t);
    if (it == m.end()) throw std::invalid_argument("Unknown matrix: " + t);
    return it->second;
}

// ── Constructors ────────────────────────────────────────────────────────────

QLCT1D::QLCT1D(std::size_t N, double a, double b, double c, double d, double dt)
    : N_(N), a_(a), b_(b), c_(c), d_(d), dt_(dt)
{
    if (N == 0 || !std::isfinite(dt) || dt <= 0 ||
        !std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) || !std::isfinite(d))
        throw std::invalid_argument("Invalid DQLCT size or parameters");
    double det = a_*d_ - b_*c_;
    if (std::fabs(det - 1.0) > 1e-10)
        throw std::invalid_argument("Matrix not unimodular, det=" + std::to_string(det));
    if (std::fabs(b_) < 1e-14)
        throw std::invalid_argument("b must be non-zero");

    du_ = TWO_PI * b_ / (static_cast<double>(N_) * dt_);
    norm_factor_ = 1.0 / std::sqrt(static_cast<double>(N_));

    precompute_direct_tables();
    precompute_bluestein_tables();
    allocate_work_buffers();

#ifndef NDEBUG
    std::cout << "QLCT1D [N=" << N_ << ", matrix=[[" << a_ << "," << b_
              << "],[" << c_ << "," << d_ << "]], Bluestein M=" << M_ << "]\n";
#endif
}

QLCT1D::QLCT1D(std::size_t N, const std::string& matrix_type, double dt)
    : QLCT1D(N, lookup_matrix(matrix_type).a, lookup_matrix(matrix_type).b,
             lookup_matrix(matrix_type).c, lookup_matrix(matrix_type).d, dt) {}

// ── Direct tables (for O(N²) reference) ─────────────────────────────────────

void QLCT1D::precompute_direct_tables() {
    chirp_in_.resize(N_); twiddle_base_.resize(N_); chirp_out_.resize(N_);
    double dt2 = dt_*dt_, du2 = du_*du_, inv2b = 1.0/(2.0*b_), invN = 1.0/double(N_);
    for (std::size_t n = 0; n < N_; ++n) {
        double nd = double(n);
        chirp_in_[n] = a_*nd*nd*dt2*inv2b;
        twiddle_base_[n] = -TWO_PI*nd*invN;
    }
    for (std::size_t m = 0; m < N_; ++m) {
        double md = double(m);
        chirp_out_[m] = d_*md*md*du2*inv2b;
    }
}

// ── Bluestein precomputation ────────────────────────────────────────────────

void QLCT1D::precompute_bluestein_tables() {
    M_ = next_pow2(2*N_ - 1);
    fft_plan_ = FFTPlan(M_);
    double invN = 1.0/double(N_), piInvN = PI*invN;

    // Pre/post chirp tables for forward: total_n = chirp_in[n] - π·n²/N
    fwd_pre_cos_.resize(N_); fwd_pre_sin_.resize(N_);
    fwd_post_cos_.resize(N_); fwd_post_sin_.resize(N_);
    for (std::size_t n = 0; n < N_; ++n) {
        double phase = chirp_in_[n] - piInvN*double(n)*double(n);
        fast_sincos(phase, fwd_pre_sin_[n], fwd_pre_cos_[n]);
    }
    for (std::size_t m = 0; m < N_; ++m) {
        double phase = chirp_out_[m] - piInvN*double(m)*double(m);
        fast_sincos(phase, fwd_post_sin_[m], fwd_post_cos_[m]);
    }

    // For inverse: phase is -φ(n,m) = -chirp_in[n] + 2πmn/N - chirp_out[m]
    // Bluestein on 2πmn/N: pre-chirp is on input m, post-chirp is on output n
    // Pre-chirp (applied to input spectrum[m]): -chirp_out[m] + πm²/N
    // Post-chirp (applied to output[n]):        -chirp_in[n]  + πn²/N
    // Convolution chirp: -π(m-n)²/N  (negated sign)
    inv_pre_cos_.resize(N_); inv_pre_sin_.resize(N_);
    inv_post_cos_.resize(N_); inv_post_sin_.resize(N_);
    for (std::size_t m = 0; m < N_; ++m) {
        double phase = -chirp_out_[m] + piInvN*double(m)*double(m);
        fast_sincos(phase, inv_pre_sin_[m], inv_pre_cos_[m]);
    }
    for (std::size_t n = 0; n < N_; ++n) {
        double phase = -chirp_in_[n] + piInvN*double(n)*double(n);
        fast_sincos(phase, inv_post_sin_[n], inv_post_cos_[n]);
    }

    // Bluestein chirp sequence W[k] = exp_j(π·k²/N) for k = -(N-1)..N-1
    // Padded into length-M circular buffer then FFT'd
    // cos_W[k] and sin_W[k] where k² is symmetric
    auto build_chirp_fft = [&](double sign, AlignedVector<double>& cos_fft,
                                AlignedVector<double>& sin_fft) {
        std::vector<double> cpad(2*M_, 0.0), spad(2*M_, 0.0);
        // k = 0..N-1
        for (std::size_t k = 0; k < N_; ++k) {
            double phase = sign * piInvN * double(k)*double(k);
            double s, c; fast_sincos(phase, s, c);
            cpad[2*k] = c; spad[2*k] = s;
        }
        // k = -(N-1)..(-1)  →  mapped to M-k
        for (std::size_t k = 1; k < N_; ++k) {
            double phase = sign * piInvN * double(k)*double(k);
            double s, c; fast_sincos(phase, s, c);
            cpad[2*(M_-k)] = c; spad[2*(M_-k)] = s;
        }
        cos_fft.resize(2*M_); sin_fft.resize(2*M_);
        std::memcpy(cos_fft.data(), cpad.data(), 2*M_*sizeof(double));
        std::memcpy(sin_fft.data(), spad.data(), 2*M_*sizeof(double));
        fft_plan_.forward(cos_fft.data());
        fft_plan_.forward(sin_fft.data());
    };

    build_chirp_fft(1.0, chirp_cos_fft_, chirp_sin_fft_);
    build_chirp_fft(-1.0, chirp_cos_fft_inv_, chirp_sin_fft_inv_);
}

void QLCT1D::allocate_work_buffers() {
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    thread_bufs_.resize(static_cast<std::size_t>(nt));
    for (auto& wb : thread_bufs_) {
        wb.pad_a.resize(M_, 0.0);   wb.pad_b.resize(M_, 0.0);
        wb.fft_a.resize(2*M_, 0.0); wb.fft_b.resize(2*M_, 0.0);
        wb.work.resize(2*M_, 0.0);
        wb.out_a.resize(2*M_, 0.0); wb.out_b.resize(2*M_, 0.0);
        wb.ifft_a.resize(M_, 0.0);  wb.ifft_b.resize(M_, 0.0);
    }
}

QLCT1D::WorkBuf& QLCT1D::get_work_buf() const {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    return thread_bufs_[static_cast<std::size_t>(tid)];
}

// ── Bluestein core ──────────────────────────────────────────────────────────

QuaternionArray QLCT1D::bluestein_transform(
    const QuaternionArray& input,
    const double* pre_cos, const double* pre_sin,
    const double* post_cos, const double* post_sin,
    const double* cw_fft, const double* sw_fft) const
{
    if (input.size() != N_) throw std::invalid_argument("DQLCT input size mismatch");
    auto& wb = get_work_buf();
    const std::size_t N = N_, M = M_;

    // Step 1: Pre-chirp multiply → h[n] = input[n] * exp_j(pre_phase[n])
    // Using specialized 8-mul kernel: q * (cos, 0, sin, 0)
    // Then split into h_w, h_x, h_y, h_z and zero-pad to M

    // We pair (w,y) and (x,z) for two-for-one FFT
    auto& pad_wy_w = wb.pad_a;  // will hold h_w, zero-padded
    auto& pad_wy_y = wb.pad_b;  // will hold h_y, zero-padded
    std::memset(pad_wy_w.data(), 0, M*sizeof(double));
    std::memset(pad_wy_y.data(), 0, M*sizeof(double));

    const double *iw = input.w(), *ix = input.x(), *iy = input.y(), *iz = input.z();

    for (std::size_t n = 0; n < N; ++n) {
        double c = pre_cos[n], s = pre_sin[n];
        double qw = iw[n], qy = iy[n];
        pad_wy_w[n] =  qw*c - qy*s;   // h_w
        pad_wy_y[n] =  qw*s + qy*c;   // h_y
    }

    // Step 2: FFT pair (h_w, h_y) using two-for-one
    auto& Hw = wb.fft_a;  // complex interleaved, 2*M
    auto& Hy = wb.fft_b;
    fft_plan_.forward_two_real(pad_wy_w.data(), pad_wy_y.data(),
                               wb.work.data(), Hw.data(), Hy.data());

    // Now do (h_x, h_z)
    auto& pad_xz_x = wb.pad_a;
    auto& pad_xz_z = wb.pad_b;
    std::memset(pad_xz_x.data(), 0, M*sizeof(double));
    std::memset(pad_xz_z.data(), 0, M*sizeof(double));

    for (std::size_t n = 0; n < N; ++n) {
        double c = pre_cos[n], s = pre_sin[n];
        double qx = ix[n], qz = iz[n];
        pad_xz_x[n] =  qx*c - qz*s;   // h_x
        pad_xz_z[n] = qx*s + qz*c;   // h_z
    }

    auto& Hx = wb.out_a;
    auto& Hz = wb.out_b;
    fft_plan_.forward_two_real(pad_xz_x.data(), pad_xz_z.data(),
                               wb.work.data(), Hx.data(), Hz.data());

    // Step 3: Pointwise complex multiply in frequency domain
    // out_w = Hw·CW - Hy·SW,  out_y = Hw·SW + Hy·CW
    // out_x = Hx·CW - Hz·SW,  out_z = Hx·SW + Hz·CW
    auto& Ow = wb.fft_a;  // reuse buffers
    auto& Oy = wb.fft_b;

    for (std::size_t k = 0; k < M; ++k) {
        double hw_r = Hw[2*k], hw_i = Hw[2*k+1];  // Load before overwriting the shared buffers.
        double hy_r = Hy[2*k], hy_i = Hy[2*k+1];
        double cw_r = cw_fft[2*k], cw_i = cw_fft[2*k+1];
        double sw_r = sw_fft[2*k], sw_i = sw_fft[2*k+1];

        // Hw·CW
        double t1r, t1i; cmul(hw_r, hw_i, cw_r, cw_i, t1r, t1i);
        // Hy·SW
        double t2r, t2i; cmul(hy_r, hy_i, sw_r, sw_i, t2r, t2i);
        Ow[2*k]   = t1r - t2r;
        Ow[2*k+1] = t1i - t2i;
        // Hw·SW
        double t3r, t3i; cmul(hw_r, hw_i, sw_r, sw_i, t3r, t3i);
        // Hy·CW
        double t4r, t4i; cmul(hy_r, hy_i, cw_r, cw_i, t4r, t4i);
        Oy[2*k]   = t3r + t4r;
        Oy[2*k+1] = t3i + t4i;
    }

    // We need Hx, Hz still intact for out_x, out_z
    auto& Ox = wb.out_a;  // reuse
    auto& Oz = wb.out_b;

    // Hx/Hz remain intact in out_a/out_b. Load each bin before reusing it.

    for (std::size_t k = 0; k < M; ++k) {
        double hx_r = Hx[2*k], hx_i = Hx[2*k+1];
        double hz_r = Hz[2*k], hz_i = Hz[2*k+1];
        double cw_r = cw_fft[2*k], cw_i = cw_fft[2*k+1];
        double sw_r = sw_fft[2*k], sw_i = sw_fft[2*k+1];

        double t1r, t1i; cmul(hx_r, hx_i, cw_r, cw_i, t1r, t1i);
        double t2r, t2i; cmul(hz_r, hz_i, sw_r, sw_i, t2r, t2i);
        Ox[2*k]   = t1r - t2r;
        Ox[2*k+1] = t1i - t2i;

        double t3r, t3i; cmul(hx_r, hx_i, sw_r, sw_i, t3r, t3i);
        double t4r, t4i; cmul(hz_r, hz_i, cw_r, cw_i, t4r, t4i);
        Oz[2*k]   = t3r + t4r;
        Oz[2*k+1] = t3i + t4i;
    }

    // Step 4: Inverse FFTs using two-for-one
    // IFFT pair (Ow, Oy) → time-domain out_w, out_y
    fft_plan_.inverse_two_real(Ow.data(), Oy.data(), wb.work.data(),
                               wb.pad_a.data(), wb.pad_b.data());
    // pad_a now has out_w (time), pad_b has out_y (time)

    // IFFT pair (Ox, Oz) → out_x, out_z
    fft_plan_.inverse_two_real(Ox.data(), Oz.data(), wb.work.data(),
                               wb.ifft_a.data(), wb.ifft_b.data());
    // inverse_two_real writes M real values; retain the first N below.

    // But wait - Ox/Oz are 2*M (complex interleaved), and inverse_two_real needs
    // frequency-domain inputs of size 2*M. The output a_out/b_out should be M each.
    // ifft_a is M elements — but inverse_two_real's a_out needs M elements. OK, that works IF
    // inverse_two_real writes exactly M elements. Let me check: yes, it extracts Re and Im of
    // the M-point complex IFFT, so M real values each. Good.

    // Step 5: Post-chirp multiply + scaling
    QuaternionArray result(N);
    double* rw = result.w(); double* rx = result.x();
    double* ry = result.y(); double* rz = result.z();

    // The valid convolution result is at index (N-1) of the zero-padded output.
    // Actually for our Bluestein setup: the convolution output at index m corresponds
    // to the sum Σ_n h[n]·W[m-n]. With h padded at [0..N-1] and W at [0..N-1]∪[M-N+1..M-1],
    // the valid linear convolution outputs are at indices [0..N-1].
    const double* ow = wb.pad_a.data();  // out_w time domain
    const double* oy = wb.pad_b.data();  // out_y time domain
    const double* ox = wb.ifft_a.data(); // out_x time domain
    const double* oz = wb.ifft_b.data(); // out_z time domain

    for (std::size_t m = 0; m < N; ++m) {
        double c = post_cos[m], s = post_sin[m];
        double tw = ow[m], tx = ox[m], ty = oy[m], tz = oz[m];
        rw[m] = norm_factor_ * ( tw*c - ty*s);
        rx[m] = norm_factor_ * ( tx*c - tz*s);
        ry[m] = norm_factor_ * ( tw*s + ty*c);
        rz[m] = norm_factor_ * (tx*s + tz*c);
    }

    return result;
}

// ── Public API ──────────────────────────────────────────────────────────────

QuaternionArray QLCT1D::direct_transform(const QuaternionArray& signal) const {
    return bluestein_transform(signal,
        fwd_pre_cos_.data(), fwd_pre_sin_.data(),
        fwd_post_cos_.data(), fwd_post_sin_.data(),
        chirp_cos_fft_.data(), chirp_sin_fft_.data());
}

QuaternionArray QLCT1D::inverse_transform(const QuaternionArray& spectrum) const {
    return bluestein_transform(spectrum,
        inv_pre_cos_.data(), inv_pre_sin_.data(),
        inv_post_cos_.data(), inv_post_sin_.data(),
        chirp_cos_fft_inv_.data(), chirp_sin_fft_inv_.data());
}

// ── O(N²) Reference ────────────────────────────────────────────────────────

QuaternionArray QLCT1D::direct_transform_naive(const QuaternionArray& signal) const {
    QuaternionArray result(N_);
    const double *iw=signal.w(), *ix=signal.x(), *iy=signal.y(), *iz=signal.z();
    double *ow=result.w(), *ox=result.x(), *oy=result.y(), *oz=result.z();

    #pragma omp parallel for schedule(static)
    for (std::size_t m = 0; m < N_; ++m) {
        double aw=0,ax=0,ay=0,az=0, md=double(m), cm=chirp_out_[m];
        for (std::size_t n = 0; n < N_; ++n) {
            double phase = chirp_in_[n] + md*twiddle_base_[n] + cm;
            double s,c; fast_sincos(phase, s, c);
            double qw=iw[n],qx=ix[n],qy=iy[n],qz=iz[n];
            aw += qw*c - qy*s; ax += qx*c - qz*s;
            ay += qw*s + qy*c; az += qx*s + qz*c;
        }
        ow[m]=norm_factor_*aw; ox[m]=norm_factor_*ax;
        oy[m]=norm_factor_*ay; oz[m]=norm_factor_*az;
    }
    return result;
}

QuaternionArray QLCT1D::inverse_transform_naive(const QuaternionArray& spectrum) const {
    QuaternionArray result(N_);
    const double *iw=spectrum.w(), *ix=spectrum.x(), *iy=spectrum.y(), *iz=spectrum.z();
    double *ow=result.w(), *ox=result.x(), *oy=result.y(), *oz=result.z();

    #pragma omp parallel for schedule(static)
    for (std::size_t n = 0; n < N_; ++n) {
        double aw=0,ax=0,ay=0,az=0, cn=chirp_in_[n];
        for (std::size_t m = 0; m < N_; ++m) {
            double phase = -(cn + double(m)*twiddle_base_[n] + chirp_out_[m]);
            double s,c; fast_sincos(phase, s, c);
            double qw=iw[m],qx=ix[m],qy=iy[m],qz=iz[m];
            aw += qw*c - qy*s; ax += qx*c - qz*s;
            ay += qw*s + qy*c; az += qx*s + qz*c;
        }
        ow[n]=norm_factor_*aw; ox[n]=norm_factor_*ax;
        oy[n]=norm_factor_*ay; oz[n]=norm_factor_*az;
    }
    return result;
}

// ── Validation suite ────────────────────────────────────────────────────────

void test_energy_conservation(const QLCT1D& qlct, const QuaternionArray& signal,
                              double& E_in, double& E_out, double& error) {
    auto spectrum = qlct.direct_transform(signal);
    E_in = signal.total_energy(); E_out = spectrum.total_energy();
    error = std::fabs(E_in - E_out) / (E_in + 1e-20);
}

void test_reconstruction(const QLCT1D& qlct, const QuaternionArray& signal,
                         QuaternionArray& reconstructed, double& mean_error, double& max_error) {
    auto spectrum = qlct.direct_transform(signal);
    reconstructed = qlct.inverse_transform(spectrum);
    std::size_t N = signal.size(); double sum_err = 0.0; max_error = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double err = (signal[i] - reconstructed[i]).norm();
        sum_err += err; if (err > max_error) max_error = err;
    }
    mean_error = sum_err / double(N);
}

double test_linearity(const QLCT1D& qlct, const QuaternionArray& s1,
                      const QuaternionArray& s2, double alpha, double beta) {
    std::size_t N = s1.size();
    QuaternionArray combined(N);
    for (std::size_t i = 0; i < N; ++i) combined.set(i, alpha*s1[i] + beta*s2[i]);
    auto Fc = qlct.direct_transform(combined);
    auto F1 = qlct.direct_transform(s1), F2 = qlct.direct_transform(s2);
    double sum = 0.0;
    for (std::size_t i = 0; i < N; ++i) sum += (Fc[i] - (alpha*F1[i] + beta*F2[i])).norm();
    return sum / double(N);
}

ValidationResults validate_dqlct(const QLCT1D& qlct, const QuaternionArray& ts) {
    ValidationResults r;
    std::cout << "\n" << std::string(60,'=') << "\nDQLCT VALIDATION SUITE\n" << std::string(60,'=') << "\n";

    std::cout << "\n1. Energy Conservation\n";
    test_energy_conservation(qlct, ts, r.energy_in, r.energy_out, r.energy_error);
    std::cout << "   In=" << r.energy_in << " Out=" << r.energy_out << " Err=" << r.energy_error << "\n";
    std::cout << (r.energy_error < 1e-12 ? "   ✓ PASS\n" : r.energy_error < 1e-6 ? "   ⚠ WARN\n" : "   ✗ FAIL\n");

    std::cout << "\n2. Reconstruction\n";
    QuaternionArray recon(0);
    test_reconstruction(qlct, ts, recon, r.recon_mean_error, r.recon_max_error);
    std::cout << "   Mean=" << r.recon_mean_error << " Max=" << r.recon_max_error << "\n";
    std::cout << (r.recon_max_error < 1e-10 ? "   ✓ PASS\n" : r.recon_max_error < 1e-6 ? "   ⚠ WARN\n" : "   ✗ FAIL\n");

    std::cout << "\n3. Linearity\n";
    QuaternionArray s2(ts.size());
    for (std::size_t i = 0; i < ts.size(); ++i) s2.set(i, 1.0, 1.0, 0.0, 0.0);
    r.linearity_error = test_linearity(qlct, ts, s2);
    std::cout << "   Err=" << r.linearity_error << "\n";
    std::cout << (r.linearity_error < 1e-10 ? "   ✓ PASS\n" : r.linearity_error < 1e-6 ? "   ⚠ WARN\n" : "   ✗ FAIL\n");

    r.tests_passed = (r.energy_error<1e-6?1:0) + (r.recon_max_error<1e-6?1:0) + (r.linearity_error<1e-6?1:0);
    std::cout << "\n" << std::string(60,'=') << "\nTests passed: " << r.tests_passed << "/3\n";
    if (r.tests_passed==3) std::cout << "✓ ALL PASSED\n";
    std::cout << std::string(60,'=') << "\n";
    return r;
}

} // namespace dqlct
