#pragma once
// =============================================================================
// baselines/vmd.hpp — Variational Mode Decomposition baseline
//
// ADMM in frequency domain: single FFT pair per iteration, element-wise updates.
// Denoising via mode selection (retain dominant modes, discard noise modes).
// =============================================================================

#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include "../fft_engine.hpp"
#include "../simd_math.hpp"

namespace dqlct {
namespace baselines {

class VMDDenoise {
public:
    /// @param K        Number of modes to decompose
    /// @param alpha    Bandwidth constraint (higher = narrower modes)
    /// @param max_iter Maximum ADMM iterations
    /// @param tol      Convergence tolerance
    VMDDenoise(int K = 4, double alpha = 2000.0, int max_iter = 200, double tol = 1e-7)
        : K_(K), alpha_(alpha), max_iter_(max_iter), tol_(tol) {}

    [[nodiscard]] std::vector<double> denoise(
        const double* signal, std::size_t n, int modes_to_keep = -1) const
    {
        if (modes_to_keep < 0) modes_to_keep = K_ / 2 + 1;

        std::size_t N = 1;
        while (N < n) N <<= 1;

        FFTPlan plan(N);

        // Compute FFT of signal
        std::vector<double> f_hat(2 * N, 0.0);
        for (std::size_t i = 0; i < n; ++i) f_hat[2 * i] = signal[i];
        plan.forward(f_hat.data());

        // Frequency axis
        std::vector<double> freq(N);
        for (std::size_t k = 0; k < N; ++k) {
            freq[k] = static_cast<double>(k) / static_cast<double>(N);
            if (freq[k] > 0.5) freq[k] -= 1.0;
        }

        // Initialize modes and center frequencies
        int K = K_;
        std::vector<std::vector<double>> u_hat(static_cast<std::size_t>(K), std::vector<double>(2 * N, 0.0));
        std::vector<double> omega(static_cast<std::size_t>(K));
        for (int k = 0; k < K; ++k)
            omega[static_cast<std::size_t>(k)] = 0.5 * (static_cast<double>(k) + 1.0) / static_cast<double>(K);

        // Lagrange multiplier
        std::vector<double> lambda_hat(2 * N, 0.0);

        // ADMM iterations
        for (int iter = 0; iter < max_iter_; ++iter) {
            double prev_energy = 0.0;

            for (int k = 0; k < K; ++k) {
                auto ki = static_cast<std::size_t>(k);

                // Sum of all other modes
                std::vector<double> sum_other(2 * N, 0.0);
                for (int j = 0; j < K; ++j) {
                    if (j == k) continue;
                    auto ji = static_cast<std::size_t>(j);
                    for (std::size_t i = 0; i < 2 * N; ++i)
                        sum_other[i] += u_hat[ji][i];
                }

                // Update mode k in frequency domain
                for (std::size_t i = 0; i < N; ++i) {
                    double diff_f = freq[i] - omega[ki];
                    double denom = 1.0 + 2.0 * alpha_ * diff_f * diff_f;
                    double inv_d = 1.0 / denom;

                    double num_re = f_hat[2*i]   - sum_other[2*i]   + lambda_hat[2*i]   * 0.5;
                    double num_im = f_hat[2*i+1] - sum_other[2*i+1] + lambda_hat[2*i+1] * 0.5;

                    u_hat[ki][2*i]   = num_re * inv_d;
                    u_hat[ki][2*i+1] = num_im * inv_d;
                }

                // Update center frequency
                double num = 0.0, den = 0.0;
                for (std::size_t i = 0; i < N; ++i) {
                    double power = u_hat[ki][2*i]*u_hat[ki][2*i] + u_hat[ki][2*i+1]*u_hat[ki][2*i+1];
                    num += std::fabs(freq[i]) * power;
                    den += power;
                }
                if (den > 1e-30) omega[ki] = num / den;
            }

            // Update Lagrange multiplier
            double energy = 0.0;
            for (std::size_t i = 0; i < 2 * N; ++i) {
                double sum_modes = 0.0;
                for (int k = 0; k < K; ++k)
                    sum_modes += u_hat[static_cast<std::size_t>(k)][i];
                lambda_hat[i] += 0.5 * (f_hat[i] - sum_modes);
                double diff = f_hat[i] - sum_modes;
                energy += diff * diff;
            }

            // Convergence check
            if (iter > 0 && std::fabs(energy - prev_energy) / (energy + 1e-30) < tol_)
                break;
            prev_energy = energy;
        }

        // Sort modes by energy (largest first)
        std::vector<std::pair<double, int>> mode_energies;
        for (int k = 0; k < K; ++k) {
            auto ki = static_cast<std::size_t>(k);
            double e = 0.0;
            for (std::size_t i = 0; i < 2*N; ++i)
                e += u_hat[ki][i] * u_hat[ki][i];
            mode_energies.push_back({e, k});
        }
        std::sort(mode_energies.begin(), mode_energies.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        // Reconstruct from top modes_to_keep modes
        std::vector<double> result_hat(2 * N, 0.0);
        for (int m = 0; m < std::min(modes_to_keep, K); ++m) {
            auto ki = static_cast<std::size_t>(mode_energies[static_cast<std::size_t>(m)].second);
            for (std::size_t i = 0; i < 2 * N; ++i)
                result_hat[i] += u_hat[ki][i];
        }

        plan.inverse(result_hat.data());

        std::vector<double> result(n);
        for (std::size_t i = 0; i < n; ++i)
            result[i] = result_hat[2 * i];

        return result;
    }

    [[nodiscard]] std::vector<double> denoise(
        const std::vector<double>& signal, int modes_to_keep = -1) const
    {
        return denoise(signal.data(), signal.size(), modes_to_keep);
    }

private:
    int K_;
    double alpha_;
    int max_iter_;
    double tol_;
};

} // namespace baselines
} // namespace dqlct
