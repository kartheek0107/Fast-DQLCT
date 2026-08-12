#pragma once
// =============================================================================
// sonic_boom_pipeline.hpp — Complete DQLCT Sonic Boom Processing Pipeline
//
// Generates or accepts noisy sensor pairs, calls denoise_pair for shared chirp
// selection and local joint-energy shrinkage, then scores reconstruction/TDOA.
// Processing uses the whole zero-padded record, without framing or overlap-add.
// =============================================================================

#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "adaptive_denoiser.hpp"
#include "bivariate_encoder.hpp"
#include "boom_generator.hpp"
#include "dqlct_transform.hpp"
#include "metrics.hpp"
#include "noise_mixer.hpp"
#include "quaternion.hpp"
#include "simd_math.hpp"
#include "soft_threshold.hpp"
#include "spectral_distance.hpp"
#include "tdoa_estimator.hpp"

namespace dqlct {

// ── Pipeline result ─────────────────────────────────────────────────────────

struct SonicBoomResult {
    // Input signals
    std::vector<double> ps1_clean, ps2_clean;
    std::vector<double> ps1_noisy, ps2_noisy;
    double input_snr_db = 0.0;

    // Denoised output
    std::vector<double> ps1_denoised, ps2_denoised;

    // TDOA results
    double tdoa_ground_truth = 0.0;
    double tdoa_noisy = 0.0;
    double tdoa_denoised = 0.0;

    // Quality metrics
    double chirp_beta = 0.0;
    double rmse = 0.0;
    double spectral_entropy = 0.0;
    double energy_compaction = 0.0;
    double tdoa_error = 0.0;
    double peak_prominence = 0.0;
};

// ── SonicBoomPipeline ───────────────────────────────────────────────────────

class SonicBoomPipeline {
public:
    SonicBoomPipeline(std::size_t /*frame_len*/ = 512, double sample_rate = 16000.0)
        : sample_rate_(sample_rate) {}

    /// Full pipeline: generate boom → add noise → encode → DQLCT → threshold → reconstruct
    [[nodiscard]] SonicBoomResult process(
        const BoomParams& boom_params,
        double snr_db,
        uint64_t noise_seed = 42) const
    {
        SonicBoomResult result;
        NoiseMixer mixer;

        // ── Stage 1: Data Preparation ───────────────────────────────────────
        auto [ps1, ps2] = BoomGenerator::generate_station_pair(boom_params);
        result.ps1_clean = ps1;
        result.ps2_clean = ps2;
        result.input_snr_db = snr_db;
        result.tdoa_ground_truth = boom_params.station_delay_samples;

        // Add noise at specified SNR
        auto noise1 = mixer.generate_white_noise(ps1.size(), noise_seed);
        auto noise2 = mixer.generate_white_noise(ps2.size(), noise_seed + 1);
        result.ps1_noisy = mixer.mix(ps1.data(), noise1.data(), ps1.size(), snr_db);
        result.ps2_noisy = mixer.mix(ps2.data(), noise2.data(), ps2.size(), snr_db);

        return process_core(ps1, ps2, result.ps1_noisy, result.ps2_noisy,
                           snr_db, boom_params.station_delay_samples, result);
    }

    /// Process with pre-generated noisy signals (for fair baseline comparison)
    [[nodiscard]] SonicBoomResult process_noisy(
        const double* ps1_clean, const double* ps2_clean,
        const double* ps1_noisy, const double* ps2_noisy,
        std::size_t n, double snr_db, double tdoa_gt) const
    {
        SonicBoomResult result;
        result.ps1_clean.assign(ps1_clean, ps1_clean + n);
        result.ps2_clean.assign(ps2_clean, ps2_clean + n);
        result.ps1_noisy.assign(ps1_noisy, ps1_noisy + n);
        result.ps2_noisy.assign(ps2_noisy, ps2_noisy + n);
        result.input_snr_db = snr_db;
        result.tdoa_ground_truth = tdoa_gt;

        return process_core(result.ps1_clean, result.ps2_clean,
                           result.ps1_noisy, result.ps2_noisy,
                           snr_db, tdoa_gt, result);
    }

    [[nodiscard]] double sample_rate() const noexcept { return sample_rate_; }

private:
    double sample_rate_;

    SonicBoomResult& process_core(
        const std::vector<double>& ps1_clean,
        [[maybe_unused]] const std::vector<double>& ps2_clean,
        const std::vector<double>& ps1_noisy,
        const std::vector<double>& ps2_noisy,
        double /*snr_db*/, double tdoa_gt,
        SonicBoomResult& result) const
    {
        std::size_t n = std::min(ps1_noisy.size(), ps2_noisy.size());
        auto denoised=denoise_pair(ps1_noisy.data(),ps2_noisy.data(),n);
        result.ps1_denoised=std::move(denoised.first);
        result.ps2_denoised=std::move(denoised.second);
        result.chirp_beta=denoised.chirp_beta;

        // ── Compute metrics ─────────────────────────────────────────────────
        result.rmse = metrics::rmse(ps1_clean.data(), result.ps1_denoised.data(), n);

        // Spectral entropy: compute from denoised signal power spectrum
        // (matches baseline computation and avoids zero-padding inflation)
        auto ps_denoised = compute_power_spectrum(result.ps1_denoised.data(), n);
        result.spectral_entropy = metrics::spectral_entropy(
            ps_denoised.data(), ps_denoised.size());

        // TDOA estimation
        TDOAEstimator tdoa_est(n);
        auto tdoa_noisy = tdoa_est.estimate(
            ps1_noisy.data(), ps2_noisy.data(), n, sample_rate_);
        result.tdoa_noisy = tdoa_noisy.delay_samples;

        auto tdoa_clean = tdoa_est.estimate(
            result.ps1_denoised.data(), result.ps2_denoised.data(), n, sample_rate_);
        result.tdoa_denoised = tdoa_clean.delay_samples;
        result.tdoa_error = std::fabs(result.tdoa_denoised - tdoa_gt);
        result.peak_prominence = tdoa_clean.peak_prominence;

        return result;
    }
};

} // namespace dqlct
