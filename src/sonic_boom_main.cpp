// =============================================================================
// sonic_boom_main.cpp — ICASSP 2028 Sonic Boom DQLCT Experiment Runner
//
// Runs Experiments 0-5 from the implementation plan:
//   Exp 0: Feasibility — clean booms, spectral entropy
//   Exp 1: Energy Concentration — analytical α* vs grid search
//   Exp 2: Matched scalar LCT / static QFT / adaptive DQLCT ablation
//   Exp 3: Full Denoising — 8 methods × 11 SNRs × 100 MC
//   Exp 4: TDOA Localization — σ_Δτ per method
//   Exp 5: Real-World — external recordings (if available)
// =============================================================================

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "experiment_harness.hpp"
#include "sonic_boom_pipeline.hpp"
#include "metrics.hpp"
#include "boom_generator.hpp"
#include "noise_mixer.hpp"
#include "tdoa_estimator.hpp"
#include "bivariate_encoder.hpp"
#include "parameter_estimator.hpp"
#include "soft_threshold.hpp"

#include "baselines/wavelet_shrinkage.hpp"
#include "baselines/dtcwt.hpp"
#include "baselines/vmd.hpp"
#include "baselines/stft_wiener.hpp"
#include "baselines/mwf.hpp"
#include "baselines/independent_dqlct.hpp"

using namespace dqlct;

// ── Experiment 0: Feasibility ───────────────────────────────────────────────

void run_experiment_0() {
    std::cout << "\n" << std::string(70, '=')
              << "\nEXPERIMENT 0: Feasibility — Clean Boom Spectral Analysis\n"
              << std::string(70, '=') << "\n";

    BoomParams bp;
    bp.sample_rate = 16000.0;
    bp.duration_ms = 40.0;
    bp.station_delay_samples = 17.3;

    SonicBoomPipeline pipeline(512, bp.sample_rate);

    // Generate 20 clean booms and compute spectral entropy
    metrics::WelfordVariance entropy_dqlct;

    for (int i = 0; i < 20; ++i) {
        bp.peak_pressure = 80.0 + static_cast<double>(i) * 2.0;
        auto result = pipeline.process(bp, 100.0, static_cast<uint64_t>(i));
        entropy_dqlct.update(result.spectral_entropy);
    }

    std::cout << "  DQLCT spectral entropy: mean=" << entropy_dqlct.mean()
              << " σ=" << entropy_dqlct.stddev() << "\n";

    // Compare with DTCWT and STFT baselines
    baselines::DTCWTDenoise dtcwt;
    baselines::STFTWienerDenoise stft(512);
    metrics::WelfordVariance entropy_dtcwt, entropy_stft;

    for (int i = 0; i < 20; ++i) {
        bp.peak_pressure = 80.0 + static_cast<double>(i) * 2.0;
        auto [ps1, ps2] = BoomGenerator::generate_station_pair(bp);

        auto d1 = dtcwt.denoise(ps1);
        auto ps1_power = compute_power_spectrum(d1.data(), d1.size());
        entropy_dtcwt.update(metrics::spectral_entropy(ps1_power.data(), ps1_power.size()));

        auto d2 = stft.denoise(ps1);
        auto ps2_power = compute_power_spectrum(d2.data(), d2.size());
        entropy_stft.update(metrics::spectral_entropy(ps2_power.data(), ps2_power.size()));
    }

    std::cout << "  DTCWT spectral entropy: mean=" << entropy_dtcwt.mean()
              << " σ=" << entropy_dtcwt.stddev() << "\n";
    std::cout << "  STFT  spectral entropy: mean=" << entropy_stft.mean()
              << " σ=" << entropy_stft.stddev() << "\n";

    double entropy_ratio = entropy_dqlct.mean() / entropy_dtcwt.mean();
    std::cout << "\n  → Entropy ratio (DQLCT/DTCWT): " << entropy_ratio << "\n";
    std::cout << "  → Feasibility: "
              << (entropy_ratio < 1.05 ? "GO (≤5% of DTCWT)" : "NEEDS REVIEW")
              << "\n";
}

// ── Experiment 1: Energy Concentration ──────────────────────────────────────

void run_experiment_1() {
    std::cout << "\n" << std::string(70, '=')
              << "\nEXPERIMENT 1: Energy Concentration — Analytical α* vs QFT\n"
              << std::string(70, '=') << "\n";

    BoomParams bp;
    bp.sample_rate = 16000.0;
    bp.duration_ms = 40.0;
    bp.station_delay_samples = 17.3;

    constexpr std::size_t FL = 512;
    auto [ps1, ps2] = BoomGenerator::generate_station_pair(bp);
    BivariateQuaternionEncoder encoder(FL);
    AnalyticalParameterEstimator estimator(FL);
    std::size_t n = std::min(ps1.size(), ps2.size());

    auto qsignal = encoder.encode(ps1.data(), ps2.data(), n);

    // Take first frame
    QuaternionArray frame(FL);
    std::memcpy(frame.w(), qsignal.w(), FL * sizeof(double));
    std::memcpy(frame.x(), qsignal.x(), FL * sizeof(double));
    std::memcpy(frame.y(), qsignal.y(), FL * sizeof(double));
    std::memcpy(frame.z(), qsignal.z(), FL * sizeof(double));

    // Analytical α*
    auto params = estimator.estimate(frame.w(), frame.y(), FL);
    std::cout << "  Estimated ABCD: [" << params.a << ", " << params.b
              << ", " << params.c << ", " << params.d << "]\n";

    // Compare energy compaction: adaptive vs QFT
    try {
        QLCT1D qlct_adaptive(FL, params.a, params.b, params.c, params.d);
        auto spec_adaptive = qlct_adaptive.direct_transform(frame);
        double ec_adaptive = metrics::energy_compaction(spec_adaptive, FL / 10);
        std::cout << "  Adaptive α* — 10% coefficients capture "
                  << (ec_adaptive * 100.0) << "% energy\n";
    } catch (const std::exception& e) {
        std::cout << "  Adaptive α* failed: " << e.what() << "\n";
    }

    QLCT1D qlct_qft(FL, "QFT");
    auto spec_qft = qlct_qft.direct_transform(frame);
    double ec_qft = metrics::energy_compaction(spec_qft, FL / 10);
    std::cout << "  QFT — 10% coefficients capture "
              << (ec_qft * 100.0) << "% energy\n";
}

// ── Experiment 2: Coupling Ablation ─────────────────────────────────────────

void run_experiment_2(int n_mc=100) {
    ExperimentConfig config;
    config.n_monte_carlo=n_mc;
    config.waveform="chirp";
    config.methods={"ScalarLCT","StaticQFT","DQLCT","SoftDQLCT"};
    config.output_csv="output/ablation_results.csv";
    ExperimentHarness(config).run();
}

// ── Experiment 3: Full Denoising Benchmark ──────────────────────────────────

void run_experiment_3(int n_mc = 100) {
    std::cout << "\n" << std::string(70, '=')
              << "\nEXPERIMENT 3: Full Denoising — 8 Methods × 11 SNRs × "
              << n_mc << " MC\n"
              << std::string(70, '=') << "\n";

    ExperimentConfig config;
    config.n_monte_carlo = n_mc;
    config.output_csv = "output/experiment3_results.csv";

    ExperimentHarness harness(config);
    auto results = harness.run();

    // ── Per-method summary (averaged over all SNRs) ─────────────────────────
    std::cout << "\nOverall Summary (averaged over all SNRs and " << n_mc << " MC trials):\n";
    std::cout << std::string(80, '-') << "\n";
    std::cout << "  Method          RMSE     TDOA_err   Time(ms)   95%CI_RMSE\n";
    std::cout << std::string(80, '-') << "\n";

    for (const auto& method : config.methods) {
        metrics::WelfordVariance rmse_v, tdoa_v, time_v;
        for (const auto& r : results) {
            if (r.method == method) {
                rmse_v.update(r.rmse);
                tdoa_v.update(r.tdoa_error);
                time_v.update(r.elapsed_sec * 1000.0);  // convert to ms
            }
        }
        double ci95 = 1.96 * rmse_v.stddev() / std::sqrt(static_cast<double>(rmse_v.count()));
        printf("  %-14s %8.2f  %8.3f   %8.4f   ±%.2f\n",
               method.c_str(), rmse_v.mean(), tdoa_v.mean(), time_v.mean(), ci95);
    }

    // ── Per-SNR RMSE breakdown table ────────────────────────────────────────
    std::cout << "\nPer-SNR RMSE Breakdown:\n";
    std::cout << std::string(100, '-') << "\n";
    std::cout << "  SNR(dB)  ";
    for (const auto& m : config.methods) printf("%-12s", m.c_str());
    std::cout << "\n" << std::string(100, '-') << "\n";

    for (double snr : config.snr_levels) {
        printf("  %5.1f    ", snr);
        for (const auto& method : config.methods) {
            metrics::WelfordVariance v;
            for (const auto& r : results)
                if (r.method == method && r.snr_db == snr) v.update(r.rmse);
            printf("%-12.2f", v.mean());
        }
        std::cout << "\n";
    }

    // ── Per-SNR ΔSNR breakdown ──────────────────────────────────────────────
    // ΔSNR = 10·log10(‖clean‖²/‖clean−denoised‖²) = -20·log10(RMSE/clean_rms)
    // For our booms, clean_rms ≈ peak_pressure/√2 ≈ 70.7 for 100 Pa peak
    // Simpler: ΔSNR ≈ input_SNR - 20·log10(RMSE/noise_rmse)
    // Actually, just use RMSE directly since it's the standard metric.

    // ── Per-SNR TDOA error breakdown ────────────────────────────────────────
    std::cout << "\nPer-SNR TDOA Error Breakdown:\n";
    std::cout << std::string(100, '-') << "\n";
    std::cout << "  SNR(dB)  ";
    for (const auto& m : config.methods) printf("%-12s", m.c_str());
    std::cout << "\n" << std::string(100, '-') << "\n";

    for (double snr : config.snr_levels) {
        printf("  %5.1f    ", snr);
        for (const auto& method : config.methods) {
            metrics::WelfordVariance v;
            for (const auto& r : results)
                if (r.method == method && r.snr_db == snr) v.update(r.tdoa_error);
            printf("%-12.2f", v.mean());
        }
        std::cout << "\n";
    }
}

// ── Experiment 4: TDOA Localization ─────────────────────────────────────────

void run_experiment_4() {
    std::cout << "\n" << std::string(70, '=')
              << "\nEXPERIMENT 4: TDOA Localization — σ_Δτ per Method\n"
              << std::string(70, '=') << "\n";

    BoomParams bp;
    bp.sample_rate = 16000.0;
    bp.station_delay_samples = 17.3;

    NoiseMixer mixer;
    TDOAEstimator tdoa_est;
    constexpr std::size_t FL = 512;

    std::vector<std::string> methods = {"DQLCT", "Wavelet", "DTCWT", "STFT_Wiener"};
    std::vector<double> snrs = {-10.0, -5.0, 0.0, 5.0, 10.0};

    for (double snr : snrs) {
        std::cout << "\n  SNR = " << snr << " dB:\n";
        for (const auto& method : methods) {
            metrics::WelfordVariance tdoa_var;

            for (int trial = 0; trial < 50; ++trial) {
                auto seed = static_cast<uint64_t>(trial * 1000);
                auto [ps1, ps2] = BoomGenerator::generate_station_pair(bp);
                std::size_t n = std::min(ps1.size(), ps2.size());
                auto noise1 = mixer.generate_white_noise(n, seed);
                auto noise2 = mixer.generate_white_noise(n, seed+1);
                auto noisy1 = mixer.mix(ps1.data(), noise1.data(), n, snr);
                auto noisy2 = mixer.mix(ps2.data(), noise2.data(), n, snr);

                std::vector<double> d1, d2;
                if (method == "DQLCT") {
                    SonicBoomPipeline pipe(FL, bp.sample_rate);
                    auto r = pipe.process_noisy(ps1.data(), ps2.data(),
                        noisy1.data(), noisy2.data(), n, snr, bp.station_delay_samples);
                    d1 = r.ps1_denoised; d2 = r.ps2_denoised;
                } else if (method == "Wavelet") {
                    baselines::WaveletShrinkage ws;
                    d1 = ws.denoise(noisy1); d2 = ws.denoise(noisy2);
                } else if (method == "DTCWT") {
                    baselines::DTCWTDenoise dt;
                    d1 = dt.denoise(noisy1); d2 = dt.denoise(noisy2);
                } else {
                    baselines::STFTWienerDenoise sw(FL);
                    d1 = sw.denoise(noisy1.data(), n, noise1.data(), n);
                    d2 = sw.denoise(noisy2.data(), n, noise2.data(), n);
                }

                auto tdoa = tdoa_est.estimate(d1.data(), d2.data(),
                    std::min(d1.size(), d2.size()), bp.sample_rate);
                tdoa_var.update(tdoa.delay_samples);
            }

            std::cout << "    " << method << ": μ=" << tdoa_var.mean()
                      << " σ=" << tdoa_var.stddev()
                      << " (GT=" << bp.station_delay_samples << ")\n";
        }
    }
}

// ── Verification tests ──────────────────────────────────────────────────────

void run_verification() {
    std::cout << "\n" << std::string(70, '=')
              << "\nVERIFICATION SUITE\n"
              << std::string(70, '=') << "\n";

    int passed = 0, total = 0;

    // Test 1: Round-trip DQLCT → threshold(λ=0) → IDQLCT
    {
        ++total;
        std::cout << "\n1. Round-trip (λ=0): ";
        QLCT1D qlct(512, "Fractional_45deg");
        QuaternionArray signal(512);
        for (std::size_t i = 0; i < 512; ++i) {
            double t = static_cast<double>(i) / 512.0;
            signal.set(i, std::sin(TWO_PI*50*t), std::cos(TWO_PI*30*t),
                          std::sin(TWO_PI*70*t), std::cos(TWO_PI*90*t));
        }
        auto spec = qlct.direct_transform(signal);
        SoftThreshold thresh(0.0);
        thresh.apply_inplace(spec);
        auto recon = qlct.inverse_transform(spec);
        double max_err = 0.0;
        for (std::size_t i = 0; i < 512; ++i) {
            double e = (signal[i] - recon[i]).norm();
            if (e > max_err) max_err = e;
        }
        bool ok = max_err < 1e-10;
        std::cout << (ok ? "PASS" : "FAIL") << " (max_err=" << max_err << ")\n";
        if (ok) ++passed;
    }

    // Test 2: Known-delay TDOA
    //   Use rise_time_ms=0 to get clean N-wave edges (no tanh distortion)
    //   which gives a precise cross-correlation peak.
    {
        ++total;
        std::cout << "2. Known-delay TDOA: ";
        BoomParams bp;
        bp.station_delay_samples = 17.3;
        bp.sample_rate = 16000.0;
        bp.rise_time_ms = 0.0;  // Clean edges → unbiased correlation

        auto [ps1, ps2] = BoomGenerator::generate_station_pair(bp);
        TDOAEstimator tdoa_est;
        auto tdoa = tdoa_est.estimate(ps1, ps2, bp.sample_rate);
        double err = std::fabs(tdoa.delay_samples - bp.station_delay_samples);
        bool ok = err < 1.0;
        std::cout << (ok ? "PASS" : "FAIL")
                  << " (estimated=" << tdoa.delay_samples
                  << " expected=" << bp.station_delay_samples
                  << " err=" << err << ")\n";
        if (ok) ++passed;
    }

    // Test 3: Baseline sanity (clean signal → low RMSE)
    {
        ++total;
        std::cout << "3. Baseline sanity: ";
        auto boom = BoomGenerator::generate_nwave({});
        baselines::WaveletShrinkage ws;
        auto denoised = ws.denoise(boom, 0.0);  // threshold=0 → no denoising
        double rmse_val = metrics::rmse(boom.data(), denoised.data(),
                                         std::min(boom.size(), denoised.size()));
        bool ok = rmse_val < 1.0;  // Very loose threshold
        std::cout << (ok ? "PASS" : "FAIL") << " (RMSE=" << rmse_val << ")\n";
        if (ok) ++passed;
    }

    // Test 4: Energy conservation
    {
        ++total;
        std::cout << "4. Energy conservation: ";
        QLCT1D qlct(256, "QFT");
        QuaternionArray sig(256);
        for (std::size_t i = 0; i < 256; ++i)
            sig.set(i, std::sin(TWO_PI*static_cast<double>(i)/256.0), 0.5, 0.3, 0.1);
        auto spec = qlct.direct_transform(sig);
        double e_in = sig.total_energy();
        double e_out = spec.total_energy();
        double rel_err = std::fabs(e_in - e_out) / (e_in + 1e-20);
        bool ok = rel_err < 1e-6;
        std::cout << (ok ? "PASS" : "FAIL")
                  << " (E_in=" << e_in << " E_out=" << e_out
                  << " rel_err=" << rel_err << ")\n";
        if (ok) ++passed;
    }

    // Test 5: Legacy analytical estimator returns the QFT on a pure tone.
    // The publication pipeline uses normalized concentration search instead.
    {
        ++total;
        std::cout << "5. Parameter estimator: ";
        AnalyticalParameterEstimator est(512);

        // A pure tone should select the Fourier matrix.
        std::vector<double> signal(512), hilbert(512);
        for (std::size_t i = 0; i < 512; ++i) {
            double t = static_cast<double>(i) / 16000.0;
            signal[i] = std::cos(TWO_PI * 100.0 * t);
            hilbert[i] = std::sin(TWO_PI * 100.0 * t);
        }

        auto params = est.estimate(signal.data(), hilbert.data(), 512);
        // Pure tone → should fall back to QFT (a=0, b=1, c=-1, d=0)
        bool is_qft = (params.a == 0.0 && params.b == 1.0 &&
                       params.c == -1.0 && params.d == 0.0);
        bool ok = is_qft && std::fabs(params.det() - 1.0) < 1e-10;
        std::cout << (ok ? "PASS" : "FAIL")
                  << " (a=" << params.a << " b=" << params.b
                  << " c=" << params.c << " d=" << params.d
                  << " det=" << params.det()
                  << " qft=" << (is_qft ? "yes" : "no") << ")\n";
        if (ok) ++passed;
    }

    std::cout << "\n" << std::string(70, '=')
              << "\nVerification: " << passed << "/" << total << " passed\n"
              << std::string(70, '=') << "\n";
}

// ── Forward declarations for Exp 5 helpers ──────────────────────────────────
static void apply_atmospheric_attenuation(double* signal, std::size_t n, double fs);
static void add_multipath(double* signal, std::size_t n, int delay_samples, double attenuation);

// ── Experiment 5: Realistic Noise Robustness ────────────────────────────────
//
// Tests denoising under realistic atmospheric conditions:
//   1. Colored noise types: white, pink (1/f), wind (1/f²)
//   2. Atmospheric HF attenuation: exp(-α·f²) filter
//   3. Ground reflection multipath: delayed + attenuated copy
//   4. Three SNR levels: -10, 0, +10 dB

void run_experiment_5(int n_mc = 50) {
    std::cout << "\n" << std::string(70, '=')
              << "\nEXPERIMENT 5: Realistic Noise Robustness\n"
              << std::string(70, '=') << "\n";

    BoomParams bp;
    bp.sample_rate = 16000.0;
    bp.duration_ms = 40.0;
    bp.station_delay_samples = 17.3;

    NoiseMixer mixer;
    constexpr std::size_t FL = 512;

    struct NoiseType {
        std::string name;
        int id;  // 0=white, 1=pink, 2=wind
    };
    std::vector<NoiseType> noise_types = {
        {"White (Gaussian)", 0}, {"Pink (1/f)", 1}, {"Wind (1/f²)", 2}
    };
    std::vector<double> snrs = {-10.0, 0.0, 10.0};
    std::vector<std::string> methods = {"DQLCT", "Wavelet", "DTCWT", "VMD"};

    // Print header
    std::cout << "\n";
    printf("  %-20s %-8s ", "Noise Type", "SNR(dB)");
    for (const auto& m : methods) printf("%-14s", m.c_str());
    std::cout << "\n" << std::string(78, '-') << "\n";

    for (const auto& nt : noise_types) {
        for (double snr : snrs) {
            printf("  %-20s %5.0f    ", nt.name.c_str(), snr);

            for (const auto& method : methods) {
                metrics::WelfordVariance rmse_v;

                for (int trial = 0; trial < n_mc; ++trial) {
                    auto seed = static_cast<uint64_t>(trial * 1000 + nt.id * 100);
                    auto [ps1, ps2] = BoomGenerator::generate_station_pair(bp);
                    std::size_t n = std::min(ps1.size(), ps2.size());

                    // Apply atmospheric HF attenuation to clean signal
                    // Simulates propagation: high frequencies decay faster
                    apply_atmospheric_attenuation(ps1.data(), n, bp.sample_rate);
                    apply_atmospheric_attenuation(ps2.data(), n, bp.sample_rate);

                    // Generate colored noise
                    std::vector<double> noise1, noise2;
                    if (nt.id == 0) {
                        noise1 = mixer.generate_white_noise(n, seed);
                        noise2 = mixer.generate_white_noise(n, seed + 1);
                    } else if (nt.id == 1) {
                        noise1 = mixer.generate_pink_noise(n, seed);
                        noise2 = mixer.generate_pink_noise(n, seed + 1);
                    } else {
                        noise1 = mixer.generate_wind_noise(n, seed);
                        noise2 = mixer.generate_wind_noise(n, seed + 1);
                    }
                    auto noisy1 = mixer.mix(ps1.data(), noise1.data(), n, snr);
                    auto noisy2 = mixer.mix(ps2.data(), noise2.data(), n, snr);

                    // Add ground-reflection multipath: 0.3× amplitude at 5-sample delay
                    add_multipath(noisy1.data(), n, 5, 0.3);
                    add_multipath(noisy2.data(), n, 5, 0.3);

                    std::vector<double> d1;

                    if (method == "DQLCT") {
                        SonicBoomPipeline pipe(FL, bp.sample_rate);
                        auto r = pipe.process_noisy(ps1.data(), ps2.data(),
                            noisy1.data(), noisy2.data(), n, snr, bp.station_delay_samples);
                        d1 = std::move(r.ps1_denoised);
                    } else if (method == "Wavelet") {
                        baselines::WaveletShrinkage ws;
                        d1 = ws.denoise(noisy1);
                    } else if (method == "DTCWT") {
                        baselines::DTCWTDenoise dt;
                        d1 = dt.denoise(noisy1);
                    } else {
                        baselines::VMDDenoise vmd(4, 2000.0, 100);
                        d1 = vmd.denoise(noisy1);
                    }

                    std::size_t eval_n = std::min({n, d1.size(), ps1.size()});
                    rmse_v.update(metrics::rmse(ps1.data(), d1.data(), eval_n));
                }

                printf("%-14.2f", rmse_v.mean());
            }
            std::cout << "\n";
        }
    }
}

// ── Atmospheric attenuation helper ──────────────────────────────────────────
//
// Applies exp(-α·f²) spectral filter to simulate atmospheric absorption.
// High frequencies decay faster during propagation.

static void apply_atmospheric_attenuation(double* signal, std::size_t n, double fs) {
    std::size_t nfft = 1;
    while (nfft < n) nfft <<= 1;

    // Simple approach: apply a 1-pole lowpass IIR per sample
    // Cutoff at ~200 Hz (typical for long-range sonic boom propagation)
    double rc = 1.0 / (TWO_PI * 200.0);
    double dt = 1.0 / fs;
    double alpha = dt / (rc + dt);

    double prev = signal[0];
    for (std::size_t i = 1; i < n; ++i) {
        signal[i] = prev + alpha * (signal[i] - prev);
        prev = signal[i];
    }
}

// ── Multipath helper ────────────────────────────────────────────────────────
//
// Adds a delayed, attenuated copy (ground reflection).

static void add_multipath(double* signal, std::size_t n,
                          int delay_samples, double attenuation)
{
    if (delay_samples <= 0 || static_cast<std::size_t>(delay_samples) >= n) return;
    // In-place: iterate backwards to avoid overwriting
    for (std::size_t i = n - 1; i >= static_cast<std::size_t>(delay_samples); --i) {
        signal[i] += attenuation * signal[i - static_cast<std::size_t>(delay_samples)];
    }
}

void run_paper_experiments(int n_mc) {
    for (const std::string waveform:{"nwave","chirp"}) {
        ExperimentConfig c;c.n_monte_carlo=n_mc;c.waveform=waveform;
        c.seed_offset=waveform=="nwave" ? 100000000 : 200000000;
        c.output_csv="output/"+waveform+"_results.csv";
        ExperimentHarness(c).run();
        c.varied=true;c.snr_levels={-10,0,10};
        for (const std::string noise:{"white","pink","wind"}) {
            c.noise=noise;c.seed_offset+=10000000;
            c.output_csv="output/varied_"+waveform+"_"+noise+".csv";
            ExperimentHarness(c).run();
        }
    }
    // One fixed illustrative trial, independent of the reported MC trials.
    BoomParams bp;bp.shaped_chirp_f0=150;bp.shaped_chirp_f1=950;
    auto clean1=BoomGenerator::generate_shaped_boom(bp);
    auto clean2=BoomGenerator::fractional_delay(clean1,bp.station_delay_samples);
    NoiseMixer mixer;auto n=clean1.size();
    auto noise1=mixer.generate_white_noise(n,70000000),noise2=mixer.generate_white_noise(n,70000001);
    auto noisy1=mixer.mix(clean1.data(),noise1.data(),n,0);
    auto noisy2=mixer.mix(clean2.data(),noise2.data(),n,0);
    auto result=denoise_pair(noisy1.data(),noisy2.data(),n);
    std::ofstream samples("output/pipeline_samples.csv"),spectrum("output/pipeline_spectrum.csv");
    samples<<std::setprecision(17)<<"time_ms,clean1,clean2,noisy1,noisy2,denoised1,denoised2\n";
    for (std::size_t i=0;i<n;++i) samples<<1000*i/bp.sample_rate<<','<<clean1[i]<<','<<clean2[i]<<','
        <<noisy1[i]<<','<<noisy2[i]<<','<<result.first[i]<<','<<result.second[i]<<'\n';
    spectrum<<std::setprecision(17)<<"bin,magnitude,gain,chirp_beta,noise_sigma\n";
    for (std::size_t i=0;i<result.gain.size();++i) spectrum<<i<<','<<result.magnitude[i]<<','<<result.gain[i]
        <<','<<result.chirp_beta<<','<<result.noise_sigma<<'\n';
}

// ── Main ────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    std::cout << "\n"
              << "╔══════════════════════════════════════════════════════════════╗\n"
              << "║  ICASSP 2028 — Quaternion LCT Sonic Boom Pipeline          ║\n"
              << "║  HPC C++ Implementation                                     ║\n"
              << "╚══════════════════════════════════════════════════════════════╝\n";

    // Parse command line
    std::string mode = "verify";  // default: run verification
    int n_mc = 10;  // Default Monte Carlo count (small for quick test)

    if (argc > 1) mode = argv[1];
    if (argc > 2) n_mc = std::atoi(argv[2]);

    using Clock = std::chrono::high_resolution_clock;
    auto t_start = Clock::now();

    if (mode == "verify") {
        run_verification();
    } else if (mode == "exp0") {
        run_experiment_0();
    } else if (mode == "exp1") {
        run_experiment_1();
    } else if (mode == "exp2") {
        run_experiment_2(n_mc);
    } else if (mode == "exp3") {
        run_experiment_3(n_mc);
    } else if (mode == "exp4") {
        run_experiment_4();
    } else if (mode == "exp5") {
        run_experiment_5(n_mc);
    } else if (mode == "paper") {
        run_paper_experiments(n_mc);
    } else if (mode == "all") {
        run_verification();
        run_experiment_0();
        run_experiment_1();
        run_experiment_2(n_mc);
        run_experiment_3(n_mc);
        run_experiment_4();
        run_experiment_5(n_mc);
    } else {
        std::cerr << "Usage: " << argv[0]
                  << " [verify|exp0|exp1|exp2|exp3|exp4|exp5|paper|all] [n_mc]\n";
        return 1;
    }

    auto t_end = Clock::now();
    double total_time = std::chrono::duration<double>(t_end - t_start).count();
    std::cout << "\nTotal execution time: " << total_time << " seconds\n";

    return 0;
}
