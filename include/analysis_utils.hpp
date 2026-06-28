#pragma once
// =============================================================================
// analysis_utils.hpp — Spectrum extraction, magnitude computation, data export
//
// Ports: analysis_utils.py → HPC C++
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "quaternion.hpp"
#include "simd_math.hpp"

namespace dqlct {

// ── Spectrum data structures ────────────────────────────────────────────────

/// Dense matrix of spectrum components: [n_frames × n_bins × 4] in row-major.
struct SpectrumMatrix {
    std::size_t n_frames = 0;
    std::size_t n_bins   = 0;
    std::vector<double> data;  // [f * n_bins * 4 + b * 4 + c]  c ∈ {w,x,y,z}

    SpectrumMatrix() = default;
    SpectrumMatrix(std::size_t frames, std::size_t bins)
        : n_frames(frames), n_bins(bins), data(frames * bins * 4, 0.0) {}

    /// Set component values for frame f, bin b.
    void set(std::size_t f, std::size_t b, double w, double x, double y, double z) {
        std::size_t base = (f * n_bins + b) * 4;
        data[base]     = w;
        data[base + 1] = x;
        data[base + 2] = y;
        data[base + 3] = z;
    }

    /// Get quaternion norm² at frame f, bin b.
    [[nodiscard]] double norm_sq(std::size_t f, std::size_t b) const {
        std::size_t base = (f * n_bins + b) * 4;
        return data[base]*data[base] + data[base+1]*data[base+1]
             + data[base+2]*data[base+2] + data[base+3]*data[base+3];
    }
};

// ── Frame result (used by pipeline) ─────────────────────────────────────────

struct FrameResult {
    std::size_t      frame_idx  = 0;
    QuaternionArray  original;
    QuaternionArray  spectrum;
    QuaternionArray  reconstructed;
    double           error      = 0.0;
    double           time_sec   = 0.0;
    std::size_t      position   = 0;
};

// ── Spectrum extraction ─────────────────────────────────────────────────────

/// Extract quaternion spectrum components from frame results.
[[nodiscard]] inline SpectrumMatrix get_dqlct_spectrum_matrix(
    const std::vector<FrameResult>& frame_results)
{
    if (frame_results.empty()) return {};

    std::size_t n_frames = frame_results.size();
    std::size_t n_bins   = frame_results[0].spectrum.size();
    SpectrumMatrix mat(n_frames, n_bins);

    #pragma omp parallel for schedule(static)
    for (std::size_t f = 0; f < n_frames; ++f) {
        const auto& spec = frame_results[f].spectrum;
        for (std::size_t b = 0; b < n_bins; ++b) {
            Quaternion q = spec[b];
            mat.set(f, b, q.w, q.x, q.y, q.z);
        }
    }

    return mat;
}

/// Compute DQLCT magnitude in dB for all frames.
/// Returns [n_frames × n_bins] matrix.
[[nodiscard]] inline std::vector<double> get_dqlct_magnitude_db(
    const std::vector<FrameResult>& frame_results,
    double ref = 1.0, double eps = 1e-12)
{
    if (frame_results.empty()) return {};

    std::size_t n_frames = frame_results.size();
    std::size_t n_bins   = frame_results[0].spectrum.size();
    std::vector<double> mag_db(n_frames * n_bins);

    #pragma omp parallel for schedule(static)
    for (std::size_t f = 0; f < n_frames; ++f) {
        const auto& spec = frame_results[f].spectrum;
        auto norms = aligned_alloc_array<double>(n_bins);
        spec.norm_batch(norms.get());

        for (std::size_t b = 0; b < n_bins; ++b) {
            mag_db[f * n_bins + b] = 20.0 * std::log10(norms[b] / ref + eps);
        }
    }

    return mag_db;
}

// ── Data export ─────────────────────────────────────────────────────────────

/// Save spectrum data as binary file.
/// Format: [uint64 n_frames][uint64 n_bins][double data...]
inline void save_spectrum_binary(const SpectrumMatrix& mat, const std::string& filepath) {
    std::ofstream out(filepath, std::ios::binary);
    if (!out) {
        std::cerr << "✗ Cannot open " << filepath << " for writing\n";
        return;
    }

    uint64_t nf = mat.n_frames, nb = mat.n_bins;
    out.write(reinterpret_cast<const char*>(&nf), sizeof(nf));
    out.write(reinterpret_cast<const char*>(&nb), sizeof(nb));
    out.write(reinterpret_cast<const char*>(mat.data.data()),
              static_cast<std::streamsize>(mat.data.size() * sizeof(double)));

    std::cout << "✓ Saved spectrum data to " << filepath << "\n"
              << "  Shape: [" << nf << " × " << nb << " × 4]\n";
}

/// Save spectrum magnitude as CSV (for external plotting).
inline void save_magnitude_csv(const std::vector<double>& mag_db,
                               std::size_t n_frames, std::size_t n_bins,
                               const std::string& filepath)
{
    std::ofstream out(filepath);
    if (!out) {
        std::cerr << "✗ Cannot open " << filepath << " for writing\n";
        return;
    }

    for (std::size_t f = 0; f < n_frames; ++f) {
        for (std::size_t b = 0; b < n_bins; ++b) {
            if (b > 0) out << ',';
            out << mag_db[f * n_bins + b];
        }
        out << '\n';
    }

    std::cout << "✓ Saved magnitude CSV to " << filepath << "\n";
}

// ── Results summary ─────────────────────────────────────────────────────────

struct ProcessingStats {
    double mean_error  = 0.0;
    double max_error   = 0.0;
    double min_error   = 0.0;
    double mean_time   = 0.0;
    double total_time  = 0.0;
};

inline void export_results_summary(
    const ProcessingStats& stats,
    int sr, int frame_length, int hop_length,
    const std::string& matrix_type,
    std::size_t audio_len,
    std::size_t n_frames,
    const std::string& filepath)
{
    std::ofstream out(filepath);
    if (!out) {
        std::cerr << "✗ Cannot open " << filepath << " for writing\n";
        return;
    }

    double duration = static_cast<double>(audio_len) / sr;
    double rtf = (stats.total_time > 0) ? duration / stats.total_time : 0.0;

    out << std::string(70, '=') << "\n"
        << "DQLCT SPEECH PROCESSING RESULTS SUMMARY (HPC C++)\n"
        << std::string(70, '=') << "\n\n"
        << "CONFIGURATION\n"
        << std::string(70, '-') << "\n"
        << "Sample rate: " << sr << " Hz\n"
        << "Frame length: " << frame_length << " samples\n"
        << "Hop length: " << hop_length << " samples\n"
        << "Matrix type: " << matrix_type << "\n"
        << "Audio duration: " << duration << " seconds\n"
        << "Number of frames: " << n_frames << "\n\n"
        << "PROCESSING STATISTICS\n"
        << std::string(70, '-') << "\n"
        << "Mean reconstruction error: " << stats.mean_error << "\n"
        << "Max reconstruction error: " << stats.max_error << "\n"
        << "Mean processing time: " << stats.mean_time << " seconds/frame\n"
        << "Total processing time: " << stats.total_time << " seconds\n"
        << "Real-time factor: " << rtf << "x\n"
        << std::string(70, '=') << "\n";

    std::cout << "✓ Saved results summary to " << filepath << "\n";
}

// ── WAV writer ──────────────────────────────────────────────────────────────

/// Write a mono 16-bit PCM WAV file from a double array.
/// Normalizes to [-1,1] range to prevent clipping.
inline void save_wav(const double* samples, std::size_t n_samples,
                     int sample_rate, const std::string& filepath)
{
    std::ofstream out(filepath, std::ios::binary);
    if (!out) {
        std::cerr << "✗ Cannot open " << filepath << " for writing\n";
        return;
    }

    // Find peak for normalization
    double peak = 0.0;
    for (std::size_t i = 0; i < n_samples; ++i) {
        double v = std::fabs(samples[i]);
        if (v > peak) peak = v;
    }
    double scale = (peak > 1e-20) ? (32767.0 / peak) : 1.0;

    // WAV header (44 bytes)
    uint32_t data_size = static_cast<uint32_t>(n_samples * 2);  // 16-bit = 2 bytes/sample
    uint32_t file_size = 36 + data_size;
    uint16_t channels = 1;
    uint32_t sr = static_cast<uint32_t>(sample_rate);
    uint32_t byte_rate = sr * 2;   // mono 16-bit
    uint16_t block_align = 2;
    uint16_t bits_per_sample = 16;

    out.write("RIFF", 4);
    out.write(reinterpret_cast<const char*>(&file_size), 4);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    uint32_t fmt_size = 16;
    out.write(reinterpret_cast<const char*>(&fmt_size), 4);
    uint16_t audio_fmt = 1;  // PCM
    out.write(reinterpret_cast<const char*>(&audio_fmt), 2);
    out.write(reinterpret_cast<const char*>(&channels), 2);
    out.write(reinterpret_cast<const char*>(&sr), 4);
    out.write(reinterpret_cast<const char*>(&byte_rate), 4);
    out.write(reinterpret_cast<const char*>(&block_align), 2);
    out.write(reinterpret_cast<const char*>(&bits_per_sample), 2);
    out.write("data", 4);
    out.write(reinterpret_cast<const char*>(&data_size), 4);

    // Write samples as 16-bit PCM
    for (std::size_t i = 0; i < n_samples; ++i) {
        double v = samples[i] * scale;
        int16_t s = static_cast<int16_t>(std::max(-32768.0, std::min(32767.0, v)));
        out.write(reinterpret_cast<const char*>(&s), 2);
    }

    std::cout << "✓ Saved reconstructed audio to " << filepath << "\n"
              << "  Samples: " << n_samples << ", Rate: " << sample_rate
              << " Hz, Duration: " << (double(n_samples)/sample_rate) << "s\n";
}

} // namespace dqlct
