#pragma once
// =============================================================================
// dqlct_pipeline.hpp — Complete DQLCT speech processing pipeline
//
// Ports: complete_pipeline.py DQLCTSpeechProcessor → HPC C++
//
// Pipeline stages:
//   1. Audio loading (WAV via dr_wav or raw doubles)
//   2. Hilbert feature extraction → quaternion signal
//   3. Framing with zero-padding
//   4. DQLCT forward + inverse per frame (OpenMP parallel)
//   5. Overlap-add reconstruction with Hanning window
//   6. Validation
//   7. Statistics and export
// =============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "analysis_utils.hpp"
#include "dqlct_transform.hpp"
#include "hilbert_features.hpp"
#include "quaternion.hpp"
#include "simd_math.hpp"
#include "spectral_distance.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dqlct {

// ── Processing results ──────────────────────────────────────────────────────

struct ProcessingResults {
    std::vector<double>       audio;
    QuaternionArray           quaternion_signal;
    std::vector<FrameResult>  frame_results;
    std::vector<std::size_t>  frame_positions;
    QuaternionArray           reconstructed_signal;
    ProcessingStats           stats;
    ValidationResults         validation;
    int                       sr           = 16000;
    int                       frame_length = 512;
    int                       hop_length   = 256;
    std::string               matrix_type;
};

// ── WAV loader (minimal, header-only) ───────────────────────────────────────

namespace detail {

/// Minimal WAV loader: reads mono 16-bit PCM or 32-bit float WAV files.
/// Returns samples normalised to [-1, 1].
inline bool load_wav(const std::string& filepath,
                     std::vector<double>& samples,
                     int& sample_rate)
{
    std::ifstream file(filepath, std::ios::binary);
    if (!file) return false;

    // Read RIFF header
    char riff[4]; file.read(riff, 4);
    if (std::string(riff, 4) != "RIFF") return false;

    uint32_t chunk_size; file.read(reinterpret_cast<char*>(&chunk_size), 4);
    char wave[4]; file.read(wave, 4);
    if (std::string(wave, 4) != "WAVE") return false;

    uint16_t audio_format = 0, num_channels = 0, bits_per_sample = 0;
    uint32_t sr = 0, data_size = 0;
    bool found_fmt = false, found_data = false;

    while (file && !(found_fmt && found_data)) {
        char sub_id[4]; file.read(sub_id, 4);
        uint32_t sub_size; file.read(reinterpret_cast<char*>(&sub_size), 4);
        std::string id(sub_id, 4);

        if (id == "fmt ") {
            file.read(reinterpret_cast<char*>(&audio_format), 2);
            file.read(reinterpret_cast<char*>(&num_channels), 2);
            file.read(reinterpret_cast<char*>(&sr), 4);
            uint32_t byte_rate; file.read(reinterpret_cast<char*>(&byte_rate), 4);
            uint16_t block_align; file.read(reinterpret_cast<char*>(&block_align), 2);
            file.read(reinterpret_cast<char*>(&bits_per_sample), 2);
            if (sub_size > 16) file.seekg(sub_size - 16, std::ios::cur);
            found_fmt = true;
        } else if (id == "data") {
            data_size = sub_size;
            found_data = true;
        } else {
            file.seekg(sub_size, std::ios::cur);
        }
    }

    if (!found_fmt || !found_data) return false;
    sample_rate = static_cast<int>(sr);

    // Read samples (mono only — take first channel if stereo)
    if (audio_format == 1 && bits_per_sample == 16) {
        // PCM 16-bit
        std::size_t n_samples = data_size / (2 * num_channels);
        samples.resize(n_samples);
        std::vector<int16_t> raw(n_samples * num_channels);
        file.read(reinterpret_cast<char*>(raw.data()), data_size);
        for (std::size_t i = 0; i < n_samples; ++i) {
            samples[i] = static_cast<double>(raw[i * num_channels]) / 32768.0;
        }
    } else if (audio_format == 3 && bits_per_sample == 32) {
        // IEEE float 32-bit
        std::size_t n_samples = data_size / (4 * num_channels);
        samples.resize(n_samples);
        std::vector<float> raw(n_samples * num_channels);
        file.read(reinterpret_cast<char*>(raw.data()), data_size);
        for (std::size_t i = 0; i < n_samples; ++i) {
            samples[i] = static_cast<double>(raw[i * num_channels]);
        }
    } else if (audio_format == 1 && bits_per_sample == 24) {
        // PCM 24-bit
        std::size_t n_samples = data_size / (3 * num_channels);
        samples.resize(n_samples);
        for (std::size_t i = 0; i < n_samples; ++i) {
            uint8_t b[3];
            file.read(reinterpret_cast<char*>(b), 3);
            if (num_channels > 1) file.seekg(3 * (num_channels - 1), std::ios::cur);
            int32_t val = (b[2] << 24) | (b[1] << 16) | (b[0] << 8);
            val >>= 8;  // sign-extend
            samples[i] = static_cast<double>(val) / 8388608.0;
        }
    } else {
        std::cerr << "Unsupported WAV format: fmt=" << audio_format
                  << " bits=" << bits_per_sample << "\n";
        return false;
    }

    return true;
}

} // namespace detail

// ── DQLCTSpeechProcessor ────────────────────────────────────────────────────

class DQLCTSpeechProcessor {
public:
    DQLCTSpeechProcessor(int sr = 16000, int frame_length = 512,
                         int hop_length = 256,
                         const std::string& matrix_type = "Fractional_45deg")
        : sr_(sr), frame_length_(frame_length), hop_length_(hop_length),
          matrix_type_(matrix_type),
          feature_extractor_(sr, frame_length, hop_length),
          qlct_(static_cast<std::size_t>(frame_length), matrix_type)
    {
        std::cout << "\n✓ Initialized DQLCTSpeechProcessor (HPC C++)\n"
                  << "  Matrix type: " << matrix_type_ << "\n"
                  << "  ABCD: [" << qlct_.matrix().a << ", " << qlct_.matrix().b << ", "
                  << qlct_.matrix().c << ", " << qlct_.matrix().d << "]\n";
    }

    /// Load audio from WAV file.
    [[nodiscard]] std::vector<double> load_audio(const std::string& filepath) {
        std::vector<double> audio;
        int file_sr = 0;

        if (!detail::load_wav(filepath, audio, file_sr)) {
            throw std::runtime_error("Could not load audio: " + filepath);
        }

        std::cout << "\n✓ Loaded: " << filepath << "\n"
                  << "  Duration: " << (static_cast<double>(audio.size()) / file_sr) << " seconds\n"
                  << "  Samples: " << audio.size() << "\n"
                  << "  Sample rate: " << file_sr << " Hz\n";

        // Simple resampling if needed (nearest-neighbour for now)
        if (file_sr != sr_ && file_sr > 0) {
            std::cout << "  Resampling from " << file_sr << " to " << sr_ << " Hz\n";
            double ratio = static_cast<double>(sr_) / file_sr;
                     std::size_t new_len = static_cast<std::size_t>(static_cast<double>(audio.size()) * ratio);
            std::vector<double> resampled(new_len);
            for (std::size_t i = 0; i < new_len; ++i) {
                double src_idx = static_cast<double>(i) / ratio;
                std::size_t idx = std::min(static_cast<std::size_t>(src_idx), audio.size() - 1);
                resampled[i] = audio[idx];
            }
            audio = std::move(resampled);
        }

        return audio;
    }

    /// Complete processing pipeline.
    ProcessingResults process_audio(const std::vector<double>& audio, bool validate = true) {
        using Clock = std::chrono::high_resolution_clock;

        std::cout << "\n" << std::string(70, '=') << "\n"
                  << "DQLCT SPEECH PROCESSING PIPELINE (HPC C++)\n"
                  << std::string(70, '=') << "\n";

        ProcessingResults results;
        results.audio        = audio;
        results.sr           = sr_;
        results.frame_length = frame_length_;
        results.hop_length   = hop_length_;
        results.matrix_type  = matrix_type_;

        auto h_start = Clock::now();

        // Step 1: Extract quaternion features
        std::cout << "\nStep 1: Extracting Holistic Quaternion Features\n"
                  << std::string(60, '-') << "\n";
        results.quaternion_signal = feature_extractor_.audio_to_quaternion_signal(audio);

        auto h_end = Clock::now();
        double h_time = std::chrono::duration<double>(h_end - h_start).count();

        std::cout << "extracted Quaternion features in : " << h_time << "\n";

        auto t_framing_start = Clock::now();

        // Step 2: Frame the signal
        std::cout << "\nStep 2: Framing Quaternion Signal\n"
                  << std::string(60, '-') << "\n";
        auto [frames, positions] = frame_signal_quaternion(results.quaternion_signal);
        results.frame_positions = positions;
        std::cout << "  Created " << frames.size() << " frames of size " << frame_length_ << "\n";

        auto t_framing_stop = Clock::now();

        double fr_time = std::chrono::duration<double>(t_framing_stop - t_framing_start).count();

        std::cout << " Made " << frames.size() << " frames in " << fr_time << "\n";



        // Step 3: Apply DQLCT (OpenMP parallel across frames)
        std::cout << "\nStep 3: Applying DQLCT Transform\n"
                  << std::string(60, '-') << "\n";

        std::size_t n_frames = frames.size();
        results.frame_results.resize(n_frames);

        auto t_start = Clock::now();

        // Each frame's transform is independent — parallelise
        #pragma omp parallel for schedule(dynamic, 4)
        for (std::size_t i = 0; i < n_frames; ++i) {
            auto frame_start = Clock::now();

            auto spectrum      = qlct_.direct_transform(frames[i]);
            auto reconstructed = qlct_.inverse_transform(spectrum);
            

            // Compute per-element error
            double frame_error = 0.0;
            for (std::size_t j = 0; j < static_cast<std::size_t>(frame_length_); ++j) {
                Quaternion diff = frames[i][j] - reconstructed[j];
                frame_error += diff.norm();
            }
            frame_error /= static_cast<double>(frame_length_);

            auto frame_end = Clock::now();
            double elapsed = std::chrono::duration<double>(frame_end - frame_start).count();

            results.frame_results[i] = {
                i, frames[i].clone(), std::move(spectrum),
                std::move(reconstructed), frame_error, elapsed, positions[i]
            };
        }

        auto t_end = Clock::now();
        double total_wall = std::chrono::duration<double>(t_end - t_start).count();

        // Print progress
        std::cout << "  Processed " << n_frames << " frames in " << total_wall << " seconds\n";

        // Step 4: Reconstruct with overlap-add

        std::cout << "\nStep 4: Reconstructing Full Signal (Overlap-Add)\n"
                  << std::string(60, '-') << "\n";
        results.reconstructed_signal = overlap_add_reconstruction(
            results.frame_results,
            results.quaternion_signal.size());
        std::cout << "  ✓ Reconstructed " << results.reconstructed_signal.size() << " samples\n";

        // Step 5: Validation
        if (validate && !frames.empty()) {
            std::cout << "\nStep 5: Validation\n"
                      << std::string(60, '-') << "\n";
            results.validation = validate_dqlct(qlct_, frames[0]);
        }

        // Step 6: Statistics
        std::cout << "\nStep 6: Processing Statistics\n"
                  << std::string(60, '-') << "\n";
        compute_stats(results);

        std::cout << "  Frames processed: " << n_frames << "\n"
                  << "  Mean reconstruction error: " << results.stats.mean_error << "\n"
                  << "  Max reconstruction error: " << results.stats.max_error << "\n"
                  << "  Mean processing time per frame: " << results.stats.mean_time << " seconds\n"
                  << "  Total processing time: " << results.stats.total_time << " seconds\n";

        std::cout << "\n" << std::string(70, '=') << "\n"
                  << "PROCESSING COMPLETE\n"
                  << std::string(70, '=') << "\n";

        return results;
    }

    // ── Accessors ───────────────────────────────────────────────────────────

    [[nodiscard]] int sr() const noexcept { return sr_; }
    [[nodiscard]] int frame_length() const noexcept { return frame_length_; }
    [[nodiscard]] int hop_length() const noexcept { return hop_length_; }
    [[nodiscard]] const std::string& matrix_type() const noexcept { return matrix_type_; }
    [[nodiscard]] const QLCT1D& qlct() const noexcept { return qlct_; }

private:
    int sr_;
    int frame_length_;
    int hop_length_;
    std::string matrix_type_;
    HilbertQuaternionFeatures feature_extractor_;
    QLCT1D qlct_;

    // ── Frame signal into QuaternionArrays ──────────────────────────────────

    struct FrameData {
        std::vector<QuaternionArray> frames;
        std::vector<std::size_t> positions;
    };

    FrameData frame_signal_quaternion(const QuaternionArray& qsignal) {
        FrameData result;
        std::size_t fl = static_cast<std::size_t>(frame_length_);
        std::size_t hl = static_cast<std::size_t>(hop_length_);
        std::size_t N  = qsignal.size();

        for (std::size_t start = 0; start < N; start += hl) {
            QuaternionArray frame(fl);
            std::size_t copy_len = std::min(fl, N - start);

            // Copy available samples
            std::memcpy(frame.w(), qsignal.w() + start, copy_len * sizeof(double));
            std::memcpy(frame.x(), qsignal.x() + start, copy_len * sizeof(double));
            std::memcpy(frame.y(), qsignal.y() + start, copy_len * sizeof(double));
            std::memcpy(frame.z(), qsignal.z() + start, copy_len * sizeof(double));
            // Remaining samples are zero-padded (from construction)

            result.frames.push_back(std::move(frame));
            result.positions.push_back(start);
        }

        return result;
    }

    // ── Overlap-add reconstruction ──────────────────────────────────────────

    QuaternionArray overlap_add_reconstruction(
        const std::vector<FrameResult>& frame_results,
        std::size_t target_length)
    {
        QuaternionArray output(target_length);
        std::vector<double> window_sum(target_length, 0.0);

        // Precompute Hanning window
        std::size_t fl = static_cast<std::size_t>(frame_length_);
        std::vector<double> window(fl);
        for (std::size_t i = 0; i < fl; ++i) {
            window[i] = 0.5 * (1.0 - std::cos(TWO_PI * static_cast<double>(i)
                                                 / static_cast<double>(fl)));
        }

        double* ow = output.w();
        double* ox = output.x();
        double* oy = output.y();
        double* oz = output.z();

        for (const auto& fr : frame_results) {
            const double* rw = fr.reconstructed.w();
            const double* rx = fr.reconstructed.x();
            const double* ry = fr.reconstructed.y();
            const double* rz = fr.reconstructed.z();

            for (std::size_t i = 0; i < fl; ++i) {
                std::size_t pos = fr.position + i;
                if (pos < target_length) {
                    double w_val = window[i];
                    ow[pos] += rw[i] * w_val;
                    ox[pos] += rx[i] * w_val;
                    oy[pos] += ry[i] * w_val;
                    oz[pos] += rz[i] * w_val;
                    window_sum[pos] += w_val;
                }
            }
        }

        // Normalise by window sum
        for (std::size_t i = 0; i < target_length; ++i) {
            if (window_sum[i] > 0.0) {
                double inv = 1.0 / window_sum[i];
                ow[i] *= inv;
                ox[i] *= inv;
                oy[i] *= inv;
                oz[i] *= inv;
            }
        }

        return output;
    }

    // ── Compute statistics ──────────────────────────────────────────────────

    void compute_stats(ProcessingResults& results) {
        auto& fr = results.frame_results;
        if (fr.empty()) return;

        double sum_err = 0.0, max_err = 0.0, min_err = 1e30;
        double sum_time = 0.0;

        for (const auto& f : fr) {
            sum_err  += f.error;
            sum_time += f.time_sec;
            if (f.error > max_err) max_err = f.error;
            if (f.error < min_err) min_err = f.error;
        }

        double n = static_cast<double>(fr.size());
        results.stats.mean_error = sum_err / n;
        results.stats.max_error  = max_err;
        results.stats.min_error  = min_err;
        results.stats.mean_time  = sum_time / n;
        results.stats.total_time = sum_time;
    }
};

// ── Convenience: generate synthetic speech signal ───────────────────────────

[[nodiscard]] inline std::vector<double> generate_synthetic_speech(
    int sr = 16000, double duration = 2.0)
{
    std::size_t n = static_cast<std::size_t>(sr * duration);
    std::vector<double> audio(n);

    for (std::size_t i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / sr;

        // Multiple formants with vibrato
        double f0 = 150.0 + 10.0 * std::sin(TWO_PI * 5.0 * t);
        double f1 = 500.0, f2 = 1500.0, f3 = 2500.0;

        double signal = std::sin(TWO_PI * f0 * t)
                      * (std::sin(TWO_PI * f1 * t)
                         + 0.5 * std::sin(TWO_PI * f2 * t)
                         + 0.3 * std::sin(TWO_PI * f3 * t));

        // Amplitude envelope (speech-like)
        double envelope = std::exp(-1.5 * std::fabs(t - duration / 2.0)) + 0.1;
        audio[i] = signal * envelope * 0.3;
    }

    return audio;
}

/// Generate Hanning-windowed test signal (for quick test).
[[nodiscard]] inline std::vector<double> generate_test_signal(
    int sr = 16000, double duration = 1.0)
{
    std::size_t n = static_cast<std::size_t>(sr * duration);
    std::vector<double> audio(n);

    for (std::size_t i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / sr;
        double hanning = 0.5 * (1.0 - std::cos(TWO_PI * static_cast<double>(i)
                                                 / static_cast<double>(n)));
        audio[i] = std::sin(TWO_PI * 150.0 * t) * std::sin(TWO_PI * 500.0 * t) * hanning;
    }

    return audio;
}

} // namespace dqlct
