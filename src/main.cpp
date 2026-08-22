// =============================================================================
// main.cpp — DQLCT Speech Processing CLI
//
// Ports: master_script.py → HPC C++
//
// Usage:
//   dqlct_hpc                          Run complete analysis (synthetic audio)
//   dqlct_hpc --quick                  Quick validation test
//   dqlct_hpc --demo                   Single-frame demonstration
//   dqlct_hpc --file <path.wav>        Process WAV file
//   dqlct_hpc --benchmark              Benchmark transform throughput
//   dqlct_hpc --matrix <type>          Select ABCD matrix
//   dqlct_hpc --frame-length N         Frame size (default 512)
//   dqlct_hpc --hop-length N           Hop size (default 256)
//   dqlct_hpc --threads N              OpenMP threads (0 = auto)
//   dqlct_hpc --help                   Show help
// =============================================================================

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "analysis_utils.hpp"
#include "dqlct_pipeline.hpp"
#include "dqlct_transform.hpp"
#include "quaternion.hpp"
#include "spectral_distance.hpp"

using namespace dqlct;
using Clock = std::chrono::high_resolution_clock;

// ── Help ────────────────────────────────────────────────────────────────────

static void print_help() {
    std::cout <<
R"(
DQLCT Speech Processing — HPC C++ Implementation
═══════════════════════════════════════════════════

Usage:
  dqlct_hpc [OPTIONS]

Options:
  --quick               Quick validation test (synthetic 1s signal)
  --demo                Single-frame DQLCT demonstration
  --benchmark           Benchmark transform throughput
  --file <path.wav>     Process a WAV audio file
  --matrix <type>       ABCD matrix type (default: Fractional_45deg)
                          Choices: QFT, Fractional_45deg, Fractional_30deg, Custom
  --frame-length N      Frame size in samples (default: 512, must be power of 2)
  --hop-length N        Hop size in samples (default: 256)
  --threads N           OpenMP threads (0 = auto, default: 0)
  --help                Show this help message

Examples:
  dqlct_hpc --quick
  dqlct_hpc --file speech.wav --matrix QFT --frame-length 1024
  dqlct_hpc --benchmark --frame-length 512
)";
}

// ── Quick test ──────────────────────────────────────────────────────────────

static int run_quick_test(const std::string& matrix_type, int frame_length, int hop_length) {
    std::cout << std::string(70, '=') << "\n"
              << "QUICK TEST — DQLCT PIPELINE (HPC C++)\n"
              << std::string(70, '=') << "\n";

    auto audio = generate_test_signal(16000, 1000.0);

    DQLCTSpeechProcessor processor(16000, frame_length, hop_length, matrix_type);
    auto results = processor.process_audio(audio, true);

    double max_error = results.stats.max_error;
    if (max_error < 1e-10) {
        std::cout << "\n✓ PASS: Pipeline working correctly! (max_error = "
                  << max_error << ")\n";
        return 0;
    } else {
        std::cout << "\n⚠ WARNING: Reconstruction error = " << max_error << "\n";
        return 1;
    }
}

// ── Single frame demo ───────────────────────────────────────────────────────

static void run_demo() {
    std::cout << std::string(70, '=') << "\n"
              << "SINGLE FRAME DQLCT DEMONSTRATION\n"
              << std::string(70, '=') << "\n";

    constexpr std::size_t N = 16;

    // Create impulse signal: q[0] = (1, 0.5, 0, 0), rest = 0
    QuaternionArray signal(N);
    signal.set(0, 1.0, 0.5, 0.0, 0.0);

    std::cout << "\nInput signal (N=" << N << ", standard Hilbert: w + xi + 0j + 0k):\n"
              << "  signal[0] = " << signal[0] << "\n"
              << "  Others = 0\n";

    // QFT matrix
    QLCT1D qlct(N, 0.0, 1.0, -1.0, 0.0);

    // Forward
    std::cout << "\nApplying DQLCT forward transform...\n";
    auto spectrum = qlct.direct_transform(signal);

    std::cout << "\nDQLCT Spectrum (first 5 values):\n";
    for (std::size_t i = 0; i < 5 && i < N; ++i) {
        std::cout << "  X[" << i << "] = " << spectrum[i] << "\n";
    }

    // Inverse
    std::cout << "\nApplying DQLCT inverse transform...\n";
    auto reconstructed = qlct.inverse_transform(spectrum);

    std::cout << "\nReconstructed signal:\n"
              << "  reconstructed[0] = " << reconstructed[0] << "\n";

    // Error
    Quaternion diff = signal[0] - reconstructed[0];
    double error = diff.norm();
    std::cout << "\nReconstruction error: " << error << "\n";

    if (error < 1e-12)
        std::cout << "✓ Perfect reconstruction!\n";
    else
        std::cout << "⚠ Reconstruction error detected\n";

    // Energy
    double E_in  = signal.total_energy();
    double E_out = spectrum.total_energy();
    std::cout << "\nEnergy conservation:\n"
              << "  Input energy:  " << E_in << "\n"
              << "  Output energy: " << E_out << "\n"
              << "  Difference:    " << std::fabs(E_in - E_out) << "\n";
}

// ── Benchmark ───────────────────────────────────────────────────────────────

static void run_benchmark(int /*frame_length*/, const std::string& matrix_type) {
    std::cout << std::string(70, '=') << "\n"
              << "DQLCT BENCHMARK — O(N²) Naive vs O(N log N) Bluestein\n"
              << std::string(70, '=') << "\n";

    std::vector<std::size_t> sizes = {64, 128, 256, 512, 1024};
    constexpr int ITERS = 20;

    std::cout << "\nMatrix: " << matrix_type << "\n\n"
              << "  N     Naive(ms)  Fast(ms)   Speedup   Recon Error\n"
              << "  " << std::string(55, '-') << "\n";

    for (auto N : sizes) {
        QuaternionArray signal(N);
        for (std::size_t i = 0; i < N; ++i)
            signal.set(i, std::sin(0.1*double(i)), std::cos(0.1*double(i)), 0.0, 0.0);

        QLCT1D qlct(N, matrix_type);

        // Warmup both paths
        { auto w = qlct.direct_transform(signal); (void)w; }
        { auto w = qlct.direct_transform_naive(signal); (void)w; }

        // Benchmark naive
        auto t0 = Clock::now();
        for (int i = 0; i < ITERS; ++i) { auto s = qlct.direct_transform_naive(signal); (void)s; }
        double naive_ms = std::chrono::duration<double,std::milli>(Clock::now()-t0).count()/ITERS;

        // Benchmark fast
        t0 = Clock::now();
        for (int i = 0; i < ITERS; ++i) { auto s = qlct.direct_transform(signal); (void)s; }
        double fast_ms = std::chrono::duration<double,std::milli>(Clock::now()-t0).count()/ITERS;

        // Verify reconstruction
        auto spec = qlct.direct_transform(signal);
        auto recon = qlct.inverse_transform(spec);
        double max_err = 0;
        for (std::size_t i = 0; i < N; ++i) {
            double e = (signal[i] - recon[i]).norm();
            if (e > max_err) max_err = e;
        }

        printf("  %-5zu %8.3f   %8.3f    %5.1fx     %.2e\n",
               N, naive_ms, fast_ms, naive_ms/fast_ms, max_err);
    }

    std::cout << "\nQuaternion raw throughput:\n";
    constexpr int QI = 10'000'000;
    Quaternion q1(1,2,3,4), q2 = Quaternion(5,6,7,8).normalize(), acc = q1;
    auto t0 = Clock::now();
    for (int i = 0; i < QI; ++i) acc *= q2;
    double ms = std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
    printf("  %dM Hamilton products: %.1f ms (%.1f M/s)\n", QI/1000000, ms, QI/(ms*1e-3)/1e6);
}

// ── Complete analysis ───────────────────────────────────────────────────────

static void run_complete_analysis(const std::string& audio_file,
                                  const std::string& matrix_type,
                                  int frame_length, int hop_length)
{
    std::cout << std::string(80, '=') << "\n"
              << "                    DQLCT SPEECH PROCESSING (HPC C++)\n"
              << "          Complete Analysis with IS-CosH & Spectrum Computation\n"
              << std::string(80, '=') << "\n";

    // Create output directory
    std::filesystem::create_directories("output");

    DQLCTSpeechProcessor processor(16000, frame_length, hop_length, matrix_type);

    std::vector<double> audio;
    if (!audio_file.empty()) {
        try {
            audio = processor.load_audio(audio_file);
        } catch (const std::exception& e) {
            std::cerr << "⚠ Could not load " << audio_file << ": " << e.what() << "\n";
            std::cout << "  Generating synthetic speech for demonstration...\n";
            audio = generate_synthetic_speech(16000, 3.0);
        }
    } else {
        std::cout << "\nNo audio file specified. Generating synthetic speech...\n";
        audio = generate_synthetic_speech(16000, 3.0);
    }

    // Process
    auto results = processor.process_audio(audio, true);

    // Save spectrum data
    std::cout << "\n" << std::string(70, '=') << "\n"
              << "SAVING RESULTS\n"
              << std::string(70, '=') << "\n";

    if (!results.frame_results.empty()) {
        auto spec_matrix = get_dqlct_spectrum_matrix(results.frame_results);
        save_spectrum_binary(spec_matrix, "output/dqlct_spectra.bin");

        auto mag_db = get_dqlct_magnitude_db(results.frame_results);
        std::size_t n_bins = results.frame_results[0].spectrum.size();
        save_magnitude_csv(mag_db, results.frame_results.size(), n_bins,
                          "output/dqlct_magnitude.csv");
    }

    // Save reconstructed audio as WAV
    std::size_t recon_len = results.reconstructed_signal.size();
    if (recon_len > 0) {
        save_wav(results.reconstructed_signal.w(), recon_len,
                 processor.sr(), "output/dqlct_reconstructed.wav");
    }

    export_results_summary(
        results.stats, results.sr, results.frame_length, results.hop_length,
        results.matrix_type, results.audio.size(), results.frame_results.size(),
        "output/dqlct_summary.txt");

    // Compute overall IS-CosH distance
    std::cout << "\n" << std::string(70, '=') << "\n"
              << "COMPUTING OVERALL IS-COSH DISTANCE\n"
              << std::string(70, '=') << "\n";

    std::size_t min_len = std::min(audio.size(), results.reconstructed_signal.size());
    std::vector<double> recon_audio(min_len);
    std::memcpy(recon_audio.data(), results.reconstructed_signal.w(),
                min_len * sizeof(double));

    double overall_iscosh = is_cosh_distance(
        audio.data(), recon_audio.data(), min_len, 512);

    std::cout << "\nOverall IS-CosH Distance: " << overall_iscosh << "\n"
              << "(Lower values indicate better reconstruction quality)\n";

    // Final summary
    double duration = static_cast<double>(audio.size()) / processor.sr();
    double rtf = (results.stats.total_time > 0) ? duration / results.stats.total_time : 0.0;

    std::cout << "\n" << std::string(80, '=') << "\n"
              << "ANALYSIS COMPLETE — SUMMARY\n"
              << std::string(80, '=') << "\n\n"
              << "✓ Audio processed: " << duration << " seconds\n"
              << "✓ Frames analyzed: " << results.frame_results.size() << "\n"
              << "✓ Mean reconstruction error: " << results.stats.mean_error << "\n"
              << "✓ Max reconstruction error: " << results.stats.max_error << "\n"
              << "✓ Processing time: " << results.stats.total_time << " seconds\n"
              << "✓ Real-time factor: " << rtf << "x\n"
              << "✓ IS-CosH Distance: " << overall_iscosh << "\n\n"
              << "✓ Generated files:\n"
              << "  - output/dqlct_spectra.bin        (Spectrum data, binary)\n"
              << "  - output/dqlct_magnitude.csv      (Magnitude dB, CSV)\n"
              << "  - output/dqlct_reconstructed.wav   (Reconstructed audio)\n"
              << "  - output/dqlct_summary.txt        (Text summary)\n\n"
              << std::string(80, '=') << "\n"
              << "                         ALL DONE!\n"
              << std::string(80, '=') << "\n";
}

// ── Main ────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    // Parse arguments
    std::string mode;
    std::string audio_file;
    std::string matrix_type = "Fractional_45deg";
    int frame_length = 512;
    int hop_length   = 256;
    int threads      = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            print_help();
            return 0;
        } else if (arg == "--quick") {
            mode = "quick";
        } else if (arg == "--demo") {
            mode = "demo";
        } else if (arg == "--benchmark") {
            mode = "benchmark";
        } else if (arg == "--file" && i + 1 < argc) {
            audio_file = argv[++i];
            if (mode.empty()) mode = "full";
        } else if (arg == "--matrix" && i + 1 < argc) {
            matrix_type = argv[++i];
        } else if (arg == "--frame-length" && i + 1 < argc) {
            frame_length = std::atoi(argv[++i]);
        } else if (arg == "--hop-length" && i + 1 < argc) {
            hop_length = std::atoi(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_help();
            return 1;
        }
    }

    // Set OpenMP threads
#ifdef _OPENMP
    if (threads > 0) {
        omp_set_num_threads(threads);
    }
    std::cout << "OpenMP threads: " << omp_get_max_threads() << "\n";
#else
    std::cout << "OpenMP: not available (single-threaded mode)\n";
#endif

    // Dispatch
    if (mode == "quick") {
        return run_quick_test(matrix_type, frame_length, hop_length);
    } else if (mode == "demo") {
        run_demo();
        return 0;
    } else if (mode == "benchmark") {
        run_benchmark(frame_length, matrix_type);
        return 0;
    } else {
        // Default: complete analysis
        run_complete_analysis(audio_file, matrix_type, frame_length, hop_length);
        return 0;
    }
}
