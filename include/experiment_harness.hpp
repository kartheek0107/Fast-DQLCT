#pragma once
// Paired Monte Carlo evaluation. Every method receives the same observations.
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "adaptive_denoiser.hpp"
#include "boom_generator.hpp"
#include "noise_mixer.hpp"
#include "metrics.hpp"
#include "spectral_distance.hpp"
#include "tdoa_estimator.hpp"
#include "baselines/dtcwt.hpp"
#include "baselines/wavelet_shrinkage.hpp"
#include "baselines/vmd.hpp"

namespace dqlct {
struct ExperimentConfig {
    int n_monte_carlo=100;
    std::vector<double> snr_levels={-15,-12.5,-10,-7.5,-5,-2.5,0,2.5,5,7.5,10};
    std::vector<std::string> methods={"DQLCT","ScalarLCT","StaticQFT","SoftDQLCT",
        "Wavelet","DTCWT","RawCC","GCC_PHAT"};
    int frame_length=512;
    double boom_duration_ms=40, sample_rate=16000, station_delay=17.3;
    std::string waveform="nwave", noise="white";
    bool varied=false;
    uint64_t seed_offset=10000000;
    std::string output_csv="output/experiment3_results.csv";
};
struct TrialResult {
    std::string method;
    double snr_db;
    int trial;
    double rmse,signal_power,is_cosh,spectral_entropy,tdoa_error,peak_prominence,elapsed_sec;
    double chirp_beta,delay_true,delay_estimated;
};
class ExperimentHarness {
    ExperimentConfig config_;
public:
    explicit ExperimentHarness(const ExperimentConfig& config):config_(config) {}
    std::vector<TrialResult> run() const {
        if (config_.n_monte_carlo<1) throw std::invalid_argument("MC count must be positive");
        std::vector<TrialResult> results;
        for (std::size_t si=0;si<config_.snr_levels.size();++si) {
            std::vector<std::vector<TrialResult>> trials(config_.n_monte_carlo);
            #pragma omp parallel for schedule(dynamic,1)
            for (int trial=0;trial<config_.n_monte_carlo;++trial)
                trials[trial]=run_trial(config_.snr_levels[si],trial,
                    config_.seed_offset+si*100000+static_cast<uint64_t>(trial)*10);
            for (auto& trial:trials) for (auto& r:trial) results.push_back(std::move(r));
            std::cout<<config_.waveform<<'/'<<config_.noise<<" SNR "<<config_.snr_levels[si]
                     <<": "<<config_.n_monte_carlo<<" paired trials\n";
        }
        std::ofstream out(config_.output_csv);
        if (!out) throw std::runtime_error("Cannot write "+config_.output_csv);
        out<<std::setprecision(17)<<"method,snr_db,trial,rmse,signal_power,is_cosh,spectral_entropy,"
            "tdoa_error,peak_prominence,elapsed_sec,chirp_beta,delay_true,delay_estimated\n";
        for (const auto& r:results)
            out<<r.method<<','<<r.snr_db<<','<<r.trial<<','<<r.rmse<<','<<r.signal_power<<','
               <<r.is_cosh<<','<<r.spectral_entropy<<','<<r.tdoa_error<<','<<r.peak_prominence<<','
               <<r.elapsed_sec<<','<<r.chirp_beta<<','<<r.delay_true<<','<<r.delay_estimated<<'\n';
        return results;
    }
private:
    std::vector<TrialResult> run_trial(double snr,int trial,uint64_t seed) const {
        BoomParams bp;
        bp.duration_ms=config_.boom_duration_ms;bp.sample_rate=config_.sample_rate;
        bp.station_delay_samples=config_.station_delay;
        bp.shaped_chirp_f0=150;bp.shaped_chirp_f1=950;
        if (config_.varied) {
            std::mt19937_64 rng(seed+3);
            auto uniform=[&](double a,double b) {return std::uniform_real_distribution<double>(a,b)(rng);};
            bp.peak_pressure=uniform(70,130);bp.duration_ms=uniform(30,50);
            bp.station_delay_samples=uniform(-24,24);bp.rise_time_ms=uniform(.25,1);
            bp.shaped_chirp_f0=uniform(100,300);bp.shaped_chirp_f1=uniform(650,1100);
            if (trial%2) std::swap(bp.shaped_chirp_f0,bp.shaped_chirp_f1);
        }
        auto clean1=config_.waveform=="chirp" ? BoomGenerator::generate_shaped_boom(bp)
                   : config_.waveform=="friedlander" ? BoomGenerator::generate_friedlander(bp)
                   : BoomGenerator::generate_nwave(bp);
        auto clean2=BoomGenerator::fractional_delay(clean1,bp.station_delay_samples);
        auto n=clean1.size();NoiseMixer mixer;
        auto make_noise=[&](uint64_t s) {
            if (config_.noise=="pink") return mixer.generate_pink_noise(n,s);
            if (config_.noise=="wind") return mixer.generate_wind_noise(n,s);
            return mixer.generate_white_noise(n,s);
        };
        auto noise1=make_noise(seed),noise2=make_noise(seed+1);
        auto noisy1=mixer.mix(clean1.data(),noise1.data(),n,snr);
        auto noisy2=mixer.mix(clean2.data(),noise2.data(),n,snr);
        TDOAEstimator cc(false),phat(true);
        std::vector<TrialResult> results;
        for (const auto& method:config_.methods) {
            auto start=std::chrono::steady_clock::now();
            std::vector<double> d1,d2;double beta=0;
            if (method=="DQLCT" || method=="StaticQFT" || method=="ScalarLCT" || method=="SoftDQLCT") {
                auto mode=method=="StaticQFT" ? DenoiseMode::StaticQFT
                         : method=="ScalarLCT" ? DenoiseMode::ScalarLCT
                         : method=="SoftDQLCT" ? DenoiseMode::SoftThreshold : DenoiseMode::Adaptive;
                auto r=denoise_pair(noisy1.data(),noisy2.data(),n,mode);
                d1=std::move(r.first);d2=std::move(r.second);beta=r.chirp_beta;
            } else if (method=="Wavelet") {
                baselines::WaveletShrinkage method;
                d1=method.denoise(noisy1);d2=method.denoise(noisy2);
            } else if (method=="DTCWT") {
                baselines::DTCWTDenoise method;
                d1=method.denoise(noisy1);d2=method.denoise(noisy2);
            } else if (method=="VMD") {
                baselines::VMDDenoise method(4,2000,100);
                d1=method.denoise(noisy1);d2=method.denoise(noisy2);
            } else if (method=="RawCC" || method=="GCC_PHAT") {d1=noisy1;d2=noisy2;}
            else throw std::invalid_argument("Unknown method: "+method);
            auto delay=(method=="GCC_PHAT" ? phat : cc).estimate(d1,d2,bp.sample_rate);
            double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            auto power=compute_power_spectrum(d1.data(),n);
            results.push_back({method,snr,trial,metrics::rmse(clean1.data(),d1.data(),n),
                vector_dot(clean1.data(),clean1.data(),n)/double(n),
                is_cosh_distance(clean1.data(),d1.data(),n),metrics::spectral_entropy(power.data(),power.size()),
                std::abs(delay.delay_samples-bp.station_delay_samples),delay.peak_prominence,elapsed,
                beta,bp.station_delay_samples,delay.delay_samples});
        }
        return results;
    }
};
} // namespace dqlct
