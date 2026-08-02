#pragma once
// Standard orthogonal db4/sym8 filter-bank shrinkage with periodization.
// Coefficients from PyWavelets (see third_party/PyWavelets-LICENSE.txt).
#include <algorithm>
#include <cmath>
#include <bit>
#include <stdexcept>
#include <vector>
#include "../simd_math.hpp"
namespace dqlct::baselines {
class WaveletShrinkage {
public:
    enum class WaveletType { DB4, SYM8 };
    explicit WaveletShrinkage(WaveletType type=WaveletType::DB4,int max_levels=4)
        : levels_(max_levels>0 ? max_levels : 4) {
        if (levels_>20) throw std::invalid_argument("Wavelet levels must not exceed 20");
        if (type==WaveletType::DB4) {
            low_={-0.010597401785069032,0.0328830116668852,0.030841381835560764,-0.18703481171909309,-0.027983769416859854,0.6308807679298589,0.7148465705529157,0.2303778133088965};
            high_={-0.2303778133088965,0.7148465705529157,-0.6308807679298589,-0.027983769416859854,0.18703481171909309,0.030841381835560764,-0.0328830116668852,-0.010597401785069032};
        }
        if (type==WaveletType::SYM8) {
            low_={-0.0033824159510061256,-0.0005421323317911481,0.03169508781149298,0.007607487324917605,-0.1432942383508097,-0.061273359067658524,0.4813596512583722,0.7771857517005235,0.3644418948353314,-0.05194583810770904,-0.027219029917056003,0.049137179673607506,0.003808752013890615,-0.01495225833704823,-0.0003029205147213668,0.0018899503327594609};
            high_={-0.0018899503327594609,-0.0003029205147213668,0.01495225833704823,0.003808752013890615,-0.049137179673607506,-0.027219029917056003,0.05194583810770904,0.3644418948353314,-0.7771857517005235,0.4813596512583722,0.061273359067658524,-0.1432942383508097,-0.007607487324917605,0.03169508781149298,0.0005421323317911481,-0.0033824159510061256};
        }
    }
    std::vector<double> denoise(const double* signal,std::size_t n,double threshold=-1) const {
        if (!n) return {};
        std::size_t N=std::bit_ceil(n);
        std::vector<double> lo(N,0);std::copy_n(signal,n,lo.begin());
        std::vector<std::vector<double>> detail;
        for (int level=0;level<levels_ && lo.size()>=2;++level) {
            std::vector<double> a(lo.size()/2,0),d(a.size(),0);
            for (std::size_t i=0;i<a.size();++i)
                for (std::size_t k=0;k<low_.size();++k) {
                    auto j=index(i,k,lo.size());
                    a[i]+=low_[k]*lo[j];d[i]+=high_[k]*lo[j];
                }
            detail.push_back(std::move(d));lo=std::move(a);
        }
        if (detail.empty()) return lo;
        if (threshold<0) {
            auto abs_d=detail.front();for (auto& v:abs_d) v=std::abs(v);
            std::sort(abs_d.begin(),abs_d.end());
            double median=(abs_d[(abs_d.size()-1)/2]+abs_d[abs_d.size()/2])/2;
            threshold=median/.6745*std::sqrt(2*std::log(double(n)));
        }
        for (auto& d:detail) for (auto& v:d) v=std::copysign(std::max(0.0,std::abs(v)-threshold),v);
        for (auto it=detail.rbegin();it!=detail.rend();++it) {
            std::vector<double> output(2*lo.size(),0);
            for (std::size_t i=0;i<lo.size();++i)
                for (std::size_t k=0;k<low_.size();++k)
                    output[index(i,k,output.size())]+=low_[k]*lo[i]+high_[k]*(*it)[i];
            lo=std::move(output);
        }
        lo.resize(n);return lo;
    }
    std::vector<double> denoise(const std::vector<double>& x,double threshold=-1) const {
        return denoise(x.data(),x.size(),threshold);
    }
private:
    int levels_;
    std::vector<double> low_,high_;
    std::size_t index(std::size_t i,std::size_t k,std::size_t n) const {
        auto j=static_cast<std::ptrdiff_t>(2*i+low_.size()/2)-static_cast<std::ptrdiff_t>(k);
        auto size=static_cast<std::ptrdiff_t>(n);
        return static_cast<std::size_t>((j%size+size)%size);
    }
};
} // namespace dqlct::baselines
