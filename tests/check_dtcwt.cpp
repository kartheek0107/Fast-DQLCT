#include "baselines/dtcwt.hpp"
#include <iostream>
#include "baselines/wavelet_shrinkage.hpp"
#include <iomanip>
int main(int argc,char**) {
    std::size_t n; int levels; double threshold;
    while (std::cin >> n >> levels >> threshold) {
        std::vector<double> x(n);
        for (auto& v:x) std::cin >> v;
        auto y=argc>1 ? dqlct::baselines::WaveletShrinkage(dqlct::baselines::WaveletShrinkage::WaveletType::DB4,levels).denoise(x,threshold)
                      : dqlct::baselines::DTCWTDenoise(levels).denoise(x,threshold);
        for (double v:y) std::cout << std::setprecision(17) << v << ' ';
        std::cout << '\n';
    }
}
