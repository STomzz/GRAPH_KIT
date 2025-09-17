#include "Softmax.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

template<typename T>
Softmax<T>::Softmax() : BaseNode<T>() {}

template<typename T>
std::vector<T> Softmax<T>::run(const std::vector<T>& input) {
    // 为了防止数值溢出，先减去最大值
    T maxVal = *std::max_element(input.begin(), input.end());

    // 计算指数
    std::vector<double> expValues(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        expValues[i] = std::exp(input[i] - maxVal);
    }

    // 计算总和
    double sumExp = std::accumulate(expValues.begin(), expValues.end(), 0.0);

    // 计算softmax
    std::vector<T> result(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        result[i] = static_cast<T>(expValues[i] / sumExp);
    }

    return result;
}

template<typename T>
void Softmax<T>::execute() {
    const auto& inputNode = this->getInputNodes();
    if (inputNode.size() != 1) {
        throw std::runtime_error("Softmax must have exactly one input node");
    }
    const auto& inputData = inputNode[0]->getOutput();
    if (inputData.empty()) {
        throw std::runtime_error("Softmax input cannot be empty");
    }

    auto result = run(inputData);

    std::lock_guard<std::mutex> lock(this->outputMutex_);
    this->output_ = std::move(result);
}

// 显式实例化，支持int和float类型
template class Softmax<int>;
template class Softmax<float>;