#pragma once
#include "BaseNode.h"
#include <vector>

template<typename T>
class Conv2d : public BaseNode<T>
{
public:
    Conv2d(int kernelSize,
           const std::vector<std::vector<T>> &kernel,
           int stride = 1,
           int padding = 0);

    void execute() override;

private:
    int kernelSize_;
    int stride_;
    int padding_;
    std::vector<std::vector<T>> kernel_;

    // 辅助函数：执行卷积操作
    std::vector<T> run(const std::vector<T> &input, int inputWidth, int inputHeight);
};

// 声明int和float类型的特化
using Conv2dInt = Conv2d<int>;
using Conv2dFloat = Conv2d<float>;