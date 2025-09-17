#pragma once
#include <vector>
#include "BaseNode.h"

template<typename T>
class Softmax : public BaseNode<T> {
   public:
    Softmax();

    void execute() override;

   private:
    // 辅助函数：执行softmax操作
    std::vector<T> run(const std::vector<T>& input);
};

// 声明int和float类型的特化
using SoftmaxInt = Softmax<int>;
using SoftmaxFloat = Softmax<float>;