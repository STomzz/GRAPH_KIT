#include "BaseNode.h"

#pragma once

template<typename T>
class InputNode : public BaseNode<T> {
public:
    explicit InputNode(std::vector<T>& data);
    void execute() override;

private:
    std::vector<T> data_;
};

// 声明int和float类型的特化
using InputNodeInt = InputNode<int>;
using InputNodeFloat = InputNode<float>;
