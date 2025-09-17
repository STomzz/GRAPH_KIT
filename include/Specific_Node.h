
#include "BaseNode.h"

#pragma once

template<typename T>
class MultiplyBy2Node : public BaseNode<T> {
public:
    MultiplyBy2Node();
    void execute() override;
};

template<typename T>
class AddNode : public BaseNode<T> {
public:
    AddNode();
    void execute() override;
};

// 声明int和float类型的特化
using MultiplyBy2NodeInt = MultiplyBy2Node<int>;
using MultiplyBy2NodeFloat = MultiplyBy2Node<float>;
using AddNodeInt = AddNode<int>;
using AddNodeFloat = AddNode<float>;