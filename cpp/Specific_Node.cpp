#include "Specific_Node.h"
// 示例实现
MultiplyBy2Node::MultiplyBy2Node() : BaseNode() {}

void MultiplyBy2Node::execute() {
    if (getInputNodes().empty()) {
        throw std::runtime_error("MultiplyBy2Node requires at least one input");
    }
    size_t size = getInputNodes()[0]->getOutput().size();
    {
        std::lock_guard<std::mutex> lock(outputMutex_);
        output_.resize(size, 0);
        for (int i = 0; i < size; ++i) {
            output_[i] = getInputNodes()[0]->getOutput()[i] * 2;
        }
    }
}

AddNode::AddNode() : BaseNode() {}

void AddNode::execute() {
    if (getInputNodes().empty()) {
        throw std::runtime_error("AddNode requires at least one input");
    }
    size_t size = getInputNodes()[0]->getOutput().size();
    // 校验所有输入的输出长度是否一致
    for (const auto input : getInputNodes()) {
        if (input->getOutput().size() != size) {
            throw std::runtime_error("All inputs to AddNode must have the same output size");
        }
    }
    {
        std::lock_guard<std::mutex> lock(outputMutex_);
        output_.resize(size, 0);
        for (auto input : getInputNodes()) {
            for (int i = 0; i < output_.size(); ++i) {
                output_[i] += input->getOutput()[i];
            }
        }
    }
}
