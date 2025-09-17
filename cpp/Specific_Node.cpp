#include "Specific_Node.h"

// MultiplyBy2Node模板实现
template<typename T>
MultiplyBy2Node<T>::MultiplyBy2Node() : BaseNode<T>() {}

template<typename T>
void MultiplyBy2Node<T>::execute() {
    if (this->getInputNodes().empty()) {
        throw std::runtime_error("MultiplyBy2Node requires at least one input");
    }
    size_t size = this->getInputNodes()[0]->getOutput().size();
    {
        std::lock_guard<std::mutex> lock(this->outputMutex_);
        this->output_.resize(size, 0);
        for (size_t i = 0; i < size; ++i) {
            this->output_[i] = this->getInputNodes()[0]->getOutput()[i] * 2;
        }
    }
}

// AddNode模板实现
template<typename T>
AddNode<T>::AddNode() : BaseNode<T>() {}

template<typename T>
void AddNode<T>::execute() {
    if (this->getInputNodes().empty()) {
        throw std::runtime_error("AddNode requires at least one input");
    }
    size_t size = this->getInputNodes()[0]->getOutput().size();
    // 校验所有输入的输出长度是否一致
    for (const auto input : this->getInputNodes()) {
        if (input->getOutput().size() != size) {
            throw std::runtime_error("All inputs to AddNode must have the same output size");
        }
    }
    {
        std::lock_guard<std::mutex> lock(this->outputMutex_);
        this->output_.resize(size, 0);
        for (auto input : this->getInputNodes()) {
            for (size_t i = 0; i < this->output_.size(); ++i) {
                this->output_[i] += input->getOutput()[i];
            }
        }
    }
}

// 显式实例化，支持int和float类型
template class MultiplyBy2Node<int>;
template class MultiplyBy2Node<float>;
template class AddNode<int>;
template class AddNode<float>;
