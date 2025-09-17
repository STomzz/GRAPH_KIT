#include "InputNode.h"

template<typename T>
InputNode<T>::InputNode(std::vector<T>& data) : BaseNode<T>(), data_(data) {}

template<typename T>
void InputNode<T>::execute() {
    std::lock_guard<std::mutex> lock(this->outputMutex_);
    this->output_ = data_;
}

// 显式实例化，支持int和float类型
template class InputNode<int>;
template class InputNode<float>;


