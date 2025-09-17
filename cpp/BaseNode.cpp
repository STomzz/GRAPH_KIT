#include "BaseNode.h"

template<typename T>
BaseNode<T>::BaseNode() {}

template<typename T>
const std::vector<BaseNode<T>*>& BaseNode<T>::getInputNodes() const {
    return inputs_;
}

template<typename T>
void BaseNode<T>::setRemainDependencies(int num) {
    remaining_dependencies.store(num);
}

template<typename T>
bool BaseNode<T>::isReady() {
    // 修改为原子操作，确保线程安全
    return remaining_dependencies.fetch_sub(1) == 1;
}

template<typename T>
const std::vector<T>& BaseNode<T>::getOutput() const {
    std::lock_guard<std::mutex> lock(outputMutex_);
    return output_;
}

template<typename T>
void BaseNode<T>::addInput(BaseNode<T>* input) {
    if (input)
        inputs_.emplace_back(input);
}

// 显式实例化，支持int和float类型
template class BaseNode<int>;
template class BaseNode<float>;
