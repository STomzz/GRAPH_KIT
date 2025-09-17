#include "Graph_stream.h"

template<typename T>
GraphStream<T>& GraphStream<T>::getInstance() {
    static GraphStream<T> instance;
    return instance;
}

template<typename T>
GraphStream<T>::~GraphStream() {
    // waitForCompletion();
    for (auto& node : nodes_) {
        delete node;
    }
    nodes_.clear();

    std::lock_guard<std::mutex> lock(nodes_mutex);
    node_successors_.clear();
    inDegree_.clear();
}

template<typename T>
void GraphStream<T>::addNode(BaseNode<T>* node) {
    if (!node) {
        throw std::invalid_argument("Node cannot be null");
    }
    std::lock_guard<std::mutex> lock(nodes_mutex);
    if (nodes_.count(node) == 0) {
        nodes_.insert(node);
        inDegree_[node] = 0;
    }
}

template<typename T>
void GraphStream<T>::addDependency(BaseNode<T>* current_node, BaseNode<T>* dependent_input_node) {
    if (!current_node || !dependent_input_node) {
        throw std::invalid_argument("Nodes cannot be null");
    }
    addNode(current_node);
    addNode(dependent_input_node);
    {
        current_node->addInput(dependent_input_node);
        // node_successors_ 未做重复性检查
        std::lock_guard<std::mutex> lock(successor_mutex);
        node_successors_[dependent_input_node].push_back(current_node);
        inDegree_[current_node]++;
    }
}

template<typename T>
void GraphStream<T>::startNodeExecution(BaseNode<T>* node) {
    // 确保线程池只初始化一次
    if (!threadPool_) {
        threadPool_ = std::make_unique<ThreadPoolInterface>(4);
    }

    std::function<void()> task = [this, node]() {
        try {
            node->execute();
        } catch (const std::exception& e) {
            std::cerr << "[ERROR]this node startNodeExecution failed:" << e.what() << std::endl;
            // 强制结束等待
            std::lock_guard<std::mutex> lock(completed_mutex);
            completed_node_count++;
            cv.notify_all();
        }
        // 通知后继节点
        {
            std::lock_guard<std::mutex> lock_successor(successor_mutex);
            if (node_successors_.count(node)) {
                for (auto successor : node_successors_[node]) {
                    // 若后继的节点满足条件，则启动线程
                    if (successor->isReady()) {
                        startNodeExecution(successor);
                    }
                }
            }
        }
        {
            std::lock_guard<std::mutex> lock(completed_mutex);
            // 计数已完成的node数量
            completed_node_count++;
        }
        cv.notify_all();
    };

    threadPool_->enqueue(std::move(task));
}

template<typename T>
void GraphStream<T>::execute() {
    std::lock_guard<std::mutex> lock(nodes_mutex);
    for (const auto& [node, degree] : inDegree_) {
        node->setRemainDependencies(degree);
    }
    for (const auto& [node, degree] : inDegree_) {
        if (degree == 0) {
            startNodeExecution(node);
        }
    }
}

template<typename T>
void GraphStream<T>::waitForCompletion() {
    std::unique_lock<std::mutex> lock(completed_mutex);
    cv.wait(lock, [this]() {
        std::lock_guard<std::mutex> nodes_lock(nodes_mutex);
        return completed_node_count == nodes_.size(); });
}

template<typename T>
std::vector<T> GraphStream<T>::getOutput(BaseNode<T>* node) {
    return node->getOutput();
}

// 显式实例化，支持int和float类型
template class GraphStream<int>;
template class GraphStream<float>;