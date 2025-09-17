#pragma once
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "BaseNode.h"

#include "ThreadPoolInterface.h"

template <typename T>
class GraphStream {
   public:
    // 单例模式
    GraphStream(const GraphStream&) = delete;             // 删除拷贝构造
    GraphStream& operator=(const GraphStream&) = delete;  // 删除拷贝赋值
    // ~GraphStream();
    void addDependency(BaseNode<T>* current_node, BaseNode<T>* dependent_input_node);
    void execute();
    void waitForCompletion();
    std::vector<T> getOutput(BaseNode<T>* node);
    static GraphStream& getInstance();

   private:
    GraphStream() : threadPool_(nullptr) {};  // 构造函数
    ~GraphStream();
    void addNode(BaseNode<T>* node);

    std::unordered_set<BaseNode<T>*> nodes_;
    std::unordered_map<BaseNode<T>*, std::vector<BaseNode<T>*>> node_successors_;
    std::unordered_map<BaseNode<T>*, int> inDegree_;
    int completed_node_count = 0;
    // 线程安全
    std::mutex nodes_mutex;
    std::mutex successor_mutex;
    std::mutex completed_mutex;
    std::condition_variable cv;
    std::unique_ptr<ThreadPoolInterface> threadPool_;

    // 线程启动
    void startNodeExecution(BaseNode<T>* node);
};

// 声明int和float类型的特化
using GraphStreamInt = GraphStream<int>;
using GraphStreamFloat = GraphStream<float>;