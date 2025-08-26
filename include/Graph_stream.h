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

class GraphStream {
   public:
    // 单例模式
    GraphStream(const GraphStream&) = delete;             // 删除拷贝构造
    GraphStream& operator=(const GraphStream&) = delete;  // 删除拷贝赋值
    // ~GraphStream();
    void addNode(BaseNode* node);
    void addDependency(BaseNode* current_node, BaseNode* dependent_input_node);
    void execute();
    void waitForCompletion();
    std::vector<int> getOutput(BaseNode* node);
    static GraphStream& getInstance();

   private:
    GraphStream() : threadPool_(nullptr) {};  // 构造函数
    ~GraphStream();
    std::unordered_set<BaseNode*> nodes_;
    std::unordered_map<BaseNode*, std::vector<BaseNode*>> node_successors_;
    std::unordered_map<BaseNode*, int> inDegree_;
    int completed_node_count = 0;
    // 线程安全
    std::mutex nodes_mutex;
    std::mutex successor_mutex;
    std::mutex completed_mutex;
    std::condition_variable cv;
    std::unique_ptr<ThreadPoolInterface> threadPool_;

    // 线程启动
    void startNodeExecution(BaseNode* node);
};