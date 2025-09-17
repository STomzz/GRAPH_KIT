#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>
#pragma once

template<typename T>
class BaseNode {
   public:
    // BaseNode(int id, int type, int x, int y);
    virtual ~BaseNode() = default;
    virtual void execute() = 0;

    // 线程安全获取输出
    const std::vector<T>& getOutput() const;
    virtual const std::vector<BaseNode<T>*>& getInputNodes() const;
    void setRemainDependencies(int num);
    bool isReady();
    void addInput(BaseNode<T>* input);

   protected:
    std::vector<BaseNode<T>*> inputs_;           // 当前节点依赖的输入节点列表
    std::vector<T> output_;                      // 模板类型的数据包
    mutable std::mutex outputMutex_;             // 使用mutable确保const函数中可以修改该非const变量
    std::atomic<int> remaining_dependencies{0};  // 原子变量确保线程安全
    BaseNode();                                  // 构造函数，初始化输入节点
};

// 声明int和float类型的特化
using BaseNodeInt = BaseNode<int>;
using BaseNodeFloat = BaseNode<float>;