#include <iostream>
#include <vector>
#include "Conv2d.h"
#include "Graph_stream.h"
#include "InputNode.h"
#include "Softmax.h"
#include "Specific_Node.h"

int main() {
    std::cout << "Testing int type template:" << std::endl;
    try {
        // 创建输入数据
        std::vector<int> data1 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        std::vector<int> data2 = {0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        auto* inputNode1 = new InputNode<int>(data1);
        auto* inputNode2 = new InputNode<int>(data2);
        auto* multiNode = new MultiplyBy2Node<int>();
        auto* addNode = new AddNode<int>();

        // 创建Conv2D节点
        int kernelSize = 3;
        std::vector<std::vector<int>> kernel = {{1, 0, -1}, {2, 0, -2}, {1, 0, -1}};  // 3x3卷积核
        auto* conv2dNode = new Conv2d<int>(kernelSize, kernel, 1, 0);

        // 创建softmax节点
        auto* softmaxNode = new Softmax<int>();

        GraphStream<int>& graph = GraphStream<int>::getInstance();

        // graph.addDependency(multiNode, inputNode1);
        graph.addDependency(addNode, inputNode1);
        graph.addDependency(addNode, inputNode2);
        graph.addDependency(conv2dNode, addNode);
        // graph.addDependency(softmaxNode, conv2dNode);

        graph.execute();
        graph.waitForCompletion();

        // 获取并输出结果
        std::vector<int> result = graph.getOutput(conv2dNode);
        std::cout << "Int type result (first 5 values): ";
        for (int i = 0; i < 5 && i < result.size(); ++i) {
            std::cout << result[i] << " ";
        }
        std::cout << std::endl;
    } catch (const std::exception& e) {
        std::cout << "Int type test failed: " << e.what() << std::endl;
        return 1;
    }

    std::cout << "\nTesting float type template:" << std::endl;
    try {
        // 创建输入数据
        std::vector<float> data1 = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f};
        std::vector<float> data2 = {0.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f};
        auto* inputNode1 = new InputNode<float>(data1);
        auto* inputNode2 = new InputNode<float>(data2);
        auto* multiNode = new MultiplyBy2Node<float>();
        auto* addNode = new AddNode<float>();

        // 创建Conv2D节点
        int kernelSize = 3;
        std::vector<std::vector<float>> kernel = {{1.1f, 0.0f, -1.0f}, {2.0f, 0.0f, -2.0f}, {1.0f, 0.0f, -1.0f}};  // 3x3卷积核
        auto* conv2dNode = new Conv2d<float>(kernelSize, kernel, 1, 0);

        // 创建softmax节点
        auto* softmaxNode = new Softmax<float>();

        GraphStream<float>& graph = GraphStream<float>::getInstance();

        graph.addDependency(multiNode, inputNode1);
        graph.addDependency(addNode, inputNode1);
        graph.addDependency(addNode, inputNode2);
        graph.addDependency(conv2dNode, addNode);
        graph.addDependency(softmaxNode, conv2dNode);

        graph.execute();
        graph.waitForCompletion();

        // 获取并输出结果
        std::vector<float> result = graph.getOutput(conv2dNode);
        std::cout << "Float type result (first 5 values): ";
        for (int i = 0; i < 5 && i < result.size(); ++i) {
            std::cout << result[i] << " ";
        }
        std::cout << std::endl;
    } catch (const std::exception& e) {
        std::cout << "Float type test failed: " << e.what() << std::endl;
        return 1;
    }

    std::cout << "\nAll tests completed successfully!" << std::endl;
    return 0;
}