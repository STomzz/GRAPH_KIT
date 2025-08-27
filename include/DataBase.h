#pragma once
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeindex>
#include <typeinfo>
#include <unordered_map>
#include <variant>
#include <vector>

// 非模板基类,用于存储数据
class DataBase {
   public:
    virtual ~DataBase() = default;
    virtual std::shared_ptr<void[]> GetDataPoint() = 0;
    virtual size_t GetSize() = 0;
}

template <class T>
class Data : public DataBase {
   public:
    Data(std::vector<T>&& data) {
        if (!data.empty()) {
            size_ = data.size();
            data_ = std::make_shared<T[]>(data.data(), size_);
            data = std::vector<T>();  // 清空data的所有权,size=0
        }
    }
    void* GetDataPoint() override { return data_.get(); }

    std::shared_ptr<T[]> GetData() { return data_; }

    size_t GetSize() override { return size_; }

   private:
    std::shared_ptr<T[]> data_;
    size_t size_;
};