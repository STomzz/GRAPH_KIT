#pragma once
#include <initializer_list>
#include <iostream>
#include <memory>
#include <vector>

// 非模板基类,用于存储数据
class DataBase {
   public:
    DataBase() = default;
    virtual ~DataBase() = default;
    virtual size_t size() const = 0;
}

template <class T>
class Data : public DataBase {
   public:
    // 构造函数
    Data(const std::shared_ptr<T[]> data, size_t size) : data_(std::move(data)), size_(size) {}
    Data(std::initializer_list<T> list) {
        size_ = list.size();
        data_ = std::shared_ptr<T[]>(new T[size_], std::default_delete<T[]>());
        std::copy(list.begin(), list.end(), data_.get());
    }
    // 析构函数
    ~Data() override = default;

    // 获取数据大小
    size_t size() const override { return size_; }

    void* GetDataPoint() override { return data_.get(); }

    T& operator[](size_t index) { return data_[index]; }

   private:
    std::shared_ptr<T[]> data_;
    size_t size_;
};