# ====添加头文件====
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/layer_include
)

# ====添加源文件====
file(GLOB_RECURSE Source_files
    ${CMAKE_SOURCE_DIR}/src/*.cpp
)

# 排除模板测试文件
list(FILTER Source_files EXCLUDE REGEX "template_test.cpp")

# 主测试可执行文件
add_executable(mytest ${Source_files})

# 模板测试可执行文件
add_executable(template_test 
    ${CMAKE_SOURCE_DIR}/src/template_test.cpp
)

target_link_libraries(mytest Graph_KIT layer_node)
target_link_libraries(template_test Graph_KIT layer_node)