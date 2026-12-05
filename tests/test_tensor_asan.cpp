// 直接包含生产源文件, 使匿名命名空间内的 Tensor / parse_attr_ini 可测
#include "../src/trt_yolo26_attr.cpp"

#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <fstream>

int main() {
    // test 1: FP16 -> FP32 -> FP16 容量回归 (修复前 ASan 报 heap-buffer-overflow)
    {
        yolo::Tensor t(1, 3, 4, 5, yolo::Tensor::Type::Float16);
        assert(t.bytes() == 1 * 3 * 4 * 5 * 2);
        t.to_float();
        assert(t.bytes() == 1 * 3 * 4 * 5 * 4);
        volatile float last = t.cpu<float>(0, 2, 3, 4)[0];  // 触及最后一个元素
        (void)last;
        t.to_half();
        assert(t.bytes() == 1 * 3 * 4 * 5 * 2);
        printf("test1 to_float/to_half capacity: PASS\n");
    }
    // test 2: resize 增长/缩小序列不越界
    {
        yolo::Tensor t(1, 8, 8, 8, yolo::Tensor::Type::Float32);
        t.resize(1, 16, 16, 16);
        t.set_to(1.0f);
        assert(t.cpu<float>(0, 15, 15, 15)[0] == 1.0f);
        t.resize(1, 4, 4, 4);
        t.set_to(2.0f);
        assert(t.cpu<float>(0, 3, 3, 3)[0] == 2.0f);
        printf("test2 resize grow/shrink: PASS\n");
    }
    // test 3: INI 属性定义解析 (与 docs/ini-format.md 同构)
    {
        const char* ini = "# attribute definition example\n"
                          "[class_2]\n"
                          "attr0_name=helmet\n"
                          "attr0_values=no,yes\n"
                          "attr1_name=type\n"
                          "attr1_values=bus,car\n"
                          "[class_0]\n";
        std::ofstream f("/tmp/yolo26_attr_test.ini");
        f << ini;
        f.close();
        std::unordered_map<int, std::vector<yolo::AttrDef>> defs;
        bool ok = yolo::parse_attr_ini("/tmp/yolo26_attr_test.ini", defs);
        assert(ok);
        assert(defs.size() == 1);           // class_0 空 section 不产出
        assert(defs.count(2) == 1);
        assert(defs[2].size() == 2);
        assert(defs[2][0].name == "helmet" && defs[2][0].values.size() == 2);
        assert(defs[2][1].name == "type" && defs[2][1].values[1] == "car");
        printf("test3 ini parser: PASS\n");
    }
    printf("ASAN_TEST_ALL_PASS\n");
    fflush(stdout);
    // 环境说明: 本机 macOS (darwin 27) 上 ASan 二进制退出时在 __cxa_finalize 中
    // oneTBB (libtbb.12.20) 析构会确定性 SEGV, 与被测代码无关 (纯链接 OpenCV 的最小
    // ASan 程序同样崩溃)。_Exit 跳过库析构以保证 exit 0; ASan 在执行期全程生效,
    // 堆越界检测不受影响。
    std::_Exit(0);
    return 0;  // 不可达
}
