# BaiKai 内核优化

本次移植使用 llama.cpp 官方提交 `525dba5653262812d0a607e9ef1d81a9c74a2fee`。迁移范围取自 BaiInf `19b2b51ad07f6a7090fb19d178cbc168b484d1f7` 相对其上游 `26c4f74c721af944961d61e71f27a9ad41021027` 的八个 GPU 文件。构建时不读取旧引擎。上游 MMQ 布局、共享内存计算、BF16 和跳过专家的通用处理继续由 ggml 维护。

- [算子](kernels/hip)实现转置前缀拼接、专家按列归约、Top-8 分组和固定 K 的量化矩阵乘。Linux HIP 图捕获时的 F32 跨步复制修正在 `ggml/src/ggml-cuda/cpy.cu`，避开捕获中的二维异步复制。
- [形状条件](models/gfx1151.h)根据张量和设备限制匹配，不依据模型名。普通专家列表可能有负索引。只有能证明为完整排序前缀的视图才进入快速分组。至多 1024 个 token 使用四个 wave，更长的输入使用分块直方图、前缀和与散射。
- [条件清单](runtime/optimizations.json)描述编译候选。Linux HIP 的 gfx1151 优化默认开启。Windows HIP 只编入拼接和归约两项，默认关闭。对应开关接受 `0` 或 `1`，在进程启动前设置，取值及适用条件见清单。`BAIKAI_MMQ=0` 同时关闭自定义分块宽度和固定 K 内核。关闭 `BAIKAI_PARITY_IDS` 后专家乘法不使用固定 K 内核。图捕获修正不受性能开关控制。

在内核根目录运行主机回归，覆盖长度边界、形状、分块和专家索引来源。

```sh
cmake -S baikai/tests -B build/baikai-tests
cmake --build build/baikai-tests --config Release
ctest --test-dir build/baikai-tests -C Release --output-on-failure
```

升级上游后，先核对 MMQ 的线程数、共享内存、分块接口和专家索引布局。目标机还需对照开关两侧的输出，覆盖 32/33、1024/1025、2048/2049 和 4096/4097 个 token、热专家、尾块、跳过专家及图重放。编译结果和主机回归均不能代替 GPU 正确性验收。
