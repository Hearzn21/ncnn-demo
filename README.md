# ncnn-demo

YOLOv8 钢材缺陷检测模型的 NCNN C++ 端侧推理（移动端/嵌入式推理框架）。

## 结果

- 模型：P1 项目的 yolov8s 缺陷检测模型（NEU-DET 6 类）
- 转换：ultralytics pnnx 导出（`model.export(format='ncnn')`）
- 推理：纯 C++（ncnn + stb_image，无 OpenCV 依赖），letterbox 预处理 + DFL 解码输出 + NMS
- **一致性验证**：与官方 NCNN 推理逐像素一致（patches conf 0.839 / 0.426，框坐标完全对齐）

## 两个关键踩坑（详见 tools/notes.md）

1. `onnx2ncnn` 直接转换会得到数值错误的图（分数被压制）→ 必须走 **pnnx** 官方导出链；
2. ncnn 的 `Mat` 是 **CHW 布局**，图片数据是 HWC（RGB 交错）——必须逐通道搬运，否则通道错乱。

## 构建运行（Windows）

```bash
# 1. 下载 ncnn 预编译包 (ncnn-20240820-windows-vs2022) 到 third_party/
# 2. 模型转换 (需要 pnnx)
python -c "from ultralytics import YOLO; YOLO('best.pt').export(format='ncnn')"
# 3. 编译
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
# 4. 运行
build\Release\ncnn_demo.exe input.jpg output.jpg best.param best.bin
```

## 目录

```
main.cpp       # 推理代码（含 letterbox/解码/NMS）
best.param     # pnnx 导出的模型结构
best.bin       # pnnx 导出的权重
tools/notes.md # 踩坑记录
```
