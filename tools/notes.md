# NCNN 部署踩坑记录

## 坑1: onnx2ncnn 转换的模型数值错误

用 ncnn 自带的 onnx2ncnn 转换 ultralytics 导出的 ONNX，0 个 UnsupportedOp、转换"成功"，
但推理结果完全错误（类别分数被压制到 0.13 以下、坐标错乱）。

定位：先用 ONNX Runtime 打印真值（anchor8135 = [480.16, 195.17, ..., 0.841]），
再在 C++ 打印 ncnn 原始输出对比，发现数值不一致 -> 判定转换图有错。
解法：改用 ultralytics 官方 pnnx 导出链（model.export(format='ncnn')），数值与 ONNX 一致。

## 坑2: ncnn Mat 的 CHW 布局

ncnn::Mat(w, h, c) 存储是通道在外（CHW），stb_image 读取的是 RGB 交错（HWC）。
直接把 HWC 缓冲塞进 Mat 导致通道错乱——坐标看着正常，类别分数被严重压制。
解法：逐通道搬运 input.channel(c)[i] = hwc[i*3+c]。

## 验证方法

同一张图三条链交叉验证：ORT conf 0.841 / 官方 NCNN conf 0.841 / 本项目 C++ conf 0.839，
框坐标一致 -> 部署正确。
