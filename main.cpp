#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"

#include "net.h"
#include <algorithm>
#include <cstdio>
#include <vector>

struct Box {
    float x1, y1, x2, y2, conf;
    int cls;
};

static const char* CLASSES[] = {"crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"};

static float iou(const Box& a, const Box& b) {
    float x1 = std::max(a.x1, b.x1), y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2), y2 = std::min(a.y2, b.y2);
    float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
    float uni = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return inter / (uni + 1e-6f);
}

// 双线性 resize (RGB 三通道, 宽高自适应 letterbox)
static void letterbox(const unsigned char* src, int sw, int sh, int dw, int dh,
                      std::vector<float>& out, float& scale, int& pad_x, int& pad_y) {
    scale = std::min((float)dw / sw, (float)dh / sh);
    int nw = (int)(sw * scale), nh = (int)(sh * scale);
    pad_x = (dw - nw) / 2;
    pad_y = (dh - nh) / 2;
    out.assign(dw * dh * 3, 114.f / 255.f);
    for (int y = 0; y < nh; y++) {
        float sy = std::min((y + 0.5f) / scale - 0.5f, (float)sh - 1.f);
        int y0 = (int)sy;
        float fy = sy - y0;
        int y1 = std::min(y0 + 1, sh - 1);
        for (int x = 0; x < nw; x++) {
            float sx = std::min((x + 0.5f) / scale - 0.5f, (float)sw - 1.f);
            int x0 = (int)sx;
            float fx = sx - x0;
            int x1 = std::min(x0 + 1, sw - 1);
            for (int c = 0; c < 3; c++) {
                float v = (src[(y0 * sw + x0) * 3 + c] * (1 - fx) + src[(y0 * sw + x1) * 3 + c] * fx) * (1 - fy) +
                          (src[(y1 * sw + x0) * 3 + c] * (1 - fx) + src[(y1 * sw + x1) * 3 + c] * fx) * fy;
                out[(y * dw + x) * 3 + c] = v / 255.f;
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: ncnn_demo <input.jpg> <output.jpg> [param] [bin]\n");
        return 1;
    }
    const char* param = argc > 3 ? argv[3] : "best.param";
    const char* bin = argc > 4 ? argv[4] : "best.bin";

    int w = 0, h = 0, ch = 0;
    unsigned char* img = stbi_load(argv[1], &w, &h, &ch, 3);
    if (!img) { fprintf(stderr, "load image failed\n"); return 1; }

    ncnn::Net net;
    net.opt.num_threads = 4;
    if (net.load_param(param) || net.load_model(bin)) {
        fprintf(stderr, "load model failed\n");
        return 1;
    }

    const int D = 640;
    std::vector<float> in;
    float scale;
    int pad_x, pad_y;
    letterbox(img, w, h, D, D, in, scale, pad_x, pad_y);

    ncnn::Mat input(D, D, 3);
    // ncnn 布局为 CHW (通道在外), letterbox 输出为 HWC(RGB交错), 逐通道转换
    for (int c = 0; c < 3; c++) {
        float* ptr = input.channel(c);
        for (int i = 0; i < D * D; i++) ptr[i] = in[i * 3 + c];
    }

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", input);
    ncnn::Mat out;
    ex.extract("out0", out);
    printf("output dims=%d w=%d h=%d c=%d\n", out.dims, out.w, out.h, out.c);

    // output0: (1, 4+6, 8400) -> ncnn 布局 c=1, h=4+6, w=8400
    // 前4行 cx,cy,w,h(像素坐标), 后6行类别分数(已sigmoid)
    const int anchors = out.w;
    const int feats = out.h;
    const int nc = feats - 4;
    const float* base = out.channel(0);
    std::vector<Box> boxes;
    for (int a = 0; a < anchors; a++) {
        float cx = base[0 * anchors + a], cy = base[1 * anchors + a];
        float bw = base[2 * anchors + a], bh = base[3 * anchors + a];
        float conf = 0;
        int cls = -1;
        for (int c = 0; c < nc; c++) {
            float s = base[(4 + c) * anchors + a];
            if (s > conf) { conf = s; cls = c; }
        }
        if (conf < 0.25f) continue;
        float x1 = (cx - bw / 2 - pad_x) / scale;
        float y1 = (cy - bh / 2 - pad_y) / scale;
        float x2 = (cx + bw / 2 - pad_x) / scale;
        float y2 = (cy + bh / 2 - pad_y) / scale;
        boxes.push_back({x1, y1, x2, y2, conf, cls});
    }

    // 按置信度排序 + NMS
    std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) { return a.conf > b.conf; });
    std::vector<Box> kept;
    for (const auto& b : boxes) {
        bool ok = true;
        for (const auto& k : kept) {
            if (k.cls == b.cls && iou(b, k) > 0.45f) { ok = false; break; }
        }
        if (ok) kept.push_back(b);
    }

    // 画框 (stb 无绘图, 输出文本结果 + 保存原图)
    printf("检测到 %zu 个目标:\n", kept.size());
    for (const auto& b : kept) {
        printf("  %-16s conf=%.3f box=(%.0f,%.0f)-(%.0f,%.0f)\n", CLASSES[b.cls], b.conf, b.x1, b.y1, b.x2, b.y2);
    }
    stbi_write_jpg(argv[2], w, h, 3, img, 90);
    printf("原图已保存: %s\n", argv[2]);
    stbi_image_free(img);
    return 0;
}
