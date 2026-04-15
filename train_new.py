"""
YOLOv11s + 单模态消融实验版 (Ablation Framework) - 究极解耦版
融合高分黑科技: SPD-Conv, 动态 NWD 损失, 多阶段退火(Close Mosaic), SAHI 切片推理

核心优势:
  1. 究极解耦: 所有黑科技 (NWD, 退火, 注意力, SPD) 均受命令行控制，完美支持严谨的消融实验！
  2. 原生引擎: 调用原生 YOLO.train()，享受最顶级的多进程与混精加速。
  3. 满血注意力: 内置 EMA, CBAM，通过 --attn 一键切换 (已剔除冗余的 SimAM)。
  4. 无缝序列化: 将所有自定义模块注册到全局，保证 best.pt 完美保存与重载。
"""

import argparse, os, torch
import torch.nn as nn
import numpy as np
import __main__

# =========================================================================
# 【模块 1：SPD-Conv 无损下采样】
# =========================================================================
class SPD(nn.Module):
    def __init__(self, inc, outc, k=3):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv
        self.spd_conv = Conv(inc * 4, outc, k, 1) 
        
    def forward(self, x):
        x = torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1)
        return self.spd_conv(x)

def patch_spd_conv(model_obj):
    from ultralytics.nn.modules.conv import Conv
    nn_model = model_obj.model.model if hasattr(model_obj, 'model') and hasattr(model_obj.model, 'model') else model_obj.model
    n = 0
    for i, m in enumerate(nn_model):
        if i == 0: continue 
        if isinstance(m, Conv) and hasattr(m, 'conv') and m.conv.stride == (2, 2):
            inc, outc, k = m.conv.in_channels, m.conv.out_channels, m.conv.kernel_size[0]
            spd = SPD(inc, outc, k=k).to(m.conv.weight.device)
            spd.i, spd.f, spd.type = m.i, m.f, m.type
            nn_model[i] = spd
            n += 1
    print(f"  [OK] 成功将 {n} 个跨步卷积替换为 SPD-Conv")

# =========================================================================
# 【模块 2：注意力机制矩阵 (EMA & CBAM)】
# =========================================================================
class EMA(nn.Module):
    def __init__(self, channels, factor=8):
        super(EMA, self).__init__()
        self.groups = factor if channels % factor == 0 else 1
        self.c_g = channels // self.groups
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(self.c_g, self.c_g)
        self.conv1x1 = nn.Conv2d(self.c_g, self.c_g, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(self.c_g, self.c_g, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.reshape(b * self.groups, self.c_g, h, w)
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, self.c_g, -1)
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, self.c_g, -1)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)

class ChannelAttention(nn.Module):
    def __init__(self, c, r=16):
        super().__init__(); self.pool = nn.AdaptiveAvgPool2d(1); self.maxp = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(c, max(1, c//r), 1, bias=False), nn.ReLU(), nn.Conv2d(max(1, c//r), c, 1, bias=False))
    def forward(self, x): return torch.sigmoid(self.fc(self.pool(x)) + self.fc(self.maxp(x)))

class SpatialAttention(nn.Module):
    def __init__(self, k=7): super().__init__(); self.conv = nn.Conv2d(2, 1, k, padding=k//2, bias=False)
    def forward(self, x): return torch.sigmoid(self.conv(torch.cat([torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]], 1)))

class CBAM(nn.Module):
    def __init__(self, c, r=16, k=7): super().__init__(); self.ca = ChannelAttention(c, r); self.sa = SpatialAttention(k)
    def forward(self, x): return x * self.sa(x * self.ca(x))

setattr(__main__, 'SPD', SPD)
setattr(__main__, 'EMA', EMA)
setattr(__main__, 'ChannelAttention', ChannelAttention)
setattr(__main__, 'SpatialAttention', SpatialAttention)
setattr(__main__, 'CBAM', CBAM)

def patch_c3k2_forward():
    from ultralytics.nn.modules.block import C3k2
    if hasattr(C3k2, '_patched_attn'): return
    C3k2._forward_original = getattr(C3k2, '_forward_original', C3k2.forward)
    def _enhanced_forward(self, x):
        out = C3k2._forward_original(self, x)
        if hasattr(self, 'attn_module'): out = self.attn_module(out)
        return out
    C3k2.forward = _enhanced_forward
    C3k2._patched_attn = True

def inject_attention(model_obj, indices, attn_type='cbam'):
    patch_c3k2_forward()
    nn_model = model_obj.model.model if hasattr(model_obj, 'model') and hasattr(model_obj.model, 'model') else model_obj.model
    dev = next(model_obj.parameters()).device
    n = 0
    for idx in indices:
        if idx >= len(nn_model): continue
        layer = nn_model[idx]
        if hasattr(layer, 'attn_module'): continue
        
        c = layer.cv2.conv.out_channels if hasattr(layer.cv2, 'conv') else layer.cv2.out_channels
        if attn_type == 'ema': attn = EMA(c)
        elif attn_type == 'cbam': attn = CBAM(c)
        else: attn = nn.Identity()
        
        layer.attn_module = attn.to(dev)
        n += 1
    print(f"  [OK] 成功在第 {indices} 层注入 {attn_type.upper()} 注意力模块")

# =========================================================================
# 【模块 3：尺度自适应 NWD 损失】
# =========================================================================
def patch_nwd_loss(imgsz=640):
    import ultralytics.utils.metrics as metrics
    orig_bbox_iou = metrics.bbox_iou
    dynamic_C = 12.8 * (imgsz / 640.0) 
    
    def patched_bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7):
        iou = orig_bbox_iou(box1, box2, xywh=xywh, GIoU=GIoU, DIoU=DIoU, CIoU=CIoU, eps=eps)
        if CIoU: 
            if xywh: cx1, cy1, w1, h1 = box1.chunk(4, -1); cx2, cy2, w2, h2 = box2.chunk(4, -1)
            else:
                cx1, cy1 = (box1[..., 0:1] + box1[..., 2:3]) / 2, (box1[..., 1:2] + box1[..., 3:4]) / 2
                w1, h1 = box1[..., 2:3] - box1[..., 0:1], box1[..., 3:4] - box1[..., 1:2]
                cx2, cy2 = (box2[..., 0:1] + box2[..., 2:3]) / 2, (box2[..., 1:2] + box2[..., 3:4]) / 2
                w2, h2 = box2[..., 2:3] - box2[..., 0:1], box2[..., 3:4] - box2[..., 1:2]
            w2_dist = (cx1 - cx2)**2 + (cy1 - cy2)**2 + ((w1 - w2)**2 + (h1 - h2)**2) / 4.0
            nwd = torch.exp(-torch.sqrt(w2_dist + eps) / dynamic_C)
            return 0.5 * iou + 0.5 * nwd
        return iou
    metrics.bbox_iou = patched_bbox_iou
    print(f"  [OK] NWD 损失函数劫持成功 (动态常数 C={dynamic_C:.2f})")

# =========================================================================
# 【入口：训练流程】
# =========================================================================
def train(args):
    from ultralytics import YOLO
    print("=" * 65)
    print(f"  YOLOv11s + 单模态究极消融实验平台")
    print(f"  [配置] Imgsz: {args.imgsz} | Attn: {args.attn.upper()} | SPD: {getattr(args, 'spd', False)}")
    print(f"  [消融] NWD: {args.nwd} | Close Mosaic: {args.close_mosaic}")
    print("=" * 65)

    is_baseline = 'baseline' in args.weights.lower() or 'best.pt' in args.weights.lower()
    if is_baseline and getattr(args, 'spd', False):
        print("  [⚠️ 安全拦截] 你的初始权重是已经训练好的，已强行禁用 SPD-Conv 以免破坏骨架！")
        args.spd = False

    # 根据开关决定是否激活 NWD
    if args.nwd:
        patch_nwd_loss(imgsz=args.imgsz) 
    
    model = YOLO(args.weights)
    
    if getattr(args, 'spd', False): patch_spd_conv(model)
    if args.attn != 'none': inject_attention(model, args.inject, attn_type=args.attn)

    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        close_mosaic=args.close_mosaic, # 动态控制退火轮数
        project=args.project,
        name=args.name,
        device=args.device,
        workers=args.workers,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, translate=0.1, scale=0.5, flipud=0.5, fliplr=0.5
    )

# =========================================================================
# 【入口：SAHI 推理预测】
# =========================================================================
def predict_sahi(args):
    print("=" * 65)
    print("  🚀 启动 SAHI (切片辅助超级推理)")
    print("=" * 65)
    try:
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
    except ImportError:
        print("  [错误] 缺少 sahi 库。请执行: pip install sahi")
        return

    from pathlib import Path
    model_path = args.predict
    image_dir = args.source if hasattr(args, 'source') and args.source else 'data/images/test'
    output_dir = os.path.join(args.project, 'sahi_predict')
    os.makedirs(output_dir, exist_ok=True)

    patch_c3k2_forward()

    print(f"  加载模型: {model_path}")
    detection_model = AutoDetectionModel.from_pretrained(
        model_type='yolov8',
        model_path=model_path,
        confidence_threshold=0.25,
        device=f"cuda:{args.device}"
    )

    images = [f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    for img_name in images:
        img_path = os.path.join(image_dir, img_name)
        slice_size = args.imgsz if args.imgsz <= 640 else args.imgsz // 2
        result = get_sliced_prediction(
            img_path,
            detection_model,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            verbose=False
        )
        export_path = os.path.join(output_dir, img_name)
        result.export_visuals(export_dir=output_dir, file_name=Path(img_name).stem)
        print(f"  ✔ 成功拼接并输出: {export_path}")

# =========================================================================
# 【主程序】
# =========================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, help='数据集 YAML')
    parser.add_argument('--weights', type=str, default='yolo11s.pt', help='基础权重')
    
    # 剔除 SimAM，仅保留极具代表性的 EMA 和 CBAM
    parser.add_argument('--attn', type=str, default='cbam', choices=['cbam', 'ema', 'none'])
    parser.add_argument('--nwd', action='store_true', help='开关: 是否启用 NWD 极小目标损失')
    parser.add_argument('--close_mosaic', type=int, default=0, help='开关: 设为15开启多阶段退火，设为0关闭')
    parser.add_argument('--spd', action='store_true', help='开关: 是否启用 SPD-Conv (仅限从头训练)')
    
    parser.add_argument('--inject', type=int, nargs='+', default=[4, 6], help='注入层索引')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--lr0', type=float, default=0.001)
    parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--project', type=str, default='runs/ablation')
    parser.add_argument('--name', type=str, default='YOLOv11s_Ablation')
    
    parser.add_argument('--sahi', action='store_true', help='启用 SAHI 推理')
    parser.add_argument('--predict', type=str, help='加载 .pt 文件路径')
    parser.add_argument('--source', type=str, help='SAHI 图片路径')
    
    args = parser.parse_args()
    
    if args.sahi and args.predict:
        predict_sahi(args)
    elif args.data:
        train(args)