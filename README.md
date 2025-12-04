# VRVideoStitching

VR全景视频拼接工具包 - Python科研探索版

## 项目简介

本项目是原C++版VRVideoCapture的Python重写版本，专为科研探索和算法验证设计。相比C++版本，Python版本提供了更灵活的参数调整和更便捷的算法实验能力。

### 主要特性

- **多相机支持**: 兼容任意数量的相机输入
- **鱼眼校正**: 支持多种鱼眼投影模型 (等距、等立体角、正交、立体投影)
- **全景拼接**: 多种融合算法 (线性、多频带、泊松融合)
- **实时参数调整**: 交互式界面支持实时调参
- **GPU加速**: 可选CUDA/OpenCL加速
- **模块化设计**: 各组件可独立使用

## 安装

```bash
# 克隆项目
cd VRVideoCapture/VRVideoStitching

# 安装依赖
pip install -r requirements.txt
```

## 快速开始

### 1. 最简单的用法 - 一行代码拼接

```python
from VRVideoStitching import quick_stitch

# 拼接多张鱼眼图像
result = quick_stitch(
    image_paths=["cam0.jpg", "cam1.jpg", "cam2.jpg"],
    fov=190,  # 视场角
    output_path="panorama.jpg"
)
```

### 2. 使用完整流水线

```python
from VRVideoStitching import StitchingPipeline, ConfigLoader

# 加载配置
config = ConfigLoader("configs/default_config.yaml").load()

# 创建流水线
pipeline = StitchingPipeline(config)
pipeline.initialize()

# 读取图像
import cv2
images = [cv2.imread(f"cam{i}.jpg") for i in range(config.camera_count)]

# 处理
result = pipeline.process_frame(images)

# 保存
cv2.imwrite("output.jpg", result)
```

### 3. 实时参数调整

```python
from VRVideoStitching import InteractiveStitcher

# 交互式调整参数
stitcher = InteractiveStitcher(
    image_paths=["cam0.jpg", "cam1.jpg"],
    fov=190
)

# 运行交互界面
final_params = stitcher.run()
print("最终参数:", final_params)
```

### 4. 单独使用鱼眼校正模块

```python
from VRVideoStitching.core.fisheye_corrector import FisheyeCorrector, FisheyeParams

# 配置参数
params = FisheyeParams(
    center_x=1024,      # 鱼眼圆心X
    center_y=768,       # 鱼眼圆心Y
    radius=700,         # 鱼眼半径
    fov=190,            # 视场角(度)
    rotation=0          # 旋转角度
)

# 创建校正器
corrector = FisheyeCorrector(
    params=params,
    output_width=1920,
    output_height=960,
    use_gpu=False
)

# 预计算映射表 (LUT模式)
corrector.compute_maps()

# 校正图像
corrected = corrector.correct(fisheye_image)

# 实时模式 (每帧重新计算，适合动态调参)
corrected = corrector.correct_realtime(fisheye_image, new_params)
```

## 运行示例

```bash
# 运行所有示例
python demo.py --demo all

# 单独运行鱼眼校正示例
python demo.py --demo fisheye

# 从文件拼接
python demo.py --demo files --images cam0.jpg cam1.jpg

# 交互式调参
python demo.py --demo interactive --images cam0.jpg cam1.jpg
```

## 项目结构

```
VRVideoStitching/
├── __init__.py              # 包入口
├── demo.py                  # 示例脚本
├── requirements.txt         # 依赖列表
├── README.md               # 本文档
├── core/                    # 核心模块
│   ├── fisheye_corrector.py # 鱼眼校正
│   ├── panorama_stitcher.py # 全景拼接
│   ├── image_source.py      # 图像源
│   └── pipeline.py          # 处理流水线
├── utils/                   # 工具模块
│   └── config_loader.py     # 配置加载
├── configs/                 # 配置文件
│   └── default_config.yaml  # 默认配置
└── samples/                 # 示例数据
```

## 配置文件说明

`configs/default_config.yaml`:

```yaml
# 相机配置
cameras:
  count: 2                    # 相机数量
  capture_width: 2048         # 采集宽度
  capture_height: 1536        # 采集高度
  fps: 30                     # 帧率

# 各相机参数
camera_params:
  - id: 0
    fov: 190                  # 视场角 (度)
    center_x: 1022            # 鱼眼圆心 X
    center_y: 750             # 鱼眼圆心 Y
    radius: 525               # 鱼眼半径
    rotation: 0               # 旋转角度

# 输出配置
output:
  width: 2160
  height: 1080
  format: "equirectangular"

# 拼接配置
stitching:
  method: "lut"               # lut 或 realtime
  blend_width: 50             # 融合带宽度
  blend_type: "linear"        # linear, multiband, feather
```

## 算法说明

### 鱼眼校正

支持的投影模型:
- **等距投影 (Equidistant)**: r = f × θ
- **等立体角投影 (Equisolid)**: r = 2f × sin(θ/2)
- **正交投影 (Orthographic)**: r = f × sin(θ)
- **立体投影 (Stereographic)**: r = 2f × tan(θ/2)

### LUT vs 实时模式

| 模式 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| LUT | 速度快，无需重复计算 | 参数固定 | 生产环境 |
| 实时 | 参数可动态调整 | 每帧计算开销 | 科研调试 |

### 融合算法

- **无融合**: 直接拼接，有明显接缝
- **线性融合**: 在重叠区域线性插值
- **多频带融合**: 分解为不同频带分别融合，效果最好但较慢

## 与C++版本对比

| 特性 | C++版本 | Python版本 |
|------|---------|------------|
| 性能 | 高 (GPU+硬件编码) | 中等 |
| 开发效率 | 低 | 高 |
| 参数调试 | 需重新编译 | 实时调整 |
| 算法实验 | 困难 | 简单 |
| 部署 | 复杂 | 简单 |

## 科研探索建议

1. **鱼眼参数标定**: 使用`InteractiveStitcher`手动调整参数
2. **接缝优化**: 研究`find_seams()`方法中的动态规划算法
3. **融合改进**: 在`PanoramaStitcher`中实现新的融合算法
4. **实时拼接**: 优化`compute_maps()`的计算效率

## 后续开发

完成科研探索后，可将验证后的算法迁移回C++版本:

1. 确定最优参数后，更新C++版的`params.xml`
2. 新算法需要在`OpenCLKernel.cl`中实现
3. 性能关键路径使用CUDA/OpenCL加速

## License

MIT License
