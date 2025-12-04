#!/usr/bin/env python3
"""
VRVideoStitching 示例脚本

演示如何使用各个模块进行全景拼接
"""

import sys
import os
import argparse
import logging

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from VRVideoStitching import (
    FisheyeCorrector,
    PanoramaStitcher,
    StitchingPipeline,
    ConfigLoader,
    quick_stitch,
    InteractiveStitcher
)
from VRVideoStitching.core.fisheye_corrector import FisheyeParams, ProjectionModel
from VRVideoStitching.core.image_source import FileSource, MultiVideoSource

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def demo_single_fisheye_correction():
    """
    示例1: 单张鱼眼图像校正
    """
    print("\n" + "=" * 50)
    print("示例1: 单张鱼眼图像校正")
    print("=" * 50)

    # 创建模拟的鱼眼图像 (如果没有真实图像)
    print("创建模拟鱼眼图像...")
    img = create_test_fisheye_image(800, 800)

    # 配置鱼眼参数
    params = FisheyeParams(
        center_x=400,
        center_y=400,
        radius=350,
        fov=180,
        rotation=0,
        projection=ProjectionModel.EQUIDISTANT
    )

    # 创建校正器
    corrector = FisheyeCorrector(
        params=params,
        output_width=800,
        output_height=400,
        use_gpu=False
    )

    # 计算映射表
    corrector.compute_maps()

    # 校正图像
    print("正在校正...")
    corrected = corrector.correct(img)

    # 显示结果
    print(f"输入尺寸: {img.shape}")
    print(f"输出尺寸: {corrected.shape}")

    # 并排显示
    display = np.hstack([
        cv2.resize(img, (400, 400)),
        cv2.resize(corrected, (400, 200))
    ])

    cv2.imshow("Fisheye Correction (Left: Original, Right: Corrected)", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return corrected


def demo_multi_camera_stitching():
    """
    示例2: 多相机拼接
    """
    print("\n" + "=" * 50)
    print("示例2: 多相机全景拼接")
    print("=" * 50)

    # 创建模拟的多相机图像
    num_cameras = 4
    print(f"创建 {num_cameras} 个模拟鱼眼图像...")

    images = []
    for i in range(num_cameras):
        img = create_test_fisheye_image(800, 800, color_offset=i * 60)
        images.append(img)

    # 配置
    config = ConfigLoader().load()
    config.camera_count = num_cameras
    config.output.width = 1600
    config.output.height = 800

    # 更新相机配置
    config.cameras = []
    for i in range(num_cameras):
        from VRVideoStitching.utils.config_loader import CameraConfig
        config.cameras.append(CameraConfig(
            id=i,
            device=str(i),
            fov=180,
            center_x=400,
            center_y=400,
            radius=350,
            rotation=i * (360 / num_cameras)
        ))

    # 创建流水线
    pipeline = StitchingPipeline(config)
    pipeline.initialize()

    # 处理
    print("正在拼接...")
    result = pipeline.process_frame(images, use_simple_stitch=True)

    print(f"输出尺寸: {result.shape}")

    # 显示结果
    cv2.imshow("Multi-Camera Panorama", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return result


def demo_realtime_parameter_adjustment():
    """
    示例3: 实时参数调整
    """
    print("\n" + "=" * 50)
    print("示例3: 实时参数调整")
    print("=" * 50)

    # 创建测试图像
    img = create_test_fisheye_image(800, 800)

    params = FisheyeParams(
        center_x=400,
        center_y=400,
        radius=350,
        fov=180,
        rotation=0
    )

    corrector = FisheyeCorrector(
        params=params,
        output_width=800,
        output_height=400,
        use_gpu=False
    )

    window_name = "Realtime Parameter Adjustment"
    cv2.namedWindow(window_name)

    # 创建滑动条
    cv2.createTrackbar("Center X", window_name, 400, 800, lambda x: None)
    cv2.createTrackbar("Center Y", window_name, 400, 800, lambda x: None)
    cv2.createTrackbar("Radius", window_name, 350, 400, lambda x: None)
    cv2.createTrackbar("FOV", window_name, 180, 220, lambda x: None)
    cv2.createTrackbar("Rotation", window_name, 180, 360, lambda x: None)

    print("拖动滑动条调整参数，按 'q' 退出")

    while True:
        # 获取滑动条值
        center_x = cv2.getTrackbarPos("Center X", window_name)
        center_y = cv2.getTrackbarPos("Center Y", window_name)
        radius = cv2.getTrackbarPos("Radius", window_name)
        fov = cv2.getTrackbarPos("FOV", window_name)
        rotation = cv2.getTrackbarPos("Rotation", window_name) - 180

        # 更新参数
        corrector.update_params(
            center_x=center_x,
            center_y=center_y,
            radius=max(radius, 10),
            fov=max(fov, 10),
            rotation=rotation
        )

        # 校正
        corrected = corrector.correct(img)

        # 显示
        display = np.vstack([
            cv2.resize(img, (800, 400)),
            corrected
        ])

        # 添加参数文本
        info = f"center=({center_x}, {center_y}), r={radius}, fov={fov}, rot={rotation}"
        cv2.putText(display, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, (0, 255, 0), 2)

        cv2.imshow(window_name, display)

        key = cv2.waitKey(50) & 0xFF
        if key == ord('q'):
            break

    cv2.destroyAllWindows()


def demo_blend_comparison():
    """
    示例4: 不同融合方法对比
    """
    print("\n" + "=" * 50)
    print("示例4: 融合方法对比")
    print("=" * 50)

    from VRVideoStitching.core.panorama_stitcher import SimplePanoramaStitcher, BlendType

    # 创建两张有重叠的图像
    img1 = create_gradient_image(400, 300, (255, 0, 0), (0, 255, 0))
    img2 = create_gradient_image(400, 300, (0, 255, 0), (0, 0, 255))

    # 无融合
    stitcher_none = SimplePanoramaStitcher(layout="horizontal")
    result_none = stitcher_none.stitch([img1, img2])

    # 线性融合
    result_blend = stitcher_none.stitch_with_blend([img1, img2], blend_width=50)

    # 显示对比
    label1 = np.zeros((30, result_none.shape[1], 3), dtype=np.uint8)
    cv2.putText(label1, "No Blend", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    label2 = np.zeros((30, result_blend.shape[1], 3), dtype=np.uint8)
    cv2.putText(label2, "Linear Blend", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    display = np.vstack([
        label1, result_none,
        label2, result_blend
    ])

    cv2.imshow("Blend Comparison", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def demo_from_files(image_paths: list):
    """
    示例5: 从文件加载图像并拼接
    """
    print("\n" + "=" * 50)
    print("示例5: 从文件加载并拼接")
    print("=" * 50)

    if not image_paths:
        print("未提供图像文件，跳过此示例")
        return

    # 验证文件存在
    valid_paths = [p for p in image_paths if os.path.exists(p)]
    if not valid_paths:
        print("没有找到有效的图像文件")
        return

    print(f"加载 {len(valid_paths)} 张图像...")

    # 使用快速拼接
    result = quick_stitch(valid_paths, fov=190)

    print(f"拼接完成，输出尺寸: {result.shape}")

    cv2.imshow("File Stitching Result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 保存结果
    output_path = "stitched_output.jpg"
    cv2.imwrite(output_path, result)
    print(f"结果已保存到: {output_path}")


def demo_interactive(image_paths: list):
    """
    示例6: 交互式拼接
    """
    print("\n" + "=" * 50)
    print("示例6: 交互式参数调整")
    print("=" * 50)

    if not image_paths or not all(os.path.exists(p) for p in image_paths):
        # 使用模拟图像
        print("使用模拟图像进行演示...")

        # 创建临时图像文件
        temp_paths = []
        for i in range(2):
            img = create_test_fisheye_image(800, 800, color_offset=i * 90)
            path = f"temp_fisheye_{i}.jpg"
            cv2.imwrite(path, img)
            temp_paths.append(path)

        image_paths = temp_paths

    stitcher = InteractiveStitcher(image_paths, fov=180)
    final_params = stitcher.run()

    print("\n最终参数:")
    for i, p in enumerate(final_params):
        print(f"  相机 {i}: {p}")


# ============ 辅助函数 ============

def create_test_fisheye_image(width: int, height: int, color_offset: int = 0) -> np.ndarray:
    """创建模拟鱼眼图像"""
    img = np.zeros((height, width, 3), dtype=np.uint8)

    center = (width // 2, height // 2)
    radius = min(width, height) // 2 - 10

    # 绘制同心圆
    for r in range(radius, 0, -radius // 10):
        color_val = int(255 * (1 - r / radius))
        color = (
            (color_val + color_offset) % 256,
            (color_val + color_offset + 85) % 256,
            (color_val + color_offset + 170) % 256
        )
        cv2.circle(img, center, r, color, -1)

    # 绘制径向线
    for angle in range(0, 360, 30):
        rad = np.radians(angle)
        x = int(center[0] + radius * np.cos(rad))
        y = int(center[1] + radius * np.sin(rad))
        cv2.line(img, center, (x, y), (255, 255, 255), 2)

    # 绘制边界圆
    cv2.circle(img, center, radius, (255, 255, 255), 2)

    # 添加文字
    cv2.putText(img, f"CAM {color_offset // 60}", (center[0] - 30, center[1]),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    return img


def create_gradient_image(width: int, height: int, color1: tuple, color2: tuple) -> np.ndarray:
    """创建渐变图像"""
    img = np.zeros((height, width, 3), dtype=np.uint8)

    for x in range(width):
        ratio = x / width
        color = tuple(int(c1 * (1 - ratio) + c2 * ratio) for c1, c2 in zip(color1, color2))
        img[:, x] = color

    return img


def main():
    parser = argparse.ArgumentParser(description="VRVideoStitching 示例程序")
    parser.add_argument(
        "--demo",
        type=str,
        default="all",
        choices=["all", "fisheye", "stitch", "realtime", "blend", "files", "interactive"],
        help="要运行的示例"
    )
    parser.add_argument(
        "--images",
        nargs="+",
        help="输入图像文件路径"
    )

    args = parser.parse_args()

    demos = {
        "fisheye": demo_single_fisheye_correction,
        "stitch": demo_multi_camera_stitching,
        "realtime": demo_realtime_parameter_adjustment,
        "blend": demo_blend_comparison,
    }

    if args.demo == "all":
        for name, func in demos.items():
            try:
                func()
            except Exception as e:
                print(f"示例 {name} 执行失败: {e}")
    elif args.demo == "files":
        demo_from_files(args.images or [])
    elif args.demo == "interactive":
        demo_interactive(args.images or [])
    else:
        demos[args.demo]()

    print("\n所有示例执行完毕!")


if __name__ == "__main__":
    main()
