"""
视频拼接流水线
整合所有模块，提供统一的处理接口
"""

import numpy as np
import cv2
from typing import List, Optional, Union, Callable
from pathlib import Path
import time
import logging

from .fisheye_corrector import FisheyeCorrector, FisheyeParams, MultiFisheyeCorrector, ProjectionModel
from .panorama_stitcher import PanoramaStitcher, SimplePanoramaStitcher, BlendType
from .image_source import (
    ImageSource, FileSource, CameraSource, VideoSource,
    MultiCameraSource, MultiVideoSource
)
from ..utils.config_loader import Config, ConfigLoader, CameraConfig

logger = logging.getLogger(__name__)


class StitchingPipeline:
    """
    视频拼接流水线
    完整的处理流程: 图像获取 -> 鱼眼校正 -> 全景拼接
    """

    def __init__(self, config: Optional[Config] = None):
        """
        初始化流水线

        Args:
            config: 配置对象，如果为None则使用默认配置
        """
        if config is None:
            config = ConfigLoader().load()

        self.config = config
        self.correctors: List[FisheyeCorrector] = []
        self.stitcher: Optional[PanoramaStitcher] = None
        self.simple_stitcher: Optional[SimplePanoramaStitcher] = None

        # 统计信息
        self.frame_count = 0
        self.total_time = 0.0
        self.correction_time = 0.0
        self.stitching_time = 0.0

        self._initialized = False

        logger.info(f"StitchingPipeline 创建: {config.camera_count} 个相机")

    def initialize(self):
        """初始化所有组件"""
        if self._initialized:
            return

        logger.info("初始化拼接流水线...")

        # 创建鱼眼校正器
        use_gpu = self.config.gpu.enabled

        # 计算每个相机的输出尺寸
        per_camera_width = self.config.output.width
        per_camera_height = self.config.output.height // self.config.camera_count

        for cam_config in self.config.cameras:
            params = FisheyeParams(
                center_x=cam_config.center_x,
                center_y=cam_config.center_y,
                radius=cam_config.radius,
                fov=cam_config.fov,
                rotation=cam_config.rotation,
                projection=ProjectionModel.EQUIDISTANT
            )

            corrector = FisheyeCorrector(
                params=params,
                output_width=per_camera_width,
                output_height=per_camera_height,
                use_gpu=use_gpu
            )
            corrector.compute_maps()
            self.correctors.append(corrector)

        # 创建拼接器
        blend_type = BlendType[self.config.stitching.blend_type.upper()]

        self.stitcher = PanoramaStitcher(
            output_width=self.config.output.width,
            output_height=self.config.output.height,
            num_cameras=self.config.camera_count,
            blend_type=blend_type,
            blend_width=self.config.stitching.blend_width
        )
        self.stitcher.setup_camera_layout("vertical")

        # 简单拼接器 (备选)
        self.simple_stitcher = SimplePanoramaStitcher(layout="vertical")

        self._initialized = True
        logger.info("拼接流水线初始化完成")

    def process_frame(
        self,
        images: List[np.ndarray],
        use_simple_stitch: bool = False
    ) -> np.ndarray:
        """
        处理一帧

        Args:
            images: 输入图像列表
            use_simple_stitch: 是否使用简单拼接

        Returns:
            拼接后的全景图
        """
        if not self._initialized:
            self.initialize()

        start_time = time.time()

        # 1. 鱼眼校正
        t0 = time.time()
        corrected_images = []
        for i, (img, corrector) in enumerate(zip(images, self.correctors)):
            corrected = corrector.correct(img)
            corrected_images.append(corrected)

        self.correction_time += time.time() - t0

        # 2. 全景拼接
        t1 = time.time()
        if use_simple_stitch:
            result = self.simple_stitcher.stitch_with_blend(
                corrected_images,
                blend_width=self.config.stitching.blend_width
            )
        else:
            result = self.stitcher.stitch(corrected_images)

        self.stitching_time += time.time() - t1

        # 更新统计
        self.frame_count += 1
        self.total_time += time.time() - start_time

        return result

    def process_images(
        self,
        image_paths: List[str],
        output_path: Optional[str] = None,
        show_preview: bool = True
    ) -> np.ndarray:
        """
        处理静态图像

        Args:
            image_paths: 图像文件路径列表
            output_path: 输出文件路径
            show_preview: 是否显示预览

        Returns:
            拼接后的全景图
        """
        # 读取图像
        images = []
        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                raise ValueError(f"无法读取图像: {path}")
            images.append(img)

        logger.info(f"读取了 {len(images)} 张图像")

        # 处理
        result = self.process_frame(images, use_simple_stitch=True)

        # 保存
        if output_path:
            cv2.imwrite(output_path, result)
            logger.info(f"结果已保存到: {output_path}")

        # 预览
        if show_preview:
            self._show_result(result, "Panorama Result")

        return result

    def process_video(
        self,
        source: Union[MultiCameraSource, MultiVideoSource],
        output_path: Optional[str] = None,
        show_preview: bool = True,
        max_frames: int = -1,
        callback: Optional[Callable[[np.ndarray, int], None]] = None
    ):
        """
        处理视频流

        Args:
            source: 多相机或多视频源
            output_path: 输出视频路径
            show_preview: 是否显示预览
            max_frames: 最大处理帧数 (-1 表示无限制)
            callback: 每帧回调函数 (frame, frame_id)
        """
        if not self._initialized:
            self.initialize()

        # 设置视频写入器
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(
                output_path,
                fourcc,
                self.config.fps,
                (self.config.output.width, self.config.output.height)
            )

        logger.info("开始处理视频...")

        try:
            frame_id = 0
            while True:
                if max_frames > 0 and frame_id >= max_frames:
                    break

                # 读取帧
                success, frames = source.read()
                if not success:
                    break

                # 处理
                result = self.process_frame(frames, use_simple_stitch=True)

                # 写入
                if writer:
                    writer.write(result)

                # 回调
                if callback:
                    callback(result, frame_id)

                # 预览
                if show_preview:
                    cv2.imshow("Panorama", result)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break

                frame_id += 1

                # 打印进度
                if frame_id % 30 == 0:
                    fps = frame_id / self.total_time if self.total_time > 0 else 0
                    logger.info(f"已处理 {frame_id} 帧, FPS: {fps:.1f}")

        finally:
            if writer:
                writer.release()
            if show_preview:
                cv2.destroyAllWindows()

        logger.info(f"视频处理完成, 共 {frame_id} 帧")
        self._print_stats()

    def _show_result(self, image: np.ndarray, title: str = "Result"):
        """显示结果"""
        # 缩放以适应屏幕
        h, w = image.shape[:2]
        max_display = 1200
        if w > max_display:
            scale = max_display / w
            display = cv2.resize(image, None, fx=scale, fy=scale)
        else:
            display = image

        cv2.imshow(title, display)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def _print_stats(self):
        """打印统计信息"""
        if self.frame_count == 0:
            return

        avg_total = self.total_time / self.frame_count * 1000
        avg_correction = self.correction_time / self.frame_count * 1000
        avg_stitching = self.stitching_time / self.frame_count * 1000
        fps = self.frame_count / self.total_time if self.total_time > 0 else 0

        logger.info("=" * 50)
        logger.info(f"处理统计:")
        logger.info(f"  总帧数: {self.frame_count}")
        logger.info(f"  平均帧时间: {avg_total:.2f} ms")
        logger.info(f"  - 鱼眼校正: {avg_correction:.2f} ms")
        logger.info(f"  - 全景拼接: {avg_stitching:.2f} ms")
        logger.info(f"  平均FPS: {fps:.1f}")
        logger.info("=" * 50)

    def update_camera_params(self, camera_id: int, **kwargs):
        """
        更新相机参数

        Args:
            camera_id: 相机ID
            **kwargs: 参数 (center_x, center_y, radius, fov, rotation)
        """
        if 0 <= camera_id < len(self.correctors):
            self.correctors[camera_id].update_params(**kwargs)
            logger.info(f"相机 {camera_id} 参数已更新: {kwargs}")

    def get_intermediate_results(
        self,
        images: List[np.ndarray]
    ) -> dict:
        """
        获取中间结果 (用于调试)

        Args:
            images: 输入图像列表

        Returns:
            包含各阶段结果的字典
        """
        if not self._initialized:
            self.initialize()

        results = {
            'input': images,
            'corrected': [],
            'masks': [],
            'output': None
        }

        # 校正
        for i, (img, corrector) in enumerate(zip(images, self.correctors)):
            corrected = corrector.correct(img)
            mask = corrector.get_valid_mask()
            results['corrected'].append(corrected)
            results['masks'].append(mask)

        # 拼接
        results['output'] = self.simple_stitcher.stitch_with_blend(
            results['corrected'],
            blend_width=self.config.stitching.blend_width
        )

        return results


def quick_stitch(
    image_paths: List[str],
    fov: float = 190.0,
    output_path: Optional[str] = None
) -> np.ndarray:
    """
    快速拼接函数
    一行代码完成全景拼接

    Args:
        image_paths: 图像路径列表
        fov: 相机视场角
        output_path: 输出路径

    Returns:
        拼接后的全景图
    """
    # 自动创建配置
    config = ConfigLoader.create_config_from_images(image_paths, fov=fov)

    # 创建流水线
    pipeline = StitchingPipeline(config)
    pipeline.initialize()

    # 读取图像
    images = [cv2.imread(p) for p in image_paths]

    # 处理
    result = pipeline.process_frame(images, use_simple_stitch=True)

    # 保存
    if output_path:
        cv2.imwrite(output_path, result)

    return result


class InteractiveStitcher:
    """
    交互式拼接器
    支持实时调整参数
    """

    def __init__(self, image_paths: List[str], fov: float = 190.0):
        """
        Args:
            image_paths: 图像路径列表
            fov: 初始视场角
        """
        self.image_paths = image_paths
        self.images = [cv2.imread(p) for p in image_paths]
        self.num_cameras = len(self.images)

        # 初始参数
        self.params = []
        for i, img in enumerate(self.images):
            h, w = img.shape[:2]
            self.params.append({
                'center_x': w // 2,
                'center_y': h // 2,
                'radius': min(w, h) // 2 - 10,
                'fov': fov,
                'rotation': 0
            })

        # 创建配置
        self._update_config()

        # 创建窗口
        self.window_name = "Interactive Stitcher"
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        # 当前选中的相机
        self.current_camera = 0

    def _update_config(self):
        """更新配置"""
        camera_configs = []
        for i, p in enumerate(self.params):
            camera_configs.append(CameraConfig(
                id=i,
                device=self.image_paths[i],
                fov=p['fov'],
                center_x=p['center_x'],
                center_y=p['center_y'],
                radius=p['radius'],
                rotation=p['rotation']
            ))

        self.config = Config(
            camera_count=self.num_cameras,
            capture_width=self.images[0].shape[1],
            capture_height=self.images[0].shape[0],
            fps=30,
            cameras=camera_configs,
            output=ConfigLoader()._get_default_config().output,
            stitching=ConfigLoader()._get_default_config().stitching,
            gpu=ConfigLoader()._get_default_config().gpu
        )

        self.pipeline = StitchingPipeline(self.config)

    def run(self):
        """运行交互式界面"""
        print("\n=== 交互式拼接器 ===")
        print("按键说明:")
        print("  1-9: 选择相机")
        print("  w/s: 调整中心Y")
        print("  a/d: 调整中心X")
        print("  q/e: 调整半径")
        print("  r/f: 调整FOV")
        print("  z/x: 调整旋转角度")
        print("  p: 打印当前参数")
        print("  o: 保存结果")
        print("  ESC: 退出")
        print("=" * 30)

        while True:
            # 更新并显示结果
            self._update_config()
            result = self.pipeline.process_frame(self.images, use_simple_stitch=True)

            # 添加信息叠加
            info = f"Camera {self.current_camera}: " \
                   f"center=({self.params[self.current_camera]['center_x']:.0f}, " \
                   f"{self.params[self.current_camera]['center_y']:.0f}), " \
                   f"r={self.params[self.current_camera]['radius']:.0f}, " \
                   f"fov={self.params[self.current_camera]['fov']:.1f}"

            cv2.putText(result, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, (0, 255, 0), 2)

            cv2.imshow(self.window_name, result)
            key = cv2.waitKey(100) & 0xFF

            if key == 27:  # ESC
                break
            elif ord('1') <= key <= ord('9'):
                cam_id = key - ord('1')
                if cam_id < self.num_cameras:
                    self.current_camera = cam_id
                    print(f"选择相机 {cam_id}")
            elif key == ord('w'):
                self.params[self.current_camera]['center_y'] -= 5
            elif key == ord('s'):
                self.params[self.current_camera]['center_y'] += 5
            elif key == ord('a'):
                self.params[self.current_camera]['center_x'] -= 5
            elif key == ord('d'):
                self.params[self.current_camera]['center_x'] += 5
            elif key == ord('q'):
                self.params[self.current_camera]['radius'] -= 5
            elif key == ord('e'):
                self.params[self.current_camera]['radius'] += 5
            elif key == ord('r'):
                self.params[self.current_camera]['fov'] += 2
            elif key == ord('f'):
                self.params[self.current_camera]['fov'] -= 2
            elif key == ord('z'):
                self.params[self.current_camera]['rotation'] -= 5
            elif key == ord('x'):
                self.params[self.current_camera]['rotation'] += 5
            elif key == ord('p'):
                self._print_params()
            elif key == ord('o'):
                cv2.imwrite("stitched_result.jpg", result)
                print("结果已保存到 stitched_result.jpg")

        cv2.destroyAllWindows()
        return self.params

    def _print_params(self):
        """打印当前参数"""
        print("\n当前参数:")
        for i, p in enumerate(self.params):
            print(f"  相机 {i}: center=({p['center_x']}, {p['center_y']}), "
                  f"radius={p['radius']}, fov={p['fov']}, rotation={p['rotation']}")
        print()
