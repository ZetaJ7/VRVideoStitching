"""
配置加载器模块
支持 YAML 配置文件的加载和验证
"""

import yaml
import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


@dataclass
class CameraConfig:
    """单个相机配置"""
    id: int
    device: str
    fov: float = 190.0          # 视场角 (度)
    center_x: float = 0         # 鱼眼圆心 X
    center_y: float = 0         # 鱼眼圆心 Y
    radius: float = 0           # 鱼眼半径
    rotation: float = 0         # 旋转角度 (度)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CameraConfig':
        return cls(
            id=data.get('id', 0),
            device=str(data.get('device', '0')),
            fov=float(data.get('fov', 190.0)),
            center_x=float(data.get('center_x', 0)),
            center_y=float(data.get('center_y', 0)),
            radius=float(data.get('radius', 0)),
            rotation=float(data.get('rotation', 0))
        )


@dataclass
class StitchingConfig:
    """拼接配置"""
    method: str = "lut"             # lut 或 realtime
    blend_width: int = 50           # 融合带宽度
    blend_type: str = "linear"      # linear, multiband, feather
    seam_finder: str = "none"       # none, dp, voronoi


@dataclass
class OutputConfig:
    """输出配置"""
    width: int = 2160
    height: int = 1080
    format: str = "equirectangular"


@dataclass
class GPUConfig:
    """GPU配置"""
    enabled: bool = True
    backend: str = "cuda"           # cuda, opencl, cpu
    device_id: int = 0


@dataclass
class Config:
    """完整配置"""
    camera_count: int
    capture_width: int
    capture_height: int
    fps: int
    cameras: List[CameraConfig]
    output: OutputConfig
    stitching: StitchingConfig
    gpu: GPUConfig
    debug_show_preview: bool = True
    debug_save_intermediate: bool = False
    log_level: str = "INFO"


class ConfigLoader:
    """配置加载器"""

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path
        self.config: Optional[Config] = None

    def load(self, config_path: Optional[str] = None) -> Config:
        """加载配置文件"""
        path = config_path or self.config_path

        if path is None:
            # 使用默认配置
            return self._get_default_config()

        if not os.path.exists(path):
            logger.warning(f"配置文件不存在: {path}, 使用默认配置")
            return self._get_default_config()

        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        self.config = self._parse_config(data)
        return self.config

    def _parse_config(self, data: Dict[str, Any]) -> Config:
        """解析配置数据"""
        cameras_data = data.get('cameras', {})
        camera_params = data.get('camera_params', [])
        output_data = data.get('output', {})
        stitching_data = data.get('stitching', {})
        gpu_data = data.get('gpu', {})
        debug_data = data.get('debug', {})

        # 解析相机配置
        cameras = [CameraConfig.from_dict(cam) for cam in camera_params]

        # 如果没有配置相机参数，自动生成
        camera_count = cameras_data.get('count', len(cameras))
        if len(cameras) < camera_count:
            for i in range(len(cameras), camera_count):
                cameras.append(CameraConfig(
                    id=i,
                    device=str(i),
                    fov=190.0,
                    center_x=cameras_data.get('capture_width', 2048) // 2,
                    center_y=cameras_data.get('capture_height', 1536) // 2,
                    radius=min(cameras_data.get('capture_width', 2048),
                              cameras_data.get('capture_height', 1536)) // 3
                ))

        return Config(
            camera_count=camera_count,
            capture_width=cameras_data.get('capture_width', 2048),
            capture_height=cameras_data.get('capture_height', 1536),
            fps=cameras_data.get('fps', 30),
            cameras=cameras,
            output=OutputConfig(
                width=output_data.get('width', 2160),
                height=output_data.get('height', 1080),
                format=output_data.get('format', 'equirectangular')
            ),
            stitching=StitchingConfig(
                method=stitching_data.get('method', 'lut'),
                blend_width=stitching_data.get('blend_width', 50),
                blend_type=stitching_data.get('blend_type', 'linear'),
                seam_finder=stitching_data.get('seam_finder', 'none')
            ),
            gpu=GPUConfig(
                enabled=gpu_data.get('enabled', True),
                backend=gpu_data.get('backend', 'cuda'),
                device_id=gpu_data.get('device_id', 0)
            ),
            debug_show_preview=debug_data.get('show_preview', True),
            debug_save_intermediate=debug_data.get('save_intermediate', False),
            log_level=debug_data.get('log_level', 'INFO')
        )

    def _get_default_config(self) -> Config:
        """获取默认配置"""
        return Config(
            camera_count=2,
            capture_width=2048,
            capture_height=1536,
            fps=30,
            cameras=[
                CameraConfig(id=0, device="0", fov=190, center_x=1024, center_y=768, radius=500),
                CameraConfig(id=1, device="1", fov=190, center_x=1024, center_y=768, radius=500)
            ],
            output=OutputConfig(),
            stitching=StitchingConfig(),
            gpu=GPUConfig()
        )

    @staticmethod
    def create_config_from_images(
        image_paths: List[str],
        fov: float = 190.0,
        output_width: int = 2160,
        output_height: int = 1080
    ) -> Config:
        """
        从图像文件列表创建配置
        自动检测图像尺寸和相机数量
        """
        import cv2

        cameras = []
        capture_width = 0
        capture_height = 0

        for i, path in enumerate(image_paths):
            img = cv2.imread(path)
            if img is None:
                raise ValueError(f"无法读取图像: {path}")

            h, w = img.shape[:2]
            if i == 0:
                capture_width = w
                capture_height = h

            # 自动估算鱼眼参数
            center_x = w // 2
            center_y = h // 2
            radius = min(w, h) // 2 - 10

            cameras.append(CameraConfig(
                id=i,
                device=path,
                fov=fov,
                center_x=center_x,
                center_y=center_y,
                radius=radius,
                rotation=i * (360.0 / len(image_paths))  # 均匀分布旋转角度
            ))

        return Config(
            camera_count=len(image_paths),
            capture_width=capture_width,
            capture_height=capture_height,
            fps=30,
            cameras=cameras,
            output=OutputConfig(width=output_width, height=output_height),
            stitching=StitchingConfig(),
            gpu=GPUConfig()
        )
