"""
VRVideoStitching - VR全景视频拼接工具包

用于科研探索的Python实现，支持:
- 多相机鱼眼图像采集
- 鱼眼畸变校正
- 全景图拼接
- 实时参数调整
"""

__version__ = "0.1.0"
__author__ = "VRVideoStitching Team"

from .core import (
    FisheyeCorrector,
    PanoramaStitcher,
    ImageSource,
    CameraSource,
    FileSource,
    StitchingPipeline
)

from .core.pipeline import quick_stitch, InteractiveStitcher
from .utils.config_loader import ConfigLoader, Config, CameraConfig

__all__ = [
    # 核心类
    'FisheyeCorrector',
    'PanoramaStitcher',
    'StitchingPipeline',

    # 图像源
    'ImageSource',
    'CameraSource',
    'FileSource',

    # 配置
    'ConfigLoader',
    'Config',
    'CameraConfig',

    # 便捷函数
    'quick_stitch',
    'InteractiveStitcher',
]
