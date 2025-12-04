"""
鱼眼校正模块
支持多种鱼眼投影模型和GPU加速
"""

import numpy as np
import cv2
from typing import Optional, Tuple, List
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class ProjectionModel(Enum):
    """鱼眼投影模型"""
    EQUIDISTANT = "equidistant"           # 等距投影: r = f * θ
    EQUISOLID = "equisolid"               # 等立体角投影: r = 2f * sin(θ/2)
    ORTHOGRAPHIC = "orthographic"         # 正交投影: r = f * sin(θ)
    STEREOGRAPHIC = "stereographic"       # 立体投影: r = 2f * tan(θ/2)


@dataclass
class FisheyeParams:
    """鱼眼相机参数"""
    center_x: float             # 鱼眼圆心 X
    center_y: float             # 鱼眼圆心 Y
    radius: float               # 鱼眼有效半径
    fov: float                  # 视场角 (度)
    rotation: float = 0.0       # 旋转角度 (度)
    projection: ProjectionModel = ProjectionModel.EQUIDISTANT


class FisheyeCorrector:
    """
    鱼眼校正器
    将鱼眼图像转换为等距柱面投影 (Equirectangular) 或其他投影

    支持两种模式:
    1. LUT模式: 预计算查找表，适合固定参数的实时处理
    2. 实时模式: 每帧计算映射，适合参数动态调整的科研探索
    """

    def __init__(
        self,
        params: FisheyeParams,
        output_width: int,
        output_height: int,
        use_gpu: bool = False
    ):
        """
        初始化鱼眼校正器

        Args:
            params: 鱼眼相机参数
            output_width: 输出图像宽度
            output_height: 输出图像高度
            use_gpu: 是否使用GPU加速
        """
        self.params = params
        self.output_width = output_width
        self.output_height = output_height
        self.use_gpu = use_gpu

        # 预计算的映射表
        self.map_x: Optional[np.ndarray] = None
        self.map_y: Optional[np.ndarray] = None

        # GPU相关
        self._gpu_initialized = False
        self._gpu_map_x = None
        self._gpu_map_y = None

        logger.info(f"初始化鱼眼校正器: FOV={params.fov}°, "
                   f"输出尺寸={output_width}x{output_height}")

    def compute_maps(self, use_lut: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算像素映射表

        Args:
            use_lut: 是否缓存为LUT

        Returns:
            (map_x, map_y): 映射坐标表
        """
        logger.info("开始计算鱼眼校正映射表...")

        # 输出图像坐标网格
        out_h, out_w = self.output_height, self.output_width

        # 创建输出坐标网格
        u = np.arange(out_w, dtype=np.float32)
        v = np.arange(out_h, dtype=np.float32)
        u_grid, v_grid = np.meshgrid(u, v)

        # 将输出坐标转换为球面坐标 (经度 longitude, 纬度 latitude)
        # 等距柱面投影: 水平对应经度 [0, 2π], 垂直对应纬度 [-π/2, π/2]
        fov_rad = np.radians(self.params.fov)
        half_fov = fov_rad / 2

        # 计算经纬度
        # 假设输出宽度对应完整视场角
        longitude = (u_grid / out_w) * fov_rad - half_fov + np.radians(self.params.rotation)
        # 纬度从中心向外
        latitude = (v_grid / out_h - 0.5) * fov_rad

        # 球面坐标转换为鱼眼图像坐标
        map_x, map_y = self._spherical_to_fisheye(longitude, latitude)

        if use_lut:
            self.map_x = map_x
            self.map_y = map_y

            if self.use_gpu:
                self._upload_maps_to_gpu()

        logger.info("映射表计算完成")
        return map_x, map_y

    def _spherical_to_fisheye(
        self,
        longitude: np.ndarray,
        latitude: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        将球面坐标转换为鱼眼图像坐标

        Args:
            longitude: 经度数组 (弧度)
            latitude: 纬度数组 (弧度)

        Returns:
            (x, y): 鱼眼图像坐标
        """
        # 计算极角 theta (从光轴到射线的角度)
        # 对于等距柱面投影到鱼眼的逆变换
        theta = np.sqrt(longitude ** 2 + latitude ** 2)

        # 计算方位角 phi
        phi = np.arctan2(latitude, longitude)

        # 根据投影模型计算鱼眼半径
        r = self._theta_to_radius(theta)

        # 转换为图像坐标
        x = self.params.center_x + r * np.cos(phi)
        y = self.params.center_y + r * np.sin(phi)

        return x.astype(np.float32), y.astype(np.float32)

    def _theta_to_radius(self, theta: np.ndarray) -> np.ndarray:
        """
        根据投影模型将角度转换为半径

        Args:
            theta: 极角 (弧度)

        Returns:
            r: 鱼眼图像上的半径
        """
        fov_rad = np.radians(self.params.fov) / 2
        f = self.params.radius / fov_rad  # 等效焦距

        projection = self.params.projection

        if projection == ProjectionModel.EQUIDISTANT:
            # 等距投影: r = f * θ
            r = f * theta
        elif projection == ProjectionModel.EQUISOLID:
            # 等立体角投影: r = 2f * sin(θ/2)
            r = 2 * f * np.sin(theta / 2)
        elif projection == ProjectionModel.ORTHOGRAPHIC:
            # 正交投影: r = f * sin(θ)
            r = f * np.sin(theta)
        elif projection == ProjectionModel.STEREOGRAPHIC:
            # 立体投影: r = 2f * tan(θ/2)
            r = 2 * f * np.tan(np.clip(theta / 2, 0, np.pi / 2 - 0.01))
        else:
            # 默认等距投影
            r = f * theta

        # 限制在有效半径内
        r = np.clip(r, 0, self.params.radius)

        return r

    def _upload_maps_to_gpu(self):
        """上传映射表到GPU"""
        if self.map_x is None or self.map_y is None:
            return

        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self._gpu_map_x = cv2.cuda_GpuMat()
                self._gpu_map_y = cv2.cuda_GpuMat()
                self._gpu_map_x.upload(self.map_x)
                self._gpu_map_y.upload(self.map_y)
                self._gpu_initialized = True
                logger.info("映射表已上传到GPU")
            else:
                logger.warning("未检测到CUDA设备，回退到CPU模式")
                self.use_gpu = False
        except Exception as e:
            logger.warning(f"GPU初始化失败: {e}，回退到CPU模式")
            self.use_gpu = False

    def correct(
        self,
        image: np.ndarray,
        interpolation: int = cv2.INTER_LINEAR
    ) -> np.ndarray:
        """
        对鱼眼图像进行校正

        Args:
            image: 输入鱼眼图像 (BGR格式)
            interpolation: 插值方法

        Returns:
            校正后的图像
        """
        if self.map_x is None or self.map_y is None:
            self.compute_maps()

        if self.use_gpu and self._gpu_initialized:
            return self._correct_gpu(image, interpolation)
        else:
            return self._correct_cpu(image, interpolation)

    def _correct_cpu(
        self,
        image: np.ndarray,
        interpolation: int
    ) -> np.ndarray:
        """CPU版本的校正"""
        return cv2.remap(
            image,
            self.map_x,
            self.map_y,
            interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

    def _correct_gpu(
        self,
        image: np.ndarray,
        interpolation: int
    ) -> np.ndarray:
        """GPU版本的校正"""
        try:
            gpu_image = cv2.cuda_GpuMat()
            gpu_image.upload(image)

            gpu_output = cv2.cuda.remap(
                gpu_image,
                self._gpu_map_x,
                self._gpu_map_y,
                interpolation,
                borderMode=cv2.BORDER_CONSTANT
            )

            return gpu_output.download()
        except Exception as e:
            logger.warning(f"GPU校正失败: {e}，回退到CPU")
            return self._correct_cpu(image, interpolation)

    def correct_realtime(
        self,
        image: np.ndarray,
        params: Optional[FisheyeParams] = None,
        interpolation: int = cv2.INTER_LINEAR
    ) -> np.ndarray:
        """
        实时模式校正 (每帧重新计算映射)
        适合参数动态调整的场景

        Args:
            image: 输入图像
            params: 可选的新参数 (用于实时调整)
            interpolation: 插值方法

        Returns:
            校正后的图像
        """
        if params is not None:
            self.params = params

        # 重新计算映射表
        map_x, map_y = self.compute_maps(use_lut=False)

        return cv2.remap(
            image,
            map_x,
            map_y,
            interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

    def update_params(self, **kwargs):
        """
        更新参数并重新计算映射表

        Args:
            **kwargs: 要更新的参数 (center_x, center_y, radius, fov, rotation)
        """
        for key, value in kwargs.items():
            if hasattr(self.params, key):
                setattr(self.params, key, value)

        # 重新计算映射表
        self.compute_maps()

    def get_valid_mask(self) -> np.ndarray:
        """
        获取有效区域掩码
        用于识别校正后图像中的有效像素

        Returns:
            掩码图像 (0-255)
        """
        if self.map_x is None:
            self.compute_maps()

        # 检查映射坐标是否在源图像范围内
        # 这里假设源图像尺寸与圆心*2相近
        src_w = int(self.params.center_x * 2)
        src_h = int(self.params.center_y * 2)

        valid = (
            (self.map_x >= 0) & (self.map_x < src_w) &
            (self.map_y >= 0) & (self.map_y < src_h)
        )

        # 检查是否在鱼眼圆内
        dx = self.map_x - self.params.center_x
        dy = self.map_y - self.params.center_y
        dist = np.sqrt(dx ** 2 + dy ** 2)
        valid &= (dist <= self.params.radius)

        return (valid * 255).astype(np.uint8)


class MultiFisheyeCorrector:
    """
    多相机鱼眼校正器
    管理多个相机的校正
    """

    def __init__(
        self,
        params_list: List[FisheyeParams],
        output_width: int,
        output_height: int,
        use_gpu: bool = False
    ):
        """
        初始化多相机校正器

        Args:
            params_list: 各相机参数列表
            output_width: 单相机输出宽度
            output_height: 单相机输出高度
            use_gpu: 是否使用GPU
        """
        self.correctors = []
        for params in params_list:
            corrector = FisheyeCorrector(
                params=params,
                output_width=output_width,
                output_height=output_height,
                use_gpu=use_gpu
            )
            self.correctors.append(corrector)

        logger.info(f"初始化 {len(self.correctors)} 个鱼眼校正器")

    def compute_all_maps(self):
        """预计算所有相机的映射表"""
        for i, corrector in enumerate(self.correctors):
            logger.info(f"计算相机 {i} 的映射表...")
            corrector.compute_maps()

    def correct_all(
        self,
        images: List[np.ndarray],
        interpolation: int = cv2.INTER_LINEAR
    ) -> List[np.ndarray]:
        """
        校正所有相机图像

        Args:
            images: 输入图像列表
            interpolation: 插值方法

        Returns:
            校正后的图像列表
        """
        if len(images) != len(self.correctors):
            raise ValueError(f"图像数量 ({len(images)}) 与校正器数量 "
                           f"({len(self.correctors)}) 不匹配")

        results = []
        for img, corrector in zip(images, self.correctors):
            corrected = corrector.correct(img, interpolation)
            results.append(corrected)

        return results

    def update_camera_params(self, camera_id: int, **kwargs):
        """更新指定相机的参数"""
        if 0 <= camera_id < len(self.correctors):
            self.correctors[camera_id].update_params(**kwargs)
