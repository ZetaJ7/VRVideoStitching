"""
全景拼接模块
支持多种拼接和融合算法
"""

import numpy as np
import cv2
from typing import List, Optional, Tuple, Dict
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class BlendType(Enum):
    """融合类型"""
    NONE = "none"                   # 直接拼接
    LINEAR = "linear"               # 线性融合
    FEATHER = "feather"             # 羽化融合
    MULTIBAND = "multiband"         # 多频带融合
    POISSON = "poisson"             # 泊松融合


class SeamFinder(Enum):
    """接缝查找算法"""
    NONE = "none"
    VORONOI = "voronoi"
    DP = "dp"                       # 动态规划
    GC = "gc"                       # 图割


class PanoramaStitcher:
    """
    全景拼接器
    将多个校正后的图像拼接成完整全景图
    """

    def __init__(
        self,
        output_width: int,
        output_height: int,
        num_cameras: int,
        blend_type: BlendType = BlendType.LINEAR,
        blend_width: int = 50,
        seam_finder: SeamFinder = SeamFinder.NONE
    ):
        """
        初始化全景拼接器

        Args:
            output_width: 输出全景图宽度
            output_height: 输出全景图高度
            num_cameras: 相机数量
            blend_type: 融合类型
            blend_width: 融合带宽度
            seam_finder: 接缝查找算法
        """
        self.output_width = output_width
        self.output_height = output_height
        self.num_cameras = num_cameras
        self.blend_type = blend_type
        self.blend_width = blend_width
        self.seam_finder = seam_finder

        # 预计算的融合权重
        self.blend_masks: List[np.ndarray] = []
        self.seam_masks: List[np.ndarray] = []

        # 各相机在全景图中的位置信息
        self.camera_regions: List[Dict] = []

        logger.info(f"初始化全景拼接器: {num_cameras}个相机, "
                   f"输出尺寸={output_width}x{output_height}, "
                   f"融合类型={blend_type.value}")

    def setup_camera_layout(
        self,
        layout: str = "horizontal",
        overlaps: Optional[List[float]] = None
    ):
        """
        设置相机布局

        Args:
            layout: 布局方式
                - "horizontal": 水平排列 (适合360°全景)
                - "vertical": 垂直排列
                - "grid": 网格排列
                - "custom": 自定义位置
            overlaps: 相邻相机的重叠比例列表
        """
        if overlaps is None:
            # 默认10%重叠
            overlaps = [0.1] * (self.num_cameras - 1)

        self.camera_regions = []

        if layout == "horizontal":
            self._setup_horizontal_layout(overlaps)
        elif layout == "vertical":
            self._setup_vertical_layout(overlaps)
        else:
            # 默认水平布局
            self._setup_horizontal_layout(overlaps)

        # 计算融合掩码
        self._compute_blend_masks()

    def _setup_horizontal_layout(self, overlaps: List[float]):
        """设置水平布局"""
        # 计算每个相机的有效宽度
        total_overlap = sum(overlaps)
        base_width = self.output_width / (self.num_cameras - total_overlap)

        x_offset = 0
        for i in range(self.num_cameras):
            region = {
                'id': i,
                'x': int(x_offset),
                'y': 0,
                'width': int(base_width),
                'height': self.output_height
            }

            if i > 0:
                region['overlap_left'] = int(overlaps[i - 1] * base_width)
            else:
                region['overlap_left'] = 0

            if i < self.num_cameras - 1:
                region['overlap_right'] = int(overlaps[i] * base_width)
            else:
                region['overlap_right'] = 0

            self.camera_regions.append(region)

            if i < self.num_cameras - 1:
                x_offset += base_width - overlaps[i] * base_width

        logger.info(f"水平布局设置完成: {len(self.camera_regions)} 个区域")

    def _setup_vertical_layout(self, overlaps: List[float]):
        """设置垂直布局"""
        total_overlap = sum(overlaps)
        base_height = self.output_height / (self.num_cameras - total_overlap)

        y_offset = 0
        for i in range(self.num_cameras):
            region = {
                'id': i,
                'x': 0,
                'y': int(y_offset),
                'width': self.output_width,
                'height': int(base_height)
            }

            if i > 0:
                region['overlap_top'] = int(overlaps[i - 1] * base_height)
            else:
                region['overlap_top'] = 0

            if i < self.num_cameras - 1:
                region['overlap_bottom'] = int(overlaps[i] * base_height)
            else:
                region['overlap_bottom'] = 0

            self.camera_regions.append(region)

            if i < self.num_cameras - 1:
                y_offset += base_height - overlaps[i] * base_height

    def _compute_blend_masks(self):
        """计算融合掩码"""
        self.blend_masks = []

        for i, region in enumerate(self.camera_regions):
            mask = np.ones((region['height'], region['width']), dtype=np.float32)

            if self.blend_type == BlendType.NONE:
                pass
            elif self.blend_type in [BlendType.LINEAR, BlendType.FEATHER]:
                # 线性渐变融合
                if region.get('overlap_left', 0) > 0:
                    blend_w = min(region['overlap_left'], self.blend_width)
                    for x in range(blend_w):
                        mask[:, x] = x / blend_w

                if region.get('overlap_right', 0) > 0:
                    blend_w = min(region['overlap_right'], self.blend_width)
                    for x in range(blend_w):
                        mask[:, -(x + 1)] = x / blend_w

                if region.get('overlap_top', 0) > 0:
                    blend_h = min(region['overlap_top'], self.blend_width)
                    for y in range(blend_h):
                        mask[y, :] *= y / blend_h

                if region.get('overlap_bottom', 0) > 0:
                    blend_h = min(region['overlap_bottom'], self.blend_width)
                    for y in range(blend_h):
                        mask[-(y + 1), :] *= y / blend_h

            self.blend_masks.append(mask)

        logger.info(f"融合掩码计算完成: {len(self.blend_masks)} 个")

    def stitch(
        self,
        images: List[np.ndarray],
        masks: Optional[List[np.ndarray]] = None
    ) -> np.ndarray:
        """
        拼接图像

        Args:
            images: 校正后的图像列表
            masks: 可选的有效区域掩码列表

        Returns:
            拼接后的全景图
        """
        if len(images) != self.num_cameras:
            raise ValueError(f"图像数量 ({len(images)}) 与相机数量 "
                           f"({self.num_cameras}) 不匹配")

        if not self.camera_regions:
            # 使用默认水平布局
            self.setup_camera_layout("horizontal")

        if self.blend_type == BlendType.MULTIBAND:
            return self._stitch_multiband(images, masks)
        else:
            return self._stitch_simple(images, masks)

    def _stitch_simple(
        self,
        images: List[np.ndarray],
        masks: Optional[List[np.ndarray]] = None
    ) -> np.ndarray:
        """简单拼接 (线性融合或直接拼接)"""
        # 创建输出图像和权重累加器
        output = np.zeros((self.output_height, self.output_width, 3),
                         dtype=np.float32)
        weight_sum = np.zeros((self.output_height, self.output_width),
                             dtype=np.float32)

        for i, (image, region) in enumerate(zip(images, self.camera_regions)):
            # 调整图像大小以匹配区域
            resized = cv2.resize(image, (region['width'], region['height']))

            # 获取融合掩码
            if i < len(self.blend_masks):
                blend_mask = self.blend_masks[i]
            else:
                blend_mask = np.ones((region['height'], region['width']),
                                    dtype=np.float32)

            # 如果提供了有效区域掩码，与融合掩码相乘
            if masks is not None and i < len(masks):
                valid_mask = cv2.resize(masks[i].astype(np.float32) / 255.0,
                                       (region['width'], region['height']))
                blend_mask = blend_mask * valid_mask

            # 提取目标区域
            x1, y1 = region['x'], region['y']
            x2 = min(x1 + region['width'], self.output_width)
            y2 = min(y1 + region['height'], self.output_height)

            # 裁剪源图像以匹配
            src_w = x2 - x1
            src_h = y2 - y1

            # 加权累加
            for c in range(3):
                output[y1:y2, x1:x2, c] += resized[:src_h, :src_w, c] * blend_mask[:src_h, :src_w]

            weight_sum[y1:y2, x1:x2] += blend_mask[:src_h, :src_w]

        # 归一化
        weight_sum = np.maximum(weight_sum, 1e-6)
        for c in range(3):
            output[:, :, c] /= weight_sum

        return output.astype(np.uint8)

    def _stitch_multiband(
        self,
        images: List[np.ndarray],
        masks: Optional[List[np.ndarray]] = None
    ) -> np.ndarray:
        """多频带融合拼接"""
        num_levels = 4  # 金字塔层数

        # 创建高斯金字塔和拉普拉斯金字塔
        laplacian_pyr_images = []
        gaussian_pyr_masks = []

        for i, (image, region) in enumerate(zip(images, self.camera_regions)):
            resized = cv2.resize(image, (region['width'], region['height']))

            # 获取掩码
            if i < len(self.blend_masks):
                mask = self.blend_masks[i]
            else:
                mask = np.ones((region['height'], region['width']),
                              dtype=np.float32)

            # 构建拉普拉斯金字塔
            lap_pyr = self._build_laplacian_pyramid(resized, num_levels)
            laplacian_pyr_images.append(lap_pyr)

            # 构建掩码的高斯金字塔
            mask_3c = np.stack([mask] * 3, axis=-1)
            gauss_pyr = self._build_gaussian_pyramid(mask_3c, num_levels)
            gaussian_pyr_masks.append(gauss_pyr)

        # 在每个层级进行融合
        blended_pyr = []
        for level in range(num_levels):
            blended = np.zeros_like(laplacian_pyr_images[0][level], dtype=np.float32)
            weight_sum = np.zeros_like(blended)

            for i, region in enumerate(self.camera_regions):
                # 这里简化处理，实际应考虑区域偏移
                lap = laplacian_pyr_images[i][level].astype(np.float32)
                mask = gaussian_pyr_masks[i][level]

                blended += lap * mask
                weight_sum += mask

            weight_sum = np.maximum(weight_sum, 1e-6)
            blended /= weight_sum
            blended_pyr.append(blended)

        # 重建图像
        result = self._reconstruct_laplacian_pyramid(blended_pyr)

        return np.clip(result, 0, 255).astype(np.uint8)

    def _build_gaussian_pyramid(
        self,
        image: np.ndarray,
        levels: int
    ) -> List[np.ndarray]:
        """构建高斯金字塔"""
        pyr = [image.astype(np.float32)]
        for _ in range(levels - 1):
            image = cv2.pyrDown(image)
            pyr.append(image.astype(np.float32))
        return pyr

    def _build_laplacian_pyramid(
        self,
        image: np.ndarray,
        levels: int
    ) -> List[np.ndarray]:
        """构建拉普拉斯金字塔"""
        gaussian_pyr = self._build_gaussian_pyramid(image, levels)
        laplacian_pyr = []

        for i in range(levels - 1):
            expanded = cv2.pyrUp(gaussian_pyr[i + 1])
            # 确保尺寸匹配
            h, w = gaussian_pyr[i].shape[:2]
            expanded = cv2.resize(expanded, (w, h))
            laplacian = gaussian_pyr[i] - expanded
            laplacian_pyr.append(laplacian)

        laplacian_pyr.append(gaussian_pyr[-1])
        return laplacian_pyr

    def _reconstruct_laplacian_pyramid(
        self,
        pyramid: List[np.ndarray]
    ) -> np.ndarray:
        """从拉普拉斯金字塔重建图像"""
        image = pyramid[-1]
        for i in range(len(pyramid) - 2, -1, -1):
            expanded = cv2.pyrUp(image)
            h, w = pyramid[i].shape[:2]
            expanded = cv2.resize(expanded, (w, h))
            image = expanded + pyramid[i]
        return image

    def find_seams(
        self,
        images: List[np.ndarray]
    ) -> List[np.ndarray]:
        """
        查找最佳接缝位置

        Args:
            images: 输入图像列表

        Returns:
            接缝掩码列表
        """
        if self.seam_finder == SeamFinder.NONE:
            return [np.ones((img.shape[0], img.shape[1]), dtype=np.uint8) * 255
                   for img in images]

        # 简化的接缝查找 - 基于梯度
        seam_masks = []
        for i in range(len(images) - 1):
            img1 = images[i]
            img2 = images[i + 1]

            # 计算重叠区域
            overlap = min(img1.shape[1], img2.shape[1]) // 4

            # 在重叠区域查找最佳接缝
            seam = self._find_seam_dp(
                img1[:, -overlap:],
                img2[:, :overlap]
            )

            # 创建掩码
            mask = np.ones((img1.shape[0], img1.shape[1]), dtype=np.uint8) * 255
            for y, x in enumerate(seam):
                mask[y, -overlap + x:] = 0

            seam_masks.append(mask)

        # 最后一个图像的掩码
        seam_masks.append(
            np.ones((images[-1].shape[0], images[-1].shape[1]),
                   dtype=np.uint8) * 255
        )

        return seam_masks

    def _find_seam_dp(
        self,
        img1: np.ndarray,
        img2: np.ndarray
    ) -> List[int]:
        """使用动态规划查找最佳接缝"""
        # 计算差异图
        diff = cv2.absdiff(img1, img2)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # 添加梯度惩罚
        gradient = cv2.Sobel(img1, cv2.CV_32F, 1, 0)
        gradient_gray = cv2.cvtColor(np.abs(gradient).astype(np.uint8),
                                     cv2.COLOR_BGR2GRAY)
        cost = diff_gray + gradient_gray * 0.5

        h, w = cost.shape

        # 动态规划
        dp = np.copy(cost)
        path = np.zeros((h, w), dtype=np.int32)

        for y in range(1, h):
            for x in range(w):
                candidates = []
                for dx in [-1, 0, 1]:
                    nx = x + dx
                    if 0 <= nx < w:
                        candidates.append((dp[y - 1, nx], nx))

                best_cost, best_x = min(candidates, key=lambda t: t[0])
                dp[y, x] += best_cost
                path[y, x] = best_x

        # 回溯找最佳路径
        seam = []
        x = np.argmin(dp[-1])
        seam.append(x)

        for y in range(h - 1, 0, -1):
            x = path[y, x]
            seam.append(x)

        seam.reverse()
        return seam


class SimplePanoramaStitcher:
    """
    简化版全景拼接器
    直接将N个图像按顺序拼接 (上下或左右排列)
    """

    def __init__(self, layout: str = "vertical"):
        """
        Args:
            layout: "vertical" (上下拼接) 或 "horizontal" (左右拼接)
        """
        self.layout = layout

    def stitch(self, images: List[np.ndarray]) -> np.ndarray:
        """
        简单拼接图像

        Args:
            images: 图像列表

        Returns:
            拼接后的图像
        """
        if not images:
            raise ValueError("图像列表为空")

        if self.layout == "vertical":
            return np.vstack(images)
        else:
            return np.hstack(images)

    def stitch_with_blend(
        self,
        images: List[np.ndarray],
        blend_width: int = 50
    ) -> np.ndarray:
        """
        带融合的拼接

        Args:
            images: 图像列表
            blend_width: 融合区域宽度

        Returns:
            拼接后的图像
        """
        if len(images) < 2:
            return images[0] if images else np.array([])

        result = images[0].copy()

        for i in range(1, len(images)):
            result = self._blend_two_images(result, images[i], blend_width)

        return result

    def _blend_two_images(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        blend_width: int
    ) -> np.ndarray:
        """融合两张图像"""
        if self.layout == "vertical":
            # 垂直拼接
            h1, w1 = img1.shape[:2]
            h2, w2 = img2.shape[:2]

            # 确保宽度一致
            target_w = max(w1, w2)
            if w1 != target_w:
                img1 = cv2.resize(img1, (target_w, h1))
            if w2 != target_w:
                img2 = cv2.resize(img2, (target_w, h2))

            # 创建融合区域
            blend_h = min(blend_width, h1 // 4, h2 // 4)

            # 非重叠部分
            result_top = img1[:-blend_h]
            result_bottom = img2[blend_h:]

            # 融合部分
            overlap1 = img1[-blend_h:].astype(np.float32)
            overlap2 = img2[:blend_h].astype(np.float32)

            alpha = np.linspace(1, 0, blend_h).reshape(-1, 1, 1)
            blended = (overlap1 * alpha + overlap2 * (1 - alpha)).astype(np.uint8)

            result = np.vstack([result_top, blended, result_bottom])

        else:
            # 水平拼接
            h1, w1 = img1.shape[:2]
            h2, w2 = img2.shape[:2]

            # 确保高度一致
            target_h = max(h1, h2)
            if h1 != target_h:
                img1 = cv2.resize(img1, (w1, target_h))
            if h2 != target_h:
                img2 = cv2.resize(img2, (w2, target_h))

            blend_w = min(blend_width, w1 // 4, w2 // 4)

            result_left = img1[:, :-blend_w]
            result_right = img2[:, blend_w:]

            overlap1 = img1[:, -blend_w:].astype(np.float32)
            overlap2 = img2[:, :blend_w].astype(np.float32)

            alpha = np.linspace(1, 0, blend_w).reshape(1, -1, 1)
            blended = (overlap1 * alpha + overlap2 * (1 - alpha)).astype(np.uint8)

            result = np.hstack([result_left, blended, result_right])

        return result
