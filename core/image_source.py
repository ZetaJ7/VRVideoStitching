"""
图像源模块
支持从相机、视频文件、图像文件读取帧
"""

import numpy as np
import cv2
from typing import List, Optional, Union, Iterator, Tuple
from abc import ABC, abstractmethod
from pathlib import Path
import threading
import queue
import logging
import time

logger = logging.getLogger(__name__)


class ImageSource(ABC):
    """图像源抽象基类"""

    @abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """读取一帧图像"""
        pass

    @abstractmethod
    def is_opened(self) -> bool:
        """检查是否已打开"""
        pass

    @abstractmethod
    def release(self):
        """释放资源"""
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class FileSource(ImageSource):
    """
    文件图像源
    支持读取单张图像或图像序列
    """

    def __init__(
        self,
        paths: Union[str, List[str]],
        loop: bool = False
    ):
        """
        Args:
            paths: 图像路径或路径列表
            loop: 是否循环读取
        """
        if isinstance(paths, str):
            paths = [paths]

        self.paths = [Path(p) for p in paths]
        self.loop = loop
        self.current_index = 0
        self._images: List[Optional[np.ndarray]] = [None] * len(self.paths)
        self._opened = True

        # 验证路径
        for p in self.paths:
            if not p.exists():
                logger.warning(f"图像文件不存在: {p}")

        logger.info(f"FileSource 初始化: {len(self.paths)} 个文件")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """读取下一帧"""
        if self.current_index >= len(self.paths):
            if self.loop:
                self.current_index = 0
            else:
                return False, None

        path = self.paths[self.current_index]

        # 尝试使用缓存
        if self._images[self.current_index] is not None:
            img = self._images[self.current_index].copy()
        else:
            img = cv2.imread(str(path))
            if img is not None and len(self.paths) <= 10:
                # 少量图像时缓存
                self._images[self.current_index] = img.copy()

        self.current_index += 1

        if img is None:
            logger.warning(f"无法读取图像: {path}")
            return False, None

        return True, img

    def read_all(self) -> List[np.ndarray]:
        """读取所有图像"""
        images = []
        for path in self.paths:
            img = cv2.imread(str(path))
            if img is not None:
                images.append(img)
            else:
                logger.warning(f"无法读取图像: {path}")
        return images

    def reset(self):
        """重置到开始位置"""
        self.current_index = 0

    def is_opened(self) -> bool:
        return self._opened

    def release(self):
        self._opened = False
        self._images = []


class CameraSource(ImageSource):
    """
    相机图像源
    支持USB相机和网络相机
    """

    def __init__(
        self,
        device: Union[int, str],
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        codec: str = "MJPG"
    ):
        """
        Args:
            device: 设备索引或路径
            width: 采集宽度
            height: 采集高度
            fps: 帧率
            codec: 编解码器
        """
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self.codec = codec

        # 打开相机
        if isinstance(device, str) and device.startswith(('rtsp://', 'http://')):
            self.cap = cv2.VideoCapture(device)
        else:
            self.cap = cv2.VideoCapture(int(device) if isinstance(device, str) else device)

        if self.cap.isOpened():
            self._configure()
            logger.info(f"相机 {device} 打开成功")
        else:
            logger.error(f"无法打开相机: {device}")

    def _configure(self):
        """配置相机参数"""
        # 设置分辨率
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        # 设置帧率
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        # 设置编解码器
        if self.codec:
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)

        # 减少缓冲
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # 获取实际参数
        actual_w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        logger.info(f"相机实际参数: {actual_w}x{actual_h} @ {actual_fps}fps")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """读取一帧"""
        return self.cap.read()

    def is_opened(self) -> bool:
        return self.cap.isOpened()

    def release(self):
        if self.cap is not None:
            self.cap.release()


class MultiCameraSource:
    """
    多相机同步采集源
    """

    def __init__(
        self,
        devices: List[Union[int, str]],
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        sync: bool = True
    ):
        """
        Args:
            devices: 设备列表
            width: 采集宽度
            height: 采集高度
            fps: 帧率
            sync: 是否同步采集
        """
        self.cameras: List[CameraSource] = []
        self.sync = sync

        for device in devices:
            cam = CameraSource(device, width, height, fps)
            self.cameras.append(cam)

        self.num_cameras = len(self.cameras)

        # 同步采集相关
        if sync:
            self._frame_queues: List[queue.Queue] = [
                queue.Queue(maxsize=2) for _ in range(self.num_cameras)
            ]
            self._threads: List[threading.Thread] = []
            self._running = False

        logger.info(f"MultiCameraSource 初始化: {self.num_cameras} 个相机")

    def start(self):
        """启动异步采集线程"""
        if not self.sync:
            return

        self._running = True
        for i in range(self.num_cameras):
            t = threading.Thread(target=self._capture_thread, args=(i,))
            t.daemon = True
            t.start()
            self._threads.append(t)

        logger.info("采集线程已启动")

    def stop(self):
        """停止采集线程"""
        self._running = False
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads = []

    def _capture_thread(self, camera_id: int):
        """采集线程"""
        cam = self.cameras[camera_id]
        q = self._frame_queues[camera_id]

        while self._running:
            ret, frame = cam.read()
            if ret:
                # 如果队列满了，丢弃旧帧
                if q.full():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                q.put(frame)
            else:
                time.sleep(0.001)

    def read(self) -> Tuple[bool, List[Optional[np.ndarray]]]:
        """
        读取所有相机的一帧

        Returns:
            (success, frames): 成功标志和帧列表
        """
        frames = []

        if self.sync and self._running:
            # 从队列获取
            for q in self._frame_queues:
                try:
                    frame = q.get(timeout=0.1)
                    frames.append(frame)
                except queue.Empty:
                    frames.append(None)
        else:
            # 直接读取
            for cam in self.cameras:
                ret, frame = cam.read()
                frames.append(frame if ret else None)

        success = all(f is not None for f in frames)
        return success, frames

    def read_sync(self, timeout: float = 0.1) -> Tuple[bool, List[np.ndarray]]:
        """
        同步读取所有相机帧

        Args:
            timeout: 超时时间(秒)

        Returns:
            (success, frames)
        """
        # 先对所有相机执行 grab
        for cam in self.cameras:
            cam.cap.grab()

        # 再 retrieve 所有帧
        frames = []
        for cam in self.cameras:
            ret, frame = cam.cap.retrieve()
            if ret:
                frames.append(frame)
            else:
                return False, []

        return True, frames

    def is_opened(self) -> bool:
        return all(cam.is_opened() for cam in self.cameras)

    def release(self):
        self.stop()
        for cam in self.cameras:
            cam.release()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class VideoSource(ImageSource):
    """
    视频文件源
    """

    def __init__(
        self,
        path: str,
        loop: bool = False
    ):
        """
        Args:
            path: 视频文件路径
            loop: 是否循环播放
        """
        self.path = Path(path)
        self.loop = loop
        self.cap = cv2.VideoCapture(str(self.path))

        if self.cap.isOpened():
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            logger.info(f"视频打开成功: {self.path}, "
                       f"{self.width}x{self.height} @ {self.fps}fps, "
                       f"{self.frame_count} 帧")
        else:
            logger.error(f"无法打开视频: {path}")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        ret, frame = self.cap.read()

        if not ret and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()

        return ret, frame

    def seek(self, frame_number: int):
        """跳转到指定帧"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    def get_position(self) -> int:
        """获取当前帧位置"""
        return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))

    def is_opened(self) -> bool:
        return self.cap.isOpened()

    def release(self):
        if self.cap is not None:
            self.cap.release()


class MultiVideoSource:
    """
    多视频同步源
    """

    def __init__(
        self,
        paths: List[str],
        loop: bool = False,
        sync_by_frame: bool = True
    ):
        """
        Args:
            paths: 视频文件路径列表
            loop: 是否循环播放
            sync_by_frame: 是否按帧同步
        """
        self.videos = [VideoSource(p, loop) for p in paths]
        self.sync_by_frame = sync_by_frame

        logger.info(f"MultiVideoSource 初始化: {len(self.videos)} 个视频")

    def read(self) -> Tuple[bool, List[Optional[np.ndarray]]]:
        """读取所有视频的一帧"""
        frames = []
        for video in self.videos:
            ret, frame = video.read()
            frames.append(frame if ret else None)

        success = all(f is not None for f in frames)
        return success, frames

    def seek(self, frame_number: int):
        """所有视频跳转到指定帧"""
        for video in self.videos:
            video.seek(frame_number)

    def is_opened(self) -> bool:
        return all(v.is_opened() for v in self.videos)

    def release(self):
        for video in self.videos:
            video.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


def create_source(
    source_type: str,
    **kwargs
) -> Union[ImageSource, MultiCameraSource, MultiVideoSource]:
    """
    工厂函数: 创建图像源

    Args:
        source_type: 源类型 ("file", "camera", "video", "multi_camera", "multi_video")
        **kwargs: 对应源的参数

    Returns:
        图像源对象
    """
    if source_type == "file":
        return FileSource(**kwargs)
    elif source_type == "camera":
        return CameraSource(**kwargs)
    elif source_type == "video":
        return VideoSource(**kwargs)
    elif source_type == "multi_camera":
        return MultiCameraSource(**kwargs)
    elif source_type == "multi_video":
        return MultiVideoSource(**kwargs)
    else:
        raise ValueError(f"未知的源类型: {source_type}")
