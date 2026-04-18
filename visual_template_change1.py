import cv2
import numpy as np
import multiprocessing
from concurrent.futures import ThreadPoolExecutor


# 添加RingBuffer类定义
class RingBuffer:

    def __init__(self, size, shape):
        self.size = size
        self.data = [np.zeros(shape) for _ in range(size)]
        self.index = 0

    def get(self):
        return self.data[self.index]

    def next(self):
        self.index = (self.index + 1) % self.size
        return self.data[self.index]

    def clear(self):
        """清空缓冲区"""
        self.data = [np.zeros(self.data[0].shape) for _ in range(self.size)]
        self.index = 0


class ViewTemplate(object):

    def __init__(self, gcX, gcY, gcZ, curYawTheta,
                 curPitchTheta):  # curPitchTheta 就是高度？
        self.gcX = gcX
        self.gcY = gcY
        self.gcZ = gcZ
        self.curYawTheta = curYawTheta
        self.curPitchTheta = curPitchTheta
        self.exps = []

    # def match(self, input_frame):
    #     raise NotImplemented


class IntensityProfileTemplate(ViewTemplate):
    """A very simple view template as described in Milford and Wyeth's
       original algorithm.  Basically, just compute an intensity profile
       over some region of the image. Simple, but suprisingly effective
       under certain conditions
    """

    def __init__(self, input_frame, gcX, gcY, gcZ, curYawTheta, curPitchTheta,
                 VT_IMG_CROP_Y_RANGE, VT_IMG_CROP_X_RANGE):
        ViewTemplate.__init__(self, gcX, gcY, gcZ, curYawTheta, curPitchTheta)

        self.VT_IMG_CROP_X_RANGE = VT_IMG_CROP_X_RANGE
        self.VT_IMG_CROP_Y_RANGE = VT_IMG_CROP_Y_RANGE
        self.VT_IMG_RESIZE_Y_RANGE = 12
        self.VT_IMG_RESIZE_X_RANGE = 16
        self.VT_IMG_HALF_OFFSET = [
            0, int(np.floor(self.VT_IMG_RESIZE_X_RANGE / 2))
        ]  # VT_IMG_HALF_OFFSET = [0 floor(VT_IMG_RESIZE_X_RANGE / 2)]
        self.PATCH_SIZE_Y_K = 5
        self.PATCH_SIZE_X_K = 5
        self.VT_IMG_Y_SHIFT = 3
        self.VT_IMG_X_SHIFT = 5

        # 初始化RingBuffer
        shape = (self.VT_IMG_RESIZE_Y_RANGE, self.VT_IMG_RESIZE_X_RANGE)
        self.buffer = RingBuffer(50, shape)  # 保存最近50帧

        self.first = True

        # 添加特征检测器
        self.feature_detector = cv2.SIFT_create()
        # 添加特征匹配器
        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)

        # 计算模板图像的特征点
        self.template = self.convert_frame(input_frame)
        self.template_keypoints, self.template_descriptors = self.detect_features(
            input_frame)

    def convert_frame(self, input_frame):
        "Convert an input frame into an intensity line-profile"

        sub_im = input_frame[self.VT_IMG_CROP_Y_RANGE,
                             self.VT_IMG_CROP_X_RANGE]  #图像剪裁
        vtResizedImg = cv2.resize(
            sub_im,
            (self.VT_IMG_RESIZE_X_RANGE, self.VT_IMG_RESIZE_Y_RANGE))  # 图像缩放
        normVtImg = np.zeros(
            (self.VT_IMG_RESIZE_Y_RANGE, self.VT_IMG_RESIZE_X_RANGE))

        extVtImg = np.zeros(
            (self.VT_IMG_RESIZE_Y_RANGE + self.PATCH_SIZE_Y_K - 1,
             self.VT_IMG_RESIZE_X_RANGE + self.PATCH_SIZE_X_K - 1))
        #将图像嵌套在拓展的中间。
        extVtImg[int(np.fix((self.PATCH_SIZE_Y_K + 1) / 2) - 1): int(np.fix((self.PATCH_SIZE_Y_K + 1) / 2) \
            + self.VT_IMG_RESIZE_Y_RANGE - 1), int(np.fix((self.PATCH_SIZE_X_K + 1) / 2) - 1): int(np.fix((self.PATCH_SIZE_X_K + 1) / 2) \
                                                           + self.VT_IMG_RESIZE_X_RANGE - 1)] = vtResizedImg

        #像素归一化，在（0，255）之中
        for v in range(0, self.VT_IMG_RESIZE_Y_RANGE):
            for u in range(0, self.VT_IMG_RESIZE_X_RANGE):
                patchImg = extVtImg[v:v + self.PATCH_SIZE_Y_K - 1,
                                    u:u + self.PATCH_SIZE_X_K - 1]
                meanPatchImg = np.mean(patchImg)
                stdPatchIMG = np.std(patchImg)
                normVtImg[v, u] = (vtResizedImg[v, u] -
                                   meanPatchImg) / stdPatchIMG / 255

        return normVtImg

    def detect_features(self, frame):
        """检测图像特征点"""
        # 预处理图像
        sub_im = frame[self.VT_IMG_CROP_Y_RANGE, self.VT_IMG_CROP_X_RANGE]
        gray = cv2.cvtColor(sub_im, cv2.COLOR_BGR2GRAY) if len(
            sub_im.shape) == 3 else sub_im

        # 检测特征点
        keypoints, descriptors = self.feature_detector.detectAndCompute(
            gray, None)
        return keypoints, descriptors

    def compare_segments(self, seg1, seg2, slenY, slenX, cwlY, cwlX):
        mindiff = 1e7
        minoffsetX = 1e7
        minoffsetY = 1e7
        for halfOffset in self.VT_IMG_HALF_OFFSET:
            seg2 = np.roll(seg2, halfOffset, axis=1)

            for offsetY in range(0, slenY + 1):
                for offsetX in range(0, slenX + 1):
                    cdiff = abs(seg1[offsetY:cwlY, offsetX:cwlX] -
                                seg2[0:cwlY - offsetY, 0:cwlX - offsetX])

                    cdiff = sum(
                        sum(cdiff)) / (cwlY - offsetY) * (cwlX - offsetX)
                    if cdiff < mindiff:
                        mindiff = cdiff
                        minoffsetX = offsetX
                        minoffsetY = offsetY

            for offsetY in range(1, slenY + 1):
                for offsetX in range(1, slenX + 1):
                    cdiff = abs(seg1[0:cwlY - offsetY, 0:cwlX - offsetX] -
                                seg2[offsetY:cwlY, offsetX:cwlX])
                    cdiff = sum(
                        sum(cdiff)) / (cwlY - offsetY) * (cwlX - offsetX)
                    if cdiff < mindiff:
                        mindiff = cdiff
                        minoffsetX = -offsetX
                        minoffsetY = -offsetY

        offsetX = minoffsetX
        offsetY = minoffsetY
        sdif = mindiff

        return offsetY, offsetX, sdif

    def match(self, input_frame):
        """结合特征点匹配和强度剖面的混合匹配方法"""
        # 移除对父类match方法的调用
        # 直接实现原来的强度剖面匹配逻辑
        sub_im = input_frame[self.VT_IMG_CROP_Y_RANGE,
                             self.VT_IMG_CROP_X_RANGE]
        current = self.convert_frame(sub_im)

        # 计算强度剖面匹配分数
        intensity_score = np.sum(np.abs(self.template - current))

        # 计算特征点匹配分数
        keypoints, descriptors = self.detect_features(input_frame)

        if descriptors is None or self.template_descriptors is None:
            return intensity_score  # 如果没有检测到特征点，返回强度剖面匹配分数

        # 特征点匹配
        matches = self.matcher.match(descriptors, self.template_descriptors)

        # 计算平均匹配距离
        if len(matches) > 0:
            feature_score = sum(m.distance for m in matches) / len(matches)
        else:
            feature_score = float('inf')

        # 综合两种分数（可以调整权重）
        INTENSITY_WEIGHT = 0.6
        FEATURE_WEIGHT = 0.4

        combined_score = INTENSITY_WEIGHT * intensity_score + FEATURE_WEIGHT * feature_score
        return combined_score


class ViewTemplateCollection(object):
    """ A collection of simple visual templates against which an incoming
        frame can be compared.  The entire collection of templates is matched
        against an incoming frame, and either the best match is returned, or
        a new template is created from the input image in the event that none
        of the templates match well enough

        (Matlab equivalent: rs_visual_template)

    """

    def __init__(self, template_generator, match_threshold, global_decay):
        """
        Arguments:
        template_generator -- a callable object that generates a ViewTemplate
                              subclass
        match_threshold -- the threshold below which a subtemplate's match
                           is considered "good enough".  Failure to match at
                           this threshold will result in the generation of a
                           new template object
        global_decay -- not currently used

        """
        self.template_generator = template_generator
        self.match_threshold = match_threshold
        self.global_decay = global_decay
        self.templates = []
        self.current_template = None
        self.executor = ThreadPoolExecutor(
            max_workers=multiprocessing.cpu_count())

    def match(self, input_frame, x, y, z, yaw, height):
        """匹配或创建新模板"""
        # 如果是第一个模板，直接创建
        if not self.templates:
            new_template = self.template_generator(input_frame, x, y, z, yaw,
                                                   height)
            self.templates.append(new_template)
            self.current_template = new_template
            return new_template

        # 并行计算所有模板的匹配分数
        futures = [
            self.executor.submit(template.match, input_frame)
            for template in self.templates
        ]

        # 收集结果
        match_scores = [future.result() for future in futures]

        if min(match_scores) > self.match_threshold:
            new_template = self.template_generator(input_frame, x, y, z, yaw,
                                                   height)
            self.templates.append(new_template)
            self.current_template = new_template
            return new_template

        best_match = self.templates[match_scores.index(min(match_scores))]
        self.current_template = best_match
        return best_match

    def __getitem__(self, index):
        if not self.templates:
            raise ValueError(
                "No templates available. Please create at least one template first."
            )
        return self.templates[index]

    def get_first_template(self):
        """获取第一个模板，如果不存在则返回None"""
        return self.templates[0] if self.templates else None
