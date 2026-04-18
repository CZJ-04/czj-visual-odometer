import cv2
import numpy as np
import csv
import os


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

        # 基本参数设置
        self.VT_IMG_CROP_X_RANGE = VT_IMG_CROP_X_RANGE
        self.VT_IMG_CROP_Y_RANGE = VT_IMG_CROP_Y_RANGE

        # 初始化特征检测器和匹配器
        self.detector = cv2.SIFT_create(
            nfeatures=500,  # 特征点数量
            contrastThreshold=0.04,  # 对比度阈值
            edgeThreshold=10  # 边缘阈值
        )
        # 使用FLANN匹配器，通常比BFMatcher更快
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        self.matcher = cv2.FlannBasedMatcher(index_params, search_params)

        # 计算模板特征
        self.template_keypoints, self.template_descriptors = self._extract_features(
            input_frame)

    def _extract_features(self, frame):
        """提取图像特征"""
        # 预处理图像
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        # 裁剪感兴趣区域
        roi = gray[self.VT_IMG_CROP_Y_RANGE, self.VT_IMG_CROP_X_RANGE]

        # 图像增强
        roi = cv2.equalizeHist(roi)

        # 检测特征点和描述符
        keypoints, descriptors = self.detector.detectAndCompute(roi, None)

        return keypoints, descriptors

    def match(self, input_frame):
        """使用特征匹配进行模板匹配"""
        # 获取当前帧的特征
        curr_keypoints, curr_descriptors = self._extract_features(input_frame)

        if curr_descriptors is None or self.template_descriptors is None:
            return float('inf')

        # 确保描述符是float32类型
        if curr_descriptors.dtype != np.float32:
            curr_descriptors = curr_descriptors.astype(np.float32)
        if self.template_descriptors.dtype != np.float32:
            self.template_descriptors = self.template_descriptors.astype(
                np.float32)

        try:
            # 寻找最佳匹配
            matches = self.matcher.knnMatch(self.template_descriptors,
                                            curr_descriptors,
                                            k=2)

            # 应用Lowe's ratio测试来筛选好的匹配
            good_matches = []
            for m, n in matches:
                if m.distance < 0.7 * n.distance:  # 0.7是一个经验值
                    good_matches.append(m)

            # 计算匹配分数
            if len(good_matches) > 10:  # 至少需要10个好的匹配点
                # 计算平均距离作为匹配分数
                match_score = sum(
                    match.distance
                    for match in good_matches) / len(good_matches)
                return match_score
            else:
                return float('inf')

        except Exception as e:
            print(f"匹配过程出错: {str(e)}")
            return float('inf')

    def convert_frame(self, input_frame):
        """保留此方法以保持向后兼容"""
        return self._extract_features(input_frame)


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
        self.global_decay = global_decay
        self.match_threshold = match_threshold

        self.templates = []
        self.current_template = None

    def __getitem__(self, index):
        return self.templates[index]

    def match(self, input_frame, x, y, z, yaw, height):
        match_scores = []
        for t in self.templates:
            score = t.match(input_frame)
            match_scores.append(score)

        templates_length = len(self.templates)
        print(f"templates length: {templates_length}")
        if len(match_scores) == 0 or min(match_scores) > self.match_threshold:
            # no matches, so build a new one
            new_template = self.template_generator(input_frame, x, y, z, yaw,
                                                   height)
            self.templates.append(new_template)
            if len(match_scores) != 0:
                print(f"min match_scores: {min(match_scores)}")
            return new_template

        best_index = match_scores.index(min(match_scores))  # 找到匹配分数最低的模板索引
        best_template = self.templates[best_index]  # 获取最匹配的模板
        print(f"best_template index: {best_index}")

        # 设置 CSV 文件名称
        file_name = "match_scores.csv"
        file_exists = os.path.isfile(file_name)
        with open(file_name, mode='a', newline='') as file:
            writer = csv.writer(file)

            # 如果文件不存在，写入表头
            if not file_exists:
                writer.writerow(["Template Length", "Best Template Index"])

            # 写入数据
            writer.writerow([templates_length, best_index])

        return best_template
