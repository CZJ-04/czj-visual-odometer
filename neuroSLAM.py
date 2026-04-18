import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

import grid_cells_network_change
import yaw_height_hdc_network_change
import multilayered_experience_map_change
import visual_odometry_change
import visual_template_change1

from functools import partial


class neuroSLAM(object):

    def __init__(self, image_source_list):
        self.image_source_list = image_source_list
        self.time_step = 0

        # 添加数据集保存路径
        self.dataset_dir = r"D:\Python\NeuroSLAM\NeuroSLAM_python\datasets"
        if not os.path.exists(self.dataset_dir):
            os.makedirs(self.dataset_dir)

        # 创建或清空坐标文件
        self.exp_map_file = os.path.join(self.dataset_dir,
                                         "exp_map_coords.txt")
        self.odo_map_file = os.path.join(self.dataset_dir,
                                         "odo_map_coords.txt")
        # 清空文件内容
        open(self.exp_map_file, 'w').close()
        open(self.odo_map_file, 'w').close()

        # 添加可视化目录的初始化
        self.visualization_dir = "visualization_results"
        if not os.path.exists(self.visualization_dir):
            os.makedirs(self.visualization_dir)

        # 创建所需的子目录
        os.makedirs(os.path.join(self.visualization_dir, 'frames'),
                    exist_ok=True)
        os.makedirs(os.path.join(self.visualization_dir, 'trajectories'),
                    exist_ok=True)
        os.makedirs(os.path.join(self.visualization_dir, 'network_states'),
                    exist_ok=True)

        gc_shape = [36, 36, 36]
        hdc_shape = [36, 36]

        self.view_templates = self.initialize_view_templates(
            gc_shape, hdc_shape)
        self.visual_odometer = self.initialize_odo()
        self.grid_cell_network = self.initialize_grid_cell_network()
        self.yaw_height_hdc_network = self.initialize_hdc_cell_network()
        self.experience_map = self.initialize_experience_map()

    # creating visual templatecollection and initializing it with the first image.
    def initialize_view_templates(self, gc_shape, hdc_shape):
        # 方案1：使用ROI（感兴趣区域）检测
        def roi_template(image):
            # 使用图像分割或边缘检测来动态确定ROI
            def get_dynamic_roi(img):
                # 转换为灰度图
                if len(img.shape) == 3:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                else:
                    gray = img

                # Canny边缘检测
                edges = cv2.Canny(gray, 50, 150)

                # 查找轮廓
                contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)

                # 获取最大轮廓区域
                if contours:
                    largest_contour = max(contours, key=cv2.contourArea)
                    x, y, w, h = cv2.boundingRect(largest_contour)
                    return slice(y, y + h), slice(x, x + w)

                # 如果没找到轮廓，返回默认值
                return slice(0, 120), slice(0, 160)

            # 动态获取ROI区域
            y_range, x_range = get_dynamic_roi(image)
            return visual_template_change1.IntensityProfileTemplate(
                VT_IMG_CROP_Y_RANGE=y_range, VT_IMG_CROP_X_RANGE=x_range)

        # 方案2：使用特征点检测
        def feature_based_template(image, x, y, z, yaw, height):

            def get_feature_roi(img):
                # 使用SIFT特征检测器
                sift = cv2.SIFT_create()
                keypoints = sift.detect(img, None)

                if keypoints:
                    # 获取特征点的坐标
                    points = np.float32([kp.pt for kp in keypoints])

                    # 计算特征点的边界框
                    min_x, min_y = np.min(points, axis=0)
                    max_x, max_y = np.max(points, axis=0)

                    # 添加边界余量
                    margin = 20
                    y_start = max(0, int(min_y) - margin)
                    y_end = min(img.shape[0], int(max_y) + margin)
                    x_start = max(0, int(min_x) - margin)
                    x_end = min(img.shape[1], int(max_x) + margin)

                    return slice(y_start, y_end), slice(x_start, x_end)

                return slice(0, 120), slice(0, 160)

            y_range, x_range = get_feature_roi(image)
            return visual_template_change1.IntensityProfileTemplate(
                input_frame=image,  # 添加必需参数
                gcX=x,  # 网格单元X坐标
                gcY=y,  # 网格单元Y坐标
                gcZ=z,  # 网格单元Z坐标
                curYawTheta=yaw,  # 当前偏航角
                curPitchTheta=height,  # 当前俯仰角
                VT_IMG_CROP_Y_RANGE=y_range,  # 可选参数
                VT_IMG_CROP_X_RANGE=x_range  # 可选参数
            )

        # 方案3：多尺度金字塔处理
        def pyramid_template(image):

            def get_pyramid_roi(img):
                # 创建图像金字塔
                pyramid = [img]
                for i in range(3):  # 创建3层金字塔
                    pyramid.append(cv2.pyrDown(pyramid[-1]))

                # 在最小尺度上检测特征
                small_img = pyramid[-1]
                # 使用Haar特征检测或其他方法
                # 这里使用简单的边缘检测示例
                edges = cv2.Canny(small_img, 50, 150)

                # 将ROI映射回原始尺度
                scale = 2**(len(pyramid) - 1)
                y_range = slice(0, edges.shape[0] * scale)
                x_range = slice(0, edges.shape[1] * scale)

                return y_range, x_range

            y_range, x_range = get_pyramid_roi(image)
            return visual_template_change1.IntensityProfileTemplate(
                VT_IMG_CROP_Y_RANGE=y_range, VT_IMG_CROP_X_RANGE=x_range)

        # 选择使用哪种模板方法
        template_method = feature_based_template  # 或 roi_template 或 pyramid_template

        # 创建模板集合
        templates = visual_template_change1.ViewTemplateCollection(
            template_method, global_decay=0.05, match_threshold=0.18)

        # 初始化第一帧
        im = cv2.imread(self.image_source_list[0], cv2.IMREAD_GRAYSCALE)
        templates.current_template = templates.match(im, gc_shape[0] / 2.0,
                                                     gc_shape[1] / 2.0,
                                                     gc_shape[2] / 2.0,
                                                     hdc_shape[0] / 2.0,
                                                     hdc_shape[1] / 2.0)
        return templates

    # initializing Visual Odometer
    def initialize_odo(self):
        im0 = cv2.imread(self.image_source_list[0], cv2.IMREAD_GRAYSCALE)
        vod = visual_odometry_change.VisualOdometry()
        vod.update(im0)
        return vod

    # initializing position of the grid cell network activity bubble at center
    def initialize_grid_cell_network(self):
        gc_net = grid_cells_network_change.GridCellsNetwork()

        v_temp = self.view_templates[0]
        gc_net.gc_iteration(self.visual_odometer.delta, v_temp)
        # pcmax = pcnet.get_pc_max(pcnet.avg_xywrap, pcnet.avg_thwrap)

        return gc_net

    # initializing position of the yaw-height cell network activity bubble at center
    def initialize_hdc_cell_network(self):
        hdc_net = yaw_height_hdc_network_change.yawHeightHdcNetwork()

        v_temp = self.view_templates[0]
        hdc_net.yaw_height_hdc_iteration(self.visual_odometer.delta, v_temp)
        # pcmax = pcnet.get_pc_max(pcnet.avg_xywrap, pcnet.avg_thwrap)

        return hdc_net

    def initialize_experience_map(self):
        emap = multilayered_experience_map_change.ExperienceMap()

        current_vt = self.view_templates.current_template

        emap.update(
            self.visual_odometer.delta[0], self.visual_odometer.delta[1],
            self.visual_odometer.delta[2],
            self.grid_cell_network.MAX_ACTIVE_XYZ_PATH[0],
            self.grid_cell_network.MAX_ACTIVE_XYZ_PATH[1],
            self.grid_cell_network.MAX_ACTIVE_XYZ_PATH[2],
            self.yaw_height_hdc_network.MAX_ACTIVE_YAW_HEIGHT_HIS_PATH[0],
            self.yaw_height_hdc_network.MAX_ACTIVE_YAW_HEIGHT_HIS_PATH[1],
            current_vt)

        return emap

    def current_exp(self):
        return self.experience_map.current_exp

    def evolve(self):
        c = self.time_step
        self.time_step += 1
        print(f"Processing image: {self.image_source_list[c]}")

        self.current_image = cv2.imread(self.image_source_list[c],
                                        cv2.IMREAD_GRAYSCALE)

        gc_max = self.grid_cell_network.get_gc_xyz()
        hdc_max = self.yaw_height_hdc_network.get_current_yaw_height_value()

        # get visual template
        v_temp = self.view_templates.match(self.current_image, gc_max[0],
                                           gc_max[1], gc_max[2], hdc_max[0],
                                           hdc_max[1])

        # get odometry
        self.current_odo = self.visual_odometer.update(self.current_image)

        # get gcmax hdcmax
        self.grid_cell_network.gc_iteration(self.visual_odometer.delta, v_temp)
        gc_max = self.grid_cell_network.get_gc_xyz()

        self.yaw_height_hdc_network.yaw_height_hdc_iteration(
            self.visual_odometer.delta, v_temp)
        hdc_max = self.yaw_height_hdc_network.get_current_yaw_height_value()

        self.current_grid_cell = gc_max
        self.current_hdc_cell = hdc_max

        self.experience_map.update(self.visual_odometer.delta[0],
                                   self.visual_odometer.delta[1],
                                   self.visual_odometer.delta[2], gc_max[0],
                                   gc_max[1], gc_max[2], hdc_max[0],
                                   hdc_max[1], v_temp)

        self.visualize_frame()

        # 在experience_map更新后保存坐标
        self.save_coordinates()

    def visualize_frame(self):
        """可视化当前帧的处理结果"""
        plt.figure(figsize=(15, 10))

        # 1. 显示原始图像
        plt.subplot(231)
        plt.imshow(self.current_image, cmap='gray')
        plt.title('原始图像')

        # 2. 显示特征点检测和匹配结果
        plt.subplot(232)

        # 增强图像对比度
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced_image = clahe.apply(self.current_image)

        # 在增强后的图像上检测特征点
        keypoints = self.visual_odometer.kp1

        # 创建可视化图像
        img_with_features = cv2.cvtColor(enhanced_image, cv2.COLOR_GRAY2BGR)

        if keypoints:
            # 创建颜色映射，根据特征点的响应值
            responses = np.array([kp.response for kp in keypoints])
            min_resp, max_resp = responses.min(), responses.max()

            for kp in keypoints:
                x, y = map(int, kp.pt)
                size = int(kp.size)

                # 根据响应值计算颜色（响应值越高，颜色越暖）
                response_normalized = (kp.response - min_resp) / (max_resp -
                                                                  min_resp)
                color = plt.cm.jet(response_normalized)[:3]
                color = tuple(int(c * 255) for c in color)

                # 绘制特征点圆圈
                cv2.circle(img_with_features, (x, y), max(1, size // 2), color,
                           1)

                # 绘制特征点方向
                if kp.angle != -1:
                    angle = np.deg2rad(kp.angle)
                    dx = int(np.cos(angle) * size)
                    dy = int(np.sin(angle) * size)
                    cv2.line(img_with_features, (x, y), (x + dx, y + dy),
                             color, 1)

                # 添加响应值标注（只为响应值较高的点添加）
                if response_normalized > 0.8:  # 只标注top 20%的点
                    cv2.putText(img_with_features, f'{kp.response:.1f}',
                                (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                                color, 1)

        # 添加运动估计信息
        motion_info = f"Trans: {self.visual_odometer.delta[0]:.3f}\n" \
                     f"Yaw: {self.visual_odometer.delta[1]:.3f}\n" \
                     f"Height: {self.visual_odometer.delta[2]:.3f}"

        # 在图像上添加运动信息
        y_offset = 20
        for line in motion_info.split('\n'):
            cv2.putText(img_with_features, line, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 20

        # 转换颜色空间以正确显示
        img_with_features = cv2.cvtColor(img_with_features, cv2.COLOR_BGR2RGB)
        plt.imshow(img_with_features)
        plt.title(f'特征点检测 (找到 {len(keypoints)} 个特征点)')

        # 添加颜色条以显示响应值范围
        if keypoints:
            plt.colorbar(plt.cm.ScalarMappable(cmap='jet'),
                         label='Response Strength')

        # 打印特征点统计信息
        print(f"\n特征点检测信息:")
        print(f"检测到的特征点数量: {len(keypoints)}")
        if keypoints:
            responses = [kp.response for kp in keypoints]
            print(f"响应值范围: {min(responses):.3f} - {max(responses):.3f}")
            print(f"平均响应值: {np.mean(responses):.3f}")
            print(f"中位数响应值: {np.median(responses):.3f}")

            # 打印前5个最强特征点的信息
            sorted_kps = sorted(keypoints,
                                key=lambda x: x.response,
                                reverse=True)
            print("\n前5个最强特征点:")
            for i, kp in enumerate(sorted_kps[:5]):
                print(f"特征点 {i+1}:")
                print(f"  位置: ({kp.pt[0]:.1f}, {kp.pt[1]:.1f})")
                print(f"  大小: {kp.size:.1f}")
                print(f"  方向: {kp.angle:.1f}度")
                print(f"  响应值: {kp.response:.3f}")
                print(f"  八度层: {kp.octave}")

        # 3. 显示网格单元活动
        plt.subplot(233)
        gc_data = self.grid_cell_network.get_gc_xyz()
        plt.scatter(gc_data[0], gc_data[1], c='r', marker='o')
        plt.title('网格单元活动')

        # 4. 显示HDC单元活动
        plt.subplot(234)
        hdc_data = self.yaw_height_hdc_network.get_current_yaw_height_value()
        plt.plot([0, np.cos(hdc_data[0])], [0, np.sin(hdc_data[0])], 'b-')
        plt.title('HDC方向')

        # 5. 显示经验地图
        plt.subplot(235)
        exp_map = self.experience_map
        if hasattr(exp_map, 'exps') and exp_map.exps:
            # 获取所有节点的位置
            positions = np.array([[exp.x_exp, exp.y_exp]
                                  for exp in exp_map.exps])

            # 绘制连接线（绿色）
            for i in range(len(positions) - 1):
                plt.plot([positions[i, 0], positions[i + 1, 0]],
                         [positions[i, 1], positions[i + 1, 1]],
                         'g-',
                         linewidth=1)

            # 绘制当前节点（红色星号）
            if exp_map.current_exp:
                plt.plot(exp_map.current_exp.x_exp,
                         exp_map.current_exp.y_exp,
                         'r*',
                         markersize=10)

        plt.grid(True)
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('经验地图')

        # 6. 3D轨迹可视化
        ax = plt.subplot(236, projection='3d')
        if hasattr(exp_map, 'exps') and exp_map.exps:
            # 获取所有节点的3D位置
            positions_3d = np.array([[exp.x_exp, exp.y_exp, exp.z_exp]
                                     for exp in exp_map.exps])

            # 绘制3D轨迹（蓝色线）
            ax.plot3D(positions_3d[:, 0],
                      positions_3d[:, 1],
                      positions_3d[:, 2],
                      'b-',
                      linewidth=1,
                      label='Path')

            # 绘制当前位置（红色星号）
            if exp_map.current_exp:
                ax.scatter([exp_map.current_exp.x_exp],
                           [exp_map.current_exp.y_exp],
                           [exp_map.current_exp.z_exp],
                           c='r',
                           marker='*',
                           s=100,
                           label='Current Position')

        ax.grid(True)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
        ax.set_title('3D轨迹')

        plt.tight_layout()
        # 保存图像
        save_path = os.path.join(self.visualization_dir, 'frames',
                                 f'frame_{self.time_step}.png')
        plt.savefig(save_path)
        plt.close()

        # 添加网络状态可视化
        self.visualize_network_state()

    def visualize_network_state(self):
        """可视化网络状态"""
        plt.figure(figsize=(15, 5))

        # 1. 网格单元网络状态
        plt.subplot(131)
        gc_matrix = self.grid_cell_network.GRIDCELLS
        # 如果是3D矩阵，使用高斯模糊来展示活动扩散
        if len(gc_matrix.shape) == 3:
            gc_matrix = np.max(gc_matrix, axis=2)
            # 应用高斯模糊使活动点更容易看到
            gc_matrix = cv2.GaussianBlur(gc_matrix, (7, 7), 1.5)

        plt.imshow(gc_matrix, cmap='hot', interpolation='nearest')
        plt.colorbar(label='Activity')
        # 添加网格线便于观察
        plt.grid(True, color='gray', linestyle=':', alpha=0.5)
        # 设置刻度
        plt.xticks(np.arange(0, gc_matrix.shape[1], 5))
        plt.yticks(np.arange(0, gc_matrix.shape[0], 5))
        plt.title('Grid Cell Network Activity')

        # 2. HDC网络状态
        plt.subplot(132)
        # 使用正确的属性名称 YAW_HEIGHT_HDC
        hdc_matrix = self.yaw_height_hdc_network.YAW_HEIGHT_HDC
        plt.imshow(hdc_matrix, cmap='hot', interpolation='nearest')
        plt.colorbar(label='Activity')
        plt.title('HDC Network Activity')

        # 3. 视觉模板匹配状态
        plt.subplot(133)
        if hasattr(self.view_templates, 'current_template'):
            vt_data = np.array(self.view_templates.current_template.template)
            # 直接绘制一维数据
            plt.plot(vt_data, 'r-', linewidth=1)
            plt.grid(True)
            plt.xlabel('Template Index')
            plt.ylabel('Activity')
            plt.title('Visual Template Activity')

        plt.tight_layout()
        save_path = os.path.join(self.visualization_dir, 'network_states',
                                 f'network_state_{self.time_step}.png')
        plt.savefig(save_path)
        plt.close()

    def save_coordinates(self):
        """保存经验地图和里程计地图的坐标"""
        # 保存经验地图坐标
        current_exp = self.experience_map.current_exp
        if current_exp:
            with open(self.exp_map_file, 'a') as f:
                f.write(
                    f"{current_exp.x_exp},{current_exp.y_exp},{current_exp.z_exp}\n"
                )

        # 保存里程计坐标
        with open(self.odo_map_file, 'a') as f:
            f.write(
                f"{self.visual_odometer.delta[0]},{self.visual_odometer.delta[1]},{self.visual_odometer.delta[2]}\n"
            )
