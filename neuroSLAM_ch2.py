#！使用像素强度处理对于我们使用visual odometry 处理

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

import grid_cells_network_change
import yaw_height_hdc_network_change
import multilayered_experience_map_change
import  visual_odometry_change
import visual_template_change1

from functools import partial


class neuroSLAM(object):

    def __init__(self, image_source_list):
        self.image_source_list = image_source_list
        self.time_step = 0

        # 可视化目录初始化
        self.visualization_dir = "visualization_results_m5"
        if not os.path.exists(self.visualization_dir):
            os.makedirs(self.visualization_dir)
        os.makedirs(os.path.join(self.visualization_dir, 'frames'),
                    exist_ok=True)

        gc_shape = [36, 36, 36]
        hdc_shape = [36, 36]

        self.view_templates = self.initialize_view_templates(
            gc_shape, hdc_shape)
        self.visual_odometer = self.initialize_odo()
        self.grid_cell_network = self.initialize_grid_cell_network()
        self.yaw_height_hdc_network = self.initialize_hdc_cell_network()
        self.experience_map = self.initialize_experience_map()

    def initialize_view_templates(self, gc_shape, hdc_shape):
        im = cv2.imread(self.image_source_list[0], cv2.IMREAD_GRAYSCALE)
        height, width = im.shape

        simple_template = partial(
            visual_template_change1.IntensityProfileTemplate,
            VT_IMG_CROP_Y_RANGE=slice(0, height),
            VT_IMG_CROP_X_RANGE=slice(0, width))

        templates = visual_template_change1.ViewTemplateCollection(
            simple_template, global_decay=0.1, match_threshold=0.22)

        templates.current_template = templates.match(im, gc_shape[0] / 2.0,
                                                     gc_shape[1] / 2.0,
                                                     gc_shape[2] / 2.0,
                                                     hdc_shape[0] / 2.0,
                                                     hdc_shape[1] / 2.0)
        return templates

    def initialize_odo(self):
        im0 = cv2.imread(self.image_source_list[0], cv2.IMREAD_GRAYSCALE)
        height, width = im0.shape
        vod = visual_odometry_change.VisualOdometry(
            img_shape=(height, width),
            ODO_IMG_YAW_ROT_Y_RANGE=slice(0, height),
            ODO_IMG_YAW_ROT_X_RANGE=slice(0, width),
            ODO_IMG_HEIGHT_V_Y_RANGE=slice(0, height),
            ODO_IMG_HEIGHT_V_X_RANGE=slice(0, width))
        vod.update(im0)
        return vod

    def initialize_grid_cell_network(self):
        gc_net = grid_cells_network_change.GridCellsNetwork()
        v_temp = self.view_templates[0]
        gc_net.gc_iteration(self.visual_odometer.delta, v_temp)
        return gc_net

    def initialize_hdc_cell_network(self):
        hdc_net = yaw_height_hdc_network_change.yawHeightHdcNetwork()
        v_temp = self.view_templates[0]
        hdc_net.yaw_height_hdc_iteration(self.visual_odometer.delta, v_temp)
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

        v_temp = self.view_templates.match(self.current_image, gc_max[0],
                                           gc_max[1], gc_max[2], hdc_max[0],
                                           hdc_max[1])
        self.current_odo = self.visual_odometer.update(self.current_image)

        self.grid_cell_network.gc_iteration(self.visual_odometer.delta, v_temp)
        gc_max = self.grid_cell_network.get_gc_xyz()

        self.yaw_height_hdc_network.yaw_height_hdc_iteration(
            self.visual_odometry.delta, v_temp)
        hdc_max = self.yaw_height_hdc_network.get_current_yaw_height_value()

        self.current_grid_cell = gc_max
        self.current_hdc_cell = hdc_max

        self.experience_map.update(self.visual_odometer.delta[0],
                                   self.visual_odometer.delta[1],
                                   self.visual_odometer.delta[2], gc_max[0],
                                   gc_max[1], gc_max[2], hdc_max[0],
                                   hdc_max[1], v_temp)

        self.visualize_frame()

    def visualize_frame(self):
        plt.figure(figsize=(15, 10))
        # 1. 原始图像
        plt.subplot(231)
        plt.imshow(self.current_image, cmap='gray')
        plt.title('原始图像')

        # 2. 特征点检测（已去除）
        # plt.subplot(232)
        # clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        # enhanced_image = clahe.apply(self.current_image)
        # keypoints = self.visual_odometer.kp1
        # img_with_features = cv2.cvtColor(enhanced_image, cv2.COLOR_GRAY2BGR)
        # if keypoints:
        #     responses = np.array([kp.response for kp in keypoints])
        #     min_resp, max_resp = responses.min(), responses.max()
        #     for kp in keypoints:
        #         x, y = map(int, kp.pt)
        #         size = int(kp.size)
        #         response_normalized = (kp.response - min_resp) / (max_resp - min_resp)
        #         color = plt.cm.jet(response_normalized)[:3]
        #         color = tuple(int(c * 255) for c in color)
        #         cv2.circle(img_with_features, (x, y), max(1, size // 2), color, 1)
        # img_with_features = cv2.cvtColor(img_with_features, cv2.COLOR_BGR2RGB)
        # plt.imshow(img_with_features)
        # plt.title(f'特征点检测 (找到 {len(keypoints)} 个特征点)')

        # 3. 网格单元活动
        plt.subplot(233)
        gc_data = self.grid_cell_network.get_gc_xyz()
        plt.scatter(gc_data[0], gc_data[1], c='r', marker='o')
        plt.title('网格单元活动')

        # 4. HDC方向
        plt.subplot(234)
        hdc_data = self.yaw_height_hdc_network.get_current_yaw_height_value()
        plt.plot([0, np.cos(hdc_data[0])], [0, np.sin(hdc_data[0])], 'b-')
        plt.title('HDC方向')

        # 5. 经验地图
        plt.subplot(235)
        exp_map = self.experience_map
        if hasattr(exp_map, 'exps') and exp_map.exps:
            positions = np.array([[exp.x_exp, exp.y_exp]
                                  for exp in exp_map.exps])
            for i in range(len(positions) - 1):
                plt.plot([positions[i, 0], positions[i + 1, 0]],
                         [positions[i, 1], positions[i + 1, 1]],
                         'g-',
                         linewidth=1)
            if exp_map.current_exp:
                plt.plot(exp_map.current_exp.x_exp,
                         exp_map.current_exp.y_exp,
                         'r*',
                         markersize=10)
        plt.grid(True)
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('经验地图')

        # 6. 3D轨迹
        ax = plt.subplot(236, projection='3d')
        if hasattr(exp_map, 'exps') and exp_map.exps:
            positions_3d = np.array([[exp.x_exp, exp.y_exp, exp.z_exp]
                                     for exp in exp_map.exps])
            ax.plot3D(positions_3d[:, 0],
                      positions_3d[:, 1],
                      positions_3d[:, 2],
                      'b-',
                      linewidth=1,
                      label='Path')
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
        save_path = os.path.join(self.visualization_dir, 'frames',
                                 f'frame_{self.time_step}.png')
        plt.savefig(save_path)
        plt.close()
