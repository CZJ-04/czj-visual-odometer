import cv2
import grid_cells_network_change
import yaw_height_hdc_network_change
import multilayered_experience_map_change
import visual_odometry_change
import visual_template_change1

from functools import partial


class neuroSLAM(object):

    def __init__(self, image_source_list):
        self.image_source_list = image_source_list

        gc_shape = [36, 36, 36]
        hdc_shape = [36, 36]

        self.view_templates = self.initialize_view_templates(
            gc_shape, hdc_shape)
        self.visual_odometer = self.initialize_odo()
        self.grid_cell_network = self.initialize_grid_cell_network()
        self.yaw_height_hdc_network = self.initialize_hdc_cell_network()
        self.experience_map = self.initialize_experience_map()

        self.time_step = 0

    # 创建可视化模板集合并使用第一个图像初始化它。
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

    # 初始化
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
        #循环处理不同模板比较
        c = self.time_step
        self.time_step += 1
        #!change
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
