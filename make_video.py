import cv2
import os
import re


def natural_key(s):
    # 提取字符串中的数字用于自然排序
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split('(\d+)', s)
    ]


image_folder = r'D:\Python\NeuroSLAM\NeuroSLAM_python\visualization_results_m9\frames'
video_name = r'D:\Python\NeuroSLAM\NeuroSLAM_python\visual_video_result_m9_1.avi'

images = [
    img for img in os.listdir(image_folder)
    if img.endswith(('.png', '.jpg', '.jpeg'))
]
images.sort(key=natural_key)  # 用自然排序

frame = cv2.imread(os.path.join(image_folder, images[0]))
height, width, layers = frame.shape

fourcc = cv2.VideoWriter_fourcc(*'MJPG')
video = cv2.VideoWriter(video_name, fourcc, 15, (width, height))

for image in images:
    img_path = os.path.join(image_folder, image)
    frame = cv2.imread(img_path)
    video.write(frame)

video.release()
cv2.destroyAllWindows()

print(f"视频生成完成，保存为 {video_name}")
