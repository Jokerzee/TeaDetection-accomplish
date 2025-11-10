# -*- coding: utf-8 -*-
import time
import os
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from PyQt5.QtWidgets import (QApplication, QMainWindow, QFileDialog, QMessageBox,
                             QHeaderView, QTableWidgetItem, QAbstractItemView)
# 移除对QtWidgets的导入，因为它是模块名，不是类名
from PyQt5.QtCore import QTimer, Qt, QThread, pyqtSignal, QCoreApplication
from PyQt5.QtGui import QPixmap, QImage
from PIL import ImageFont
from ultralytics import YOLO

# 导入UI和配置
import sys

sys.path.append('UIProgram')
from UIProgram.UiMain import Ui_MainWindow  # 导入UI生成的类
import detect_tools as tools
import Config
from UIProgram.QssLoader import QSSLoader
from UIProgram.precess_bar import ProgressBar


# 主窗口类（合并重复定义，正确继承UI类）
class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self, parent=None):
        super(MainWindow, self).__init__(parent)
        self.setupUi(self)  # 初始化UI界面（关键：加载UI定义的控件）
        self.initMain()  # 初始化自定义功能
        self.signalconnect()  # 连接信号槽

    def signalconnect(self):
        # 原有功能控件连接
        self.PicBtn.clicked.connect(self.open_img)  # 打开图片按钮
        self.comboBox.activated.connect(self.combox_change)  # 目标选择下拉框
        self.VideoBtn.clicked.connect(self.vedio_show)  # 打开视频按钮
        self.CapBtn.clicked.connect(self.camera_show)  # 打开摄像头按钮
        self.SaveBtn.clicked.connect(self.save_detect_video)  # 保存按钮
        self.FilesBtn.clicked.connect(self.detact_batch_imgs)  # 批量检测按钮
        self.ExportBtn.clicked.connect(self.export_detection_results)  # 导出结果按钮

        # 模型分析相关控件连接
        self.ModelAnalysisBtn.clicked.connect(self.switch_to_analysis)  # 切换到分析标签页
        self.chartComboBox.currentIndexChanged.connect(self.update_analysis_chart)  # 切换图表

    def initMain(self):
        """初始化主窗口参数和控件状态"""
        self.show_width = 770
        self.show_height = 480

        self.org_path = None
        self.is_camera_open = False
        self.cap = None

        # 设备选择（GPU/CPU）
        self.device = 0 if torch.cuda.is_available() else 'cpu'

        # 加载检测模型
        self.model = YOLO(Config.model_path, task='detect')
        self.model(np.zeros((48, 48, 3)), device=self.device)  # 预先加载模型
        self.fontC = ImageFont.truetype("Font/platech.ttf", 25, 0)

        # 用于绘制不同颜色矩形框
        self.colors = tools.Colors()

        # 定时器初始化
        self.timer_camera = QTimer()
        self.timer_save_video = QTimer()

        # 表格初始化
        self.tableWidget.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.tableWidget.verticalHeader().setDefaultSectionSize(40)
        self.tableWidget.setColumnWidth(0, 80)
        self.tableWidget.setColumnWidth(1, 200)
        self.tableWidget.setColumnWidth(2, 150)
        self.tableWidget.setColumnWidth(3, 90)
        self.tableWidget.setColumnWidth(4, 230)
        self.tableWidget.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tableWidget.verticalHeader().setVisible(False)
        self.tableWidget.setAlternatingRowColors(True)

        # 初始化模型分析图表路径（用户提供的本地图片路径）
        self.chart_paths = {
            0: r"E:\BYD\TeaDetection\UIProgram\confusion_matrix.png",  # 混淆矩阵
            1: r"E:\BYD\TeaDetection\UIProgram\PR_curve.png",  # PR曲线
            2: r"E:\BYD\TeaDetection\UIProgram\zhuzhuangtu.jpg",  # 类别分布柱状图
            3: r"E:\BYD\TeaDetection\UIProgram\results.png"  # 精度召回率折线图
        }

    def switch_to_analysis(self):
        """切换到模型分析标签页并加载默认图表"""
        self.tabWidget.setCurrentIndex(1)  # 切换到索引1的"模型分析"标签页
        self.update_analysis_chart(0)  # 默认显示混淆矩阵

    def update_analysis_chart(self, index):
        """根据下拉框索引加载对应的本地图片"""
        # 获取当前选择的图表路径
        current_path = self.chart_paths.get(index, "")

        # 检查文件是否存在
        if not os.path.exists(current_path):
            self.chartLabel.setText(f"图片不存在：\n{current_path}")
            return

        # 加载图片并自适应显示
        pixmap = QPixmap(current_path)
        if pixmap.isNull():
            self.chartLabel.setText(f"无法加载图片：\n{current_path}")
            return

        # 缩放图片以适应标签页大小（保持比例）
        scaled_pixmap = pixmap.scaled(
            self.chartLabel.width(),
            self.chartLabel.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.chartLabel.setPixmap(scaled_pixmap)
        self.chartLabel.setText("")  # 清空文本提示

    def open_img(self):
        """打开单张图片并检测"""
        if self.cap:
            self.video_stop()
            self.is_camera_open = False
            self.CaplineEdit.setText('摄像头未开启')
            self.cap = None

        file_path, _ = QFileDialog.getOpenFileName(
            None, '打开图片', './', "Image files (*.jpg *.jpeg *.png *.bmp)"
        )
        if not file_path:
            return

        self.comboBox.setDisabled(False)
        self.org_path = file_path
        self.org_img = tools.img_cvread(self.org_path)

        # 模型推理
        t1 = time.time()
        self.results = self.model(self.org_path, conf=0.25, iou=0.7)[0]
        t2 = time.time()
        take_time_str = '{:.3f} s'.format(t2 - t1)
        self.time_lb.setText(take_time_str)

        # 解析检测结果
        location_list = self.results.boxes.xyxy.tolist()
        self.location_list = [list(map(int, e)) for e in location_list]
        cls_list = self.results.boxes.cls.tolist()
        self.cls_list = [int(i) for i in cls_list]
        self.conf_list = self.results.boxes.conf.tolist()
        self.conf_list = ['%.2f %%' % (each * 100) for each in self.conf_list]

        # 绘制检测结果并显示
        now_img = self.results.plot()
        self.draw_img = now_img
        self.img_width, self.img_height = self.get_resize_size(now_img)
        resize_cvimg = cv2.resize(now_img, (self.img_width, self.img_height))
        pix_img = tools.cvimg_to_qpiximg(resize_cvimg)
        self.label_show.setPixmap(pix_img)
        self.label_show.setAlignment(Qt.AlignCenter)
        self.PiclineEdit.setText(self.org_path)

        # 更新结果面板
        target_nums = len(self.cls_list)
        self.label_nums.setText(str(target_nums))

        # 填充下拉框
        choose_list = ['全部']
        target_names = [Config.names[id] + '_' + str(index) for index, id in enumerate(self.cls_list)]
        choose_list += target_names
        self.comboBox.clear()
        self.comboBox.addItems(choose_list)

        # 更新详情信息
        if target_nums >= 1:
            self.type_lb.setText(Config.CH_names[self.cls_list[0]])
            self.label_conf.setText(str(self.conf_list[0]))
            self.label_xmin.setText(str(self.location_list[0][0]))
            self.label_ymin.setText(str(self.location_list[0][1]))
            self.label_xmax.setText(str(self.location_list[0][2]))
            self.label_ymax.setText(str(self.location_list[0][3]))
        else:
            self.clear_detail_info()

        # 更新表格
        self.tableWidget.setRowCount(0)
        self.tableWidget.clearContents()
        self.tabel_info_show(self.location_list, self.cls_list, self.conf_list, path=self.org_path)

    def detact_batch_imgs(self):
        """批量检测文件夹中的图片"""
        if self.cap:
            self.video_stop()
            self.is_camera_open = False
            self.CaplineEdit.setText('摄像头未开启')
            self.cap = None

        directory = QFileDialog.getExistingDirectory(self, "选取文件夹", "./")
        if not directory:
            return
        self.org_path = directory

        # 支持的图片格式
        img_suffix = ['jpg', 'png', 'jpeg', 'bmp']
        for file_name in os.listdir(directory):
            full_path = os.path.join(directory, file_name)
            if os.path.isfile(full_path) and file_name.split('.')[-1].lower() in img_suffix:
                # 检测单张图片
                self.org_img = tools.img_cvread(full_path)
                t1 = time.time()
                results = self.model(full_path, conf=0.25, iou=0.7)[0]
                t2 = time.time()
                take_time_str = '{:.3f} s'.format(t2 - t1)
                self.time_lb.setText(take_time_str)

                # 解析结果
                location_list = results.boxes.xyxy.tolist()
                self.location_list = [list(map(int, e)) for e in location_list]
                cls_list = results.boxes.cls.tolist()
                self.cls_list = [int(i) for i in cls_list]
                self.conf_list = results.boxes.conf.tolist()
                self.conf_list = ['%.2f %%' % (each * 100) for each in self.conf_list]

                # 显示检测结果
                now_img = results.plot()
                self.draw_img = now_img
                self.img_width, self.img_height = self.get_resize_size(now_img)
                resize_cvimg = cv2.resize(now_img, (self.img_width, self.img_height))
                pix_img = tools.cvimg_to_qpiximg(resize_cvimg)
                self.label_show.setPixmap(pix_img)
                self.label_show.setAlignment(Qt.AlignCenter)
                self.PiclineEdit.setText(full_path)

                # 更新面板信息
                target_nums = len(self.cls_list)
                self.label_nums.setText(str(target_nums))
                choose_list = ['全部'] + [Config.names[id] + '_' + str(index) for index, id in enumerate(self.cls_list)]
                self.comboBox.clear()
                self.comboBox.addItems(choose_list)

                # 更新详情
                if target_nums >= 1:
                    self.type_lb.setText(Config.CH_names[self.cls_list[0]])
                    self.label_conf.setText(str(self.conf_list[0]))
                    self.label_xmin.setText(str(self.location_list[0][0]))
                    self.label_ymin.setText(str(self.location_list[0][1]))
                    self.label_xmax.setText(str(self.location_list[0][2]))
                    self.label_ymax.setText(str(self.location_list[0][3]))
                else:
                    self.clear_detail_info()

                # 更新表格
                self.tabel_info_show(self.location_list, self.cls_list, self.conf_list, path=full_path)
                self.tableWidget.scrollToBottom()
                QApplication.processEvents()  # 刷新界面

    def combox_change(self):
        """下拉框选择切换显示的目标"""
        com_text = self.comboBox.currentText()
        if com_text == '全部':
            cur_box = self.location_list
            cur_img = self.results.plot()
            if self.cls_list:
                self.type_lb.setText(Config.CH_names[self.cls_list[0]])
                self.label_conf.setText(str(self.conf_list[0]))
        else:
            index = int(com_text.split('_')[-1])
            cur_box = [self.location_list[index]]
            cur_img = self.results[index].plot()
            self.type_lb.setText(Config.CH_names[self.cls_list[index]])
            self.label_conf.setText(str(self.conf_list[index]))

        # 更新坐标显示
        self.label_xmin.setText(str(cur_box[0][0]))
        self.label_ymin.setText(str(cur_box[0][1]))
        self.label_xmax.setText(str(cur_box[0][2]))
        self.label_ymax.setText(str(cur_box[0][3]))

        # 显示选中目标的图片
        resize_cvimg = cv2.resize(cur_img, (self.img_width, self.img_height))
        pix_img = tools.cvimg_to_qpiximg(resize_cvimg)
        self.label_show.setPixmap(pix_img)
        self.label_show.setAlignment(Qt.AlignCenter)

    def vedio_show(self):
        """打开视频文件并检测"""
        if self.is_camera_open:
            self.is_camera_open = False
            self.CaplineEdit.setText('摄像头未开启')

        video_path, _ = QFileDialog.getOpenFileName(
            None, '打开视频', './', "Video files (*.avi *.mp4 *.wmv *.mkv)"
        )
        if not video_path:
            return
        self.org_path = video_path
        self.VideolineEdit.setText(video_path)
        self.cap = cv2.VideoCapture(video_path)
        self.video_start()
        self.comboBox.setDisabled(True)

    def camera_show(self):
        """打开/关闭摄像头"""
        self.is_camera_open = not self.is_camera_open
        if self.is_camera_open:
            self.CaplineEdit.setText('摄像头开启')
            self.cap = cv2.VideoCapture(0)
            self.video_start()
            self.comboBox.setDisabled(True)
        else:
            self.CaplineEdit.setText('摄像头未开启')
            self.label_show.clear()
            if self.cap:
                self.cap.release()
            self.label_show.setText("")

    def video_start(self):
        """启动视频播放定时器"""
        self.tableWidget.setRowCount(0)
        self.tableWidget.clearContents()
        self.comboBox.clear()
        self.timer_camera.start(1)
        self.timer_camera.timeout.connect(self.open_frame)

    def video_stop(self):
        """停止视频播放"""
        if self.cap:
            self.cap.release()
        self.timer_camera.stop()

    def open_frame(self):
        """读取视频帧并检测"""
        ret, now_img = self.cap.read()
        if not ret:
            self.video_stop()
            return

        # 模型检测
        t1 = time.time()
        results = self.model(now_img, conf=0.25, iou=0.7)[0]
        t2 = time.time()
        self.time_lb.setText(f'{t2 - t1:.3f} s')

        # 解析结果
        location_list = results.boxes.xyxy.tolist()
        self.location_list = [list(map(int, e)) for e in location_list]
        cls_list = results.boxes.cls.tolist()
        self.cls_list = [int(i) for i in cls_list]
        self.conf_list = ['%.2f %%' % (each * 100) for each in results.boxes.conf.tolist()]

        # 显示检测结果
        now_img = results.plot()
        self.img_width, self.img_height = self.get_resize_size(now_img)
        resize_cvimg = cv2.resize(now_img, (self.img_width, self.img_height))
        pix_img = tools.cvimg_to_qpiximg(resize_cvimg)
        self.label_show.setPixmap(pix_img)
        self.label_show.setAlignment(Qt.AlignCenter)

        # 更新面板信息
        target_nums = len(self.cls_list)
        self.label_nums.setText(str(target_nums))
        self.comboBox.clear()
        self.comboBox.addItems(['全部'] + [Config.names[id] + '_' + str(i) for i, id in enumerate(self.cls_list)])

        # 更新详情
        if target_nums >= 1:
            self.type_lb.setText(Config.CH_names[self.cls_list[0]])
            self.label_conf.setText(self.conf_list[0])
            self.label_xmin.setText(str(self.location_list[0][0]))
            self.label_ymin.setText(str(self.location_list[0][1]))
            self.label_xmax.setText(str(self.location_list[0][2]))
            self.label_ymax.setText(str(self.location_list[0][3]))
        else:
            self.clear_detail_info()

        # 更新表格
        self.tabel_info_show(self.location_list, self.cls_list, self.conf_list, path=self.org_path)

    def tabel_info_show(self, locations, clses, confs, path=None):
        """在表格中显示检测结果"""
        for location, cls, conf in zip(locations, clses, confs):
            row_count = self.tableWidget.rowCount()
            self.tableWidget.insertRow(row_count)
            # 序号
            item_id = QTableWidgetItem(str(row_count + 1))
            item_id.setTextAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
            # 文件路径
            item_path = QTableWidgetItem(str(path))
            # 类别
            item_cls = QTableWidgetItem(Config.CH_names[cls])
            item_cls.setTextAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
            # 置信度
            item_conf = QTableWidgetItem(conf)
            item_conf.setTextAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
            # 坐标
            item_location = QTableWidgetItem(f"{location[0]},{location[1]},{location[2]},{location[3]}")

            # 添加到表格
            self.tableWidget.setItem(row_count, 0, item_id)
            self.tableWidget.setItem(row_count, 1, item_path)
            self.tableWidget.setItem(row_count, 2, item_cls)
            self.tableWidget.setItem(row_count, 3, item_conf)
            self.tableWidget.setItem(row_count, 4, item_location)
        self.tableWidget.scrollToBottom()

    def get_resize_size(self, img):
        """计算图片缩放后的尺寸（保持比例）"""
        img_height, img_width = img.shape[:2]
        ratio = img_width / img_height
        if ratio >= self.show_width / self.show_height:
            new_width = self.show_width
            new_height = int(new_width / ratio)
        else:
            new_height = self.show_height
            new_width = int(new_height * ratio)
        return new_width, new_height

    def clear_detail_info(self):
        """清空详情面板信息"""
        self.type_lb.setText('')
        self.label_conf.setText('')
        self.label_xmin.setText('')
        self.label_ymin.setText('')
        self.label_xmax.setText('')
        self.label_ymax.setText('')

    def save_detect_video(self):
        """保存检测结果（图片/视频）"""
        if self.cap is None and not self.org_path:
            QMessageBox.about(self, '提示', '请先打开图片或视频！')
            return

        if self.is_camera_open:
            QMessageBox.about(self, '提示', '摄像头视频无法保存！')
            return

        # 保存图片
        if os.path.isfile(self.org_path):
            if hasattr(self, 'draw_img'):
                name, ext = os.path.splitext(os.path.basename(self.org_path))
                save_path = os.path.join(Config.save_path, f"{name}_detect{ext}")
                cv2.imwrite(save_path, self.draw_img)
                QMessageBox.about(self, '提示', f'图片保存成功：\n{save_path}')
            else:
                QMessageBox.about(self, '提示', '无检测结果可保存！')
        # 保存视频
        elif self.cap:
            res = QMessageBox.information(
                self, '提示', '保存视频可能需要较长时间，是否继续？',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
            )
            if res == QMessageBox.Yes:
                self.video_stop()
                self.save_thread = SaveVideoThread(
                    self.org_path, self.model, self.comboBox.currentText(), 0.25, 0.7
                )
                self.save_thread.update_signal.connect(self.update_progress)
                self.save_thread.start()

    def export_detection_results(self):
        """导出表格中的检测结果到CSV"""
        if self.tableWidget.rowCount() == 0:
            QMessageBox.about(self, '提示', '无检测结果可导出！')
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self, "导出结果", "./results.csv", "CSV文件 (*.csv)"
        )
        if not save_path:
            return

        try:
            with open(save_path, 'w', encoding='utf-8-sig') as f:
                f.write('序号,文件路径,类别,置信度,坐标(xmin,ymin,xmax,ymax)\n')
                for row in range(self.tableWidget.rowCount()):
                    line = []
                    for col in range(5):
                        item = self.tableWidget.item(row, col)
                        line.append(item.text() if item else '')
                    f.write(','.join(line) + '\n')
            QMessageBox.about(self, '提示', f'导出成功：\n{save_path}')
        except Exception as e:
            QMessageBox.about(self, '错误', f'导出失败：\n{str(e)}')

    def update_progress(self, current, total):
        """更新进度条"""
        if current == 1:
            self.progress_bar = ProgressBar(self)
            self.progress_bar.show()
        if current >= total:
            self.progress_bar.close()
            QMessageBox.about(self, '提示', f'视频保存成功：\n{Config.save_path}')
            return
        if not self.progress_bar.isVisible():
            self.save_thread.stop()
            return
        self.progress_bar.setValue(current, total, int(current / total * 100))
        QApplication.processEvents()

    def switch_to_analysis(self):
        """切换到模型分析标签页"""
        self.tabWidget.setCurrentIndex(1)


class SaveVideoThread(QThread):
    """保存视频的后台线程（避免界面卡顿）"""
    update_signal = pyqtSignal(int, int)

    def __init__(self, path, model, comb_text, conf, iou):
        super().__init__()
        self.path = path
        self.model = model
        self.comb_text = comb_text
        self.conf = conf
        self.iou = iou
        self.running = True

    def run(self):
        cap = cv2.VideoCapture(self.path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

        # 输出视频设置
        name = os.path.splitext(os.path.basename(self.path))[0]
        save_path = os.path.join(Config.save_path, f"{name}_detect.avi")
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(save_path, fourcc, fps, size)

        current_frame = 0
        while cap.isOpened() and self.running:
            ret, frame = cap.read()
            if not ret:
                break
            current_frame += 1
            results = self.model(frame, conf=self.conf, iou=self.iou)[0]
            out.write(results.plot())
            self.update_signal.emit(current_frame, total_frames)

        cap.release()
        out.release()

    def stop(self):
        self.running = False


if __name__ == "__main__":
    # 解决高DPI显示问题
    QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    # 解决中文显示问题
    plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
    plt.rcParams["axes.unicode_minus"] = False  # 负号显示

    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())