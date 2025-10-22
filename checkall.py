# check.py (CẬP NHẬT)
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # nếu bạn muốn tắt GPU, giữ nguyên nếu dùng CPU
from datetime import datetime
from PyQt5 import uic
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox, QScrollArea
from PyQt5.QtCore import QThread, pyqtSignal, pyqtSlot, QTimer, QDateTime, Qt
from PyQt5.QtGui import QImage, QPixmap, QPainter
import cv2, time, sys, os
import numpy as np
import random as rnd
import pyfirmata
import serial
import threading
# --- import YOLO loader (try ultralytics, fallback to OpenCV DNN) ---
YOLO = None


# user modules (giữ nguyên)
import capture as cap

# ========== CONFIG (chỉnh ở đây) ==========
MODEL_PATH_CAM1 = r"C:\Users\CSD\Desktop\New folder\best.pt"     # model cho camera trái
MODEL_PATH_CAM2 = r"C:\Users\CSD\Desktop\New folder\hing_trai_last.pt"   # model cho camera phải
COM_PORT = "COM3"
COM_BAUDRATE = 9600
TARGET_CLASSES_NG = [1]   # class NG (tùy vào model)
CONF_THRESH = 0.4
IOU_THRESH = 0.45
# ===========================================

# ===========================================

# --- Helper: YOLO wrapper ---
class YOLODetector:
    def __init__(self, model_path):
        self.model_path = model_path
        self.backend = 'ultralytics'
        self.net = None
        self.model = None
        self.cls_names = None
        os.environ["CUDA_VISIBLE_DEVICES"] = "" 
        # ép tắt GPU
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["TORCH_CUDA_ARCH_LIST"] = ""
        os.environ["TORCH_USE_CUDA_DSA"] = "0"

        # ✅ chỉ import ultralytics khi thực sự cần (tránh lỗi DLL lúc GUI load)
        if YOLO is None:
            try:
                from ultralytics import YOLO as yolo_import
                YOLO = yolo_import
            except Exception as e:
                print("Không thể import YOLO:", e)
                YOLO = None

        if YOLO is not None and model_path.endswith(".pt"):
            try:
                self.model = YOLO(model_path)
                self.backend = 'ultralytics'
                self.cls_names = getattr(self.model, 'names', None)
                print(f"[INFO] Loaded YOLO model via ultralytics (CPU): {model_path}")
            except Exception as e:
                print(f"[WARN] Load YOLO thất bại ({model_path}):", e)
                self._load_opencv_fallback(model_path)
        else:
            self._load_opencv_fallback(model_path)

    def detect(self, image):
        """
        Input: BGR image (numpy)
        Return: list of detection dicts: [{'class_id': int, 'conf': float, 'box':[x,y,w,h], 'name': str}]
        """
        results = []
        if self.backend == 'ultralytics':
            # ultralytics returns results list; run predict
            r = self.model.predict(source=image, imgsz=640, conf=CONF_THRESH, iou=IOU_THRESH, verbose=False)
            # r là list of Results; take first
            if len(r) > 0:
                res = r[0]
                boxes = res.boxes
                for b in boxes:
                    cls = int(b.cls.cpu().numpy()) if hasattr(b, 'cls') else int(b.cls)
                    conf = float(b.conf.cpu().numpy()) if hasattr(b, 'conf') else float(b.conf)
                    xyxy = b.xyxy.cpu().numpy().tolist()[0] if hasattr(b, 'xyxy') else None
                    if xyxy:
                        x1, y1, x2, y2 = xyxy
                        w = x2 - x1; h = y2 - y1
                        box = [int(x1), int(y1), int(w), int(h)]
                    else:
                        box = [0,0,0,0]
                    name = self.cls_names.get(cls, str(cls)) if self.cls_names else str(cls)
                    results.append({'class_id': cls, 'conf': conf, 'box': box, 'name': name})
        else:
            raise RuntimeError("No model loaded.")
        return results

# ========== Worker: IP Camera display ==========
class CaptureIpCameraFramesWorker(QThread):
    ImageUpdated = pyqtSignal(QImage)
    def __init__(self, url) -> None:
        super(CaptureIpCameraFramesWorker, self).__init__()
        self.url = url
        self.__thread_active = True
        self.fps = 0
        self.__thread_pause = False
    def run(self) -> None:
        capv = cv2.VideoCapture(self.url)
        self.fps = capv.get(cv2.CAP_PROP_FPS)
        if capv.isOpened():
            while self.__thread_active:
                if not self.__thread_pause:
                    ret, frame = capv.read()
                    if not ret:
                        time.sleep(0.05)
                        continue
                    height, width, channels = frame.shape
                    bytes_per_line = width * channels
                    cv_rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    qt_rgb_image = QImage(cv_rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
                    qt_rgb_image_scaled = qt_rgb_image.scaled(680, 480, Qt.KeepAspectRatio)
                    self.ImageUpdated.emit(qt_rgb_image_scaled)
        capv.release()
        self.quit()
    def stop(self) -> None:
        self.__thread_active = False
    def pause(self) -> None:
        self.__thread_pause = True
    def unpause(self) -> None:
        self.__thread_pause = False

# ========== Serial listener thread ==========
class SerialListener(QThread):
    signal_received = pyqtSignal(str)  # emit the raw line

    def __init__(self, port, baudrate=9600):
        super().__init__()
        self.port = port
        self.baudrate = baudrate
        self.running = True
        self.ser = None

    def run(self):
        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=1)
            print(f"Opened serial {self.port}")
        except Exception as e:
            print("Serial open failed:", e)
            return
        while self.running:
            try:
                line = self.ser.readline().decode(errors='ignore').strip()
                if line:
                    print("Serial recv:", line)
                    self.signal_received.emit(line)
            except Exception as e:
                print("Serial read error:", e)
                time.sleep(0.5)
        if self.ser and self.ser.is_open:
            self.ser.close()

    def stop(self):
        self.running = False
        self.wait()

# ========== MainWindow ==========
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = uic.loadUi("C:/Users/CSD/Desktop/checkhing/giaodien_final.ui", self)

        # Xác nhận thị trường
        try:
            self.btn_xacnhan.clicked.connect(self.on_confirm_market)
            self.btn_doitt.clicked.connect(self.on_change_market)
            self.btn_doicam.clicked.connect(self.on_change_camera_ports)
            self.btn_tet.clicked.connect(self.on_test)
            
        except Exception as e:
            print("UI element connect error:", e)

        # camera URLs (có thể là index int cho webcam hoặc rtsp/http url)
        self.url_1 = 0
        self.url_2 = 1
        global trangthai
        # market UI controls: giả sử bạn có radio buttons tên rb_hingden, rb_hingtrang
        try:
            self.rb_hingden.toggled.connect(lambda state: None)  # placeholder
        except Exception:
            pass

        # Display workers
        self.CaptureIpCameraFramesWorker_1 = CaptureIpCameraFramesWorker(self.url_1)
        self.CaptureIpCameraFramesWorker_1.ImageUpdated.connect(lambda image: self.ShowCamera1(image))
        self.CaptureIpCameraFramesWorker_2 = CaptureIpCameraFramesWorker(self.url_2)
        self.CaptureIpCameraFramesWorker_2.ImageUpdated.connect(lambda image: self.ShowCamera2(image))

       # self.CaptureIpCameraFramesWorker_1.start()
      #  self.CaptureIpCameraFramesWorker_2.start()

        # YOLO detector init
        try:
            self.detector_cam1 = YOLODetector(MODEL_PATH_CAM1)
            self.detector_cam2 = YOLODetector(MODEL_PATH_CAM2)
        except Exception as e:
            print("Detector init failed:", e)
          

        # Serial listener
        try:
            self.serial_listener = SerialListener(COM_PORT, COM_BAUDRATE)
            self.serial_listener.signal_received.connect(self.handle_serial_signal)
            self.serial_listener.start()
        except Exception as e:
            print("Serial listener init failed:", e)
            self.serial_listener = None

        # mach thread (arduino) - giữ nguyên logic nếu bạn cần
        self.machcontrol = mach()
        self.machcontrol.start()

    @pyqtSlot(QImage)
    def ShowCamera1(self, frame: QImage) -> None:
        try:
            self.lbl_camtrai.setPixmap(QPixmap.fromImage(frame))
        except Exception:
            pass

    @pyqtSlot(QImage)
    def ShowCamera2(self, frame: QImage) -> None:
        try:
            self.lbl_camphai.setPixmap(QPixmap.fromImage(frame))
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        # stop workers/threads
        try:
            if self.CaptureIpCameraFramesWorker_1.isRunning():
                self.CaptureIpCameraFramesWorker_1.stop()
            if self.CaptureIpCameraFramesWorker_2.isRunning():
                self.CaptureIpCameraFramesWorker_2.stop()
            if hasattr(self, 'serial_listener') and self.serial_listener:
                self.serial_listener.stop()
            if hasattr(self, 'machcontrol'):
                self.machcontrol.stop()
        except Exception:
            pass
        event.accept()

    # ---------- Market buttons ----------
    def on_confirm_market(self):
        """

        """
        try:
            # ví dụ: nếu bạn có 2 radio: rb_hingden và rb_hingtrang
            if hasattr(self, 'rb_hingden') and self.rb_hingden.isChecked():
                # ẩn rb_hingtrang
                if hasattr(self, 'rb_hingtrang'):
                    self.rb_hingtrang.setVisible(False)
                # cập nhật label hiển thị tên thị trường hiện tại
                if hasattr(self, 'thitruong'):
                    self.thitruong.setText("-Hing Đen")
            elif hasattr(self, 'rb_hingtrang') and self.rb_hingtrang.isChecked():
                if hasattr(self, 'rb_hingden'):
                    self.rb_hingden.setVisible(False)
                if hasattr(self, 'thitruong'):
                    self.thitruong.setText("- Hing Trắng")
            else:
                # nếu chưa có radio, bạn có thể hide container khác
                pass
        except Exception as e:
            print("on_confirm_market error:", e)

    def on_change_market(self):
        """
        Khi ấn 'Đổi thị trường' -> hiện lại tất cả các lựa chọn
        """
        try:
            if hasattr(self, 'rb_hingden'):
                self.rb_hingden.setVisible(True)
            if hasattr(self, 'rb_hingtrang'):
                self.rb_hingtrang.setVisible(True)
            if hasattr(self, 'thitruong'):
                self.thitruong.setText(" -")
        except Exception as e:
            print("on_change_market error:", e)

    # ---------- Camera port swap ----------
    def on_change_camera_ports(self):
        """
        Đổi cổng cam: hoán đổi url_1 và url_2 rồi restart display workers
        """
        try:
            # stop current workers
            self.CaptureIpCameraFramesWorker_1.stop()
            self.CaptureIpCameraFramesWorker_2.stop()
            # swap
            self.url_1, self.url_2 = self.url_2, self.url_1
            # restart workers with new urls
            self.CaptureIpCameraFramesWorker_1 = CaptureIpCameraFramesWorker(self.url_1)
            self.CaptureIpCameraFramesWorker_1.ImageUpdated.connect(lambda image: self.ShowCamera1(image))
            self.CaptureIpCameraFramesWorker_1.start()

            self.CaptureIpCameraFramesWorker_2 = CaptureIpCameraFramesWorker(self.url_2)
            self.CaptureIpCameraFramesWorker_2.ImageUpdated.connect(lambda image: self.ShowCamera2(image))
            self.CaptureIpCameraFramesWorker_2.start()

            print("Camera ports swapped:", self.url_1, self.url_2)
        except Exception as e:
            print("on_change_camera_ports error:", e)

    # ---------- Test button ----------
    def on_test(self):
        """
        Khi ấn Test: chụp ảnh hiện thị ảnh lên (sử dụng module cap của bạn)
        """
        try:
            threading.Thread(target=self.capture_and_detect_sequence, daemon=True).start()
            # chụp camera 1 và hiển thị
            anh1 = cap.chupanh()
            anh1.init(self.url_1, 1)
            f1 = anh1.run()
            # load hình và hiển thị vào lbl_camtrai
            if os.path.exists(f1):
                img = QImage(f1)
                pix = QPixmap.fromImage(img).scaled(self.lbl_camtrai.width(), self.lbl_camtrai.height(), Qt.KeepAspectRatio)
                self.lbl_camtrai.setPixmap(pix)

            # chụp camera 2 và hiển thị
            anh2 = cap.chupanh()
            anh2.init(self.url_2, 1)
            f2 = anh2.run()
            if os.path.exists(f2):
                img2 = QImage(f2)
                pix2 = QPixmap.fromImage(img2).scaled(self.lbl_camphai.width(), self.lbl_camphai.height(), Qt.KeepAspectRatio)
                self.lbl_camphai.setPixmap(pix2)

            print("Test capture done:", f1, f2)
        except Exception as e:
            print("on_test error:", e)

    # ---------- Serial handling ----------
    @pyqtSlot(str)
    def handle_serial_signal(self, line: str):
        """
        Khi nhận chuỗi từ cổng COM, nếu phù hợp với yêu cầu 'stat' thì thực hiện chụp 2 cam và detect.
        Bạn có thể điều chỉnh điều kiện: ví dụ line == 'STAT' hoặc 'TRIG'
        """
        try:
            if line.strip().upper() in ("STAT", "TRIG", "START"):
                threading.Thread(target=self.capture_and_detect_sequence, daemon=True).start()
        except Exception as e:
            print("handle_serial_signal error:", e)

    def capture_and_detect_sequence(self):
        try:
            # Capture cam1
            anh1 = cap.chupanh(); anh1.init(self.url_1, 1); f1 = anh1.run()
            # Capture cam2
            anh2 = cap.chupanh(); anh2.init(self.url_2, 1); f2 = anh2.run()

            img1 = cv2.imread(f1) if os.path.exists(f1) else None
            img2 = cv2.imread(f2) if os.path.exists(f2) else None

            detections = []
            is_ng = False

            if img1 is not None and self.detector_cam1 is not None:
                det1 = self.detector_cam1.detect(img1)
                detections.append(('cam1', det1))
                for d in det1:
                    if d['class_id'] in TARGET_CLASSES_NG and d['conf'] >= CONF_THRESH:
                        is_ng = True

            if img2 is not None and self.detector_cam2 is not None:
                det2 = self.detector_cam2.detect(img2)
                detections.append(('cam2', det2))
                for d in det2:
                    if d['class_id'] in TARGET_CLASSES_NG and d['conf'] >= CONF_THRESH:
                        is_ng = True

            trangthai = "NG" if is_ng else "OK"
            print("Detection:", trangthai)

            # Vẽ kết quả
            if img1 is not None:
                disp1 = self.draw_detections(img1, detections[0][1] if detections else [])
                cv2.imwrite(f1.replace('.jpg','_det.jpg'), disp1)
                self._show_image_on_label(f1.replace('.jpg','_det.jpg'), self.lbl_camtrai)

            if img2 is not None:
                disp2 = self.draw_detections(img2, detections[-1][1] if len(detections)>1 else [])
                cv2.imwrite(f2.replace('.jpg','_det.jpg'), disp2)
                self._show_image_on_label(f2.replace('.jpg','_det.jpg'), self.lbl_camphai)

        except Exception as e:
            print("capture_and_detect_sequence error:", e)


    def draw_detections(self, img, dets):
        """
        vẽ box + nhãn lên ảnh (BGR)
        dets: list of {'class_id','conf','box','name'}
        """
        out = img.copy()
        for d in dets:
            x, y, w, h = d.get('box', [0,0,0,0])
            label = f"{d.get('name')}:{d.get('conf'):.2f}"
            cv2.rectangle(out, (x,y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(out, label, (x, max(10,y-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        return out

    def _show_image_on_label(self, filepath, label_widget):
        try:
            if os.path.exists(filepath):
                img = QImage(filepath)
                pix = QPixmap.fromImage(img).scaled(label_widget.width(), label_widget.height(), Qt.KeepAspectRatio)
                # must call UI update in main thread via signal - but PyQt allows direct here because already in main thread?
                # We'll use Qt method to ensure thread-safety:
                def setpix():
                    label_widget.setPixmap(pix)
                QTimer.singleShot(0, setpix)
        except Exception as e:
            print("_show_image_on_label error:", e)


# ========== mach class (giữ nguyên phần cũ, có chỉnh nhẹ để stop) ==========
class mach(QThread):
    def __init__(self):
        super().__init__()
        self.ThreadActive = True

    def run(self):
        global trangthai
        trangthai = ""
        self.ThreadActive = True
        try:
            board = pyfirmata.Arduino('COM3')
            it = pyfirmata.util.Iterator(board)
            it.start()
            board.digital[10].mode = pyfirmata.INPUT
            while self.ThreadActive:
                if trangthai == "":
                    board.digital[3].write(1)
                    time.sleep(1)
                    board.digital[3].write(0)
                    time.sleep(1)
                if trangthai == 'OK':
                    board.digital[4].write(1)
                    time.sleep(3)
                    board.digital[4].write(0)
                    trangthai = ""
                elif trangthai == "NG":
                    board.digital[2].write(1)
                    time.sleep(0.33)
                    board.digital[2].write(0)
                    time.sleep(0.3)
        except Exception as e:
            print("mach thread error:", e)

    def stop(self):
        self.ThreadActive = False
        self.quit()

# ========== main ==========
if __name__ == "__main__":
    app = QApplication([])
    window = MainWindow()
    window.show()
    app.exec_()
