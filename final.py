import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # ép YOLO chạy CPU

import cv2
import json
import time
import datetime
import threading
import serial
import pyfirmata
import serial.tools.list_ports
from ultralytics import YOLO
from tkinter import *
from tkinter import ttk, scrolledtext, filedialog
from PIL import Image, ImageTk

# =================== CONFIG ===================
MODEL_FOLDER = "models"
CONFIG_FILE = "config.json"
LOG_FOLDER = "logs"
TEMPLATE_FOLDER = "templates"
CONF_THRESH_DEFAULT = 0.5
# ==============================================

os.makedirs(MODEL_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)
os.makedirs(TEMPLATE_FOLDER, exist_ok=True)

# =================== UTILS ===================
def list_models():
    return [f for f in os.listdir(MODEL_FOLDER) if f.endswith(".pt")]

def list_com_ports():
    return [p.device for p in serial.tools.list_ports.comports()]

def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_config(data):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

# =====================================================
# CLASS: AppMain (Main window + Dashboard)
# =====================================================
class AppMain:
    def __init__(self, root):
        self.root = root
        self.root.title("Camera Check System")
        self.root.geometry("1200x900")
        self.root.configure(bg="#202020")
        self.auto_detect = False        # bật detect realtime
        self.detect_interval = 10       # detect mỗi 5 frame để tiết kiệm CPU
        self.frame_count = 0

        # --- Load config ---
        self.cfg = load_config()
        self.cam1_index = self.cfg.get("cam1_index", 0)
        self.cam2_index = self.cfg.get("cam2_index", 1)
        self.model_cam1_name = self.cfg.get("model_cam1", "hing_phai.pt")
        self.model_cam2_name = self.cfg.get("model_cam2", "hing_trai_last.pt")
        self.com_port_name = self.cfg.get("com_port", "")
        self.arduino_port = self.cfg.get("arduino_port", "COM3")
        self.pin_ok = self.cfg.get("pin_ok", 4)
        self.pin_ng = self.cfg.get("pin_ng", 2)
        self.auto_reconnect = self.cfg.get("auto_reconnect", True)
        self.conf_thresh = self.cfg.get("conf_thresh", CONF_THRESH_DEFAULT)

        # --- Init main containers ---
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=BOTH, expand=True)

        # --- Initialize Dashboard tab ---
        self.tab_dashboard = Frame(self.notebook, bg="#202020")
        self.notebook.add(self.tab_dashboard, text="🟢 Dashboard")

        # Placeholder tabs (will be replaced in Part 2)
        self.tab_config = Frame(self.notebook, bg="#202020")
        self.notebook.add(self.tab_config, text="⚙️ Config")

        self.tab_templates = Frame(self.notebook, bg="#202020")
        self.notebook.add(self.tab_templates, text="🖼️ Hình Ảnh")
        
        # --- Initialize UI elements first ---
        self.create_dashboard_ui()
        self.build_config_tab()
        self.build_template_tab()

        # --- Initialize YOLO models ---
        self.model_cam1 = self.load_yolo_model(self.model_cam1_name)
        self.model_cam2 = self.load_yolo_model(self.model_cam2_name)

        # --- Initialize camera ---
        self.cam1 = cv2.VideoCapture(self.cam1_index)
        self.cam2 = cv2.VideoCapture(self.cam2_index)


        # --- Initialize hardware ---
        self.serial_port = None
        self.serial_connected = False
        self.running = True
        self.trangthai = ""
        self.connect_arduino()

        # --- Auto connect COM if saved ---
        if self.com_port_name:
            self.log(f"🔁 Tự kết nối {self.com_port_name} ...")
            self.connect_com(auto=True)

        # --- Start camera update thread ---
        self.update_camera_frames()

    # =====================================================
    # UI - Dashboard
    # =====================================================
    def create_dashboard_ui(self):

        top = Frame(self.tab_dashboard, bg="#303030")
        top.pack(fill=X, pady=10)

        # --- Combobox chọn thị trường ---
        Label(top, text="Chọn thị trường:", bg="#303030", fg="white").pack(side=LEFT, padx=10)
        self.market_options = ["Hing đen", "Hing trắng"]
        
        self.cmb_market = ttk.Combobox(top, values=self.market_options, state="readonly", width=20)
        self.cmb_market.set("Chọn thị trường")
        self.cmb_market.pack(side=LEFT, padx=10)

        # --- Nút điều khiển ---
        ttk.Button(top, text="Xác nhận thị trường", command=self.confirm_market).pack(side=LEFT, padx=10)
        ttk.Button(top, text="Đổi thị trường", command=self.reset_market).pack(side=LEFT, padx=10)
        ttk.Button(top, text="Đổi cổng cam", command=self.swap_cameras).pack(side=LEFT, padx=10)
        ttk.Button(top, text="Test", command=self.test_capture).pack(side=LEFT, padx=10)
        self.btn_auto = ttk.Button(top, text="Bật Auto Detect", command=self.toggle_auto_detect)
        self.btn_auto.pack(side=LEFT, padx=5)

        self.market_label = Label(top, text="Thị trường: -", fg="white", bg="#303030", font=("Segoe UI", 13))
        self.market_label.pack(side=LEFT, padx=20)

        

        # --- COM status ---
        self.com_status = Label(top, text="COM: Chưa kết nối", fg="orange", bg="#303030", font=("Segoe UI", 11))
        self.com_status.pack(side=RIGHT, padx=10)

        # --- Camera area ---
        cam_frame = Frame(self.tab_dashboard, bg="#202020")
        cam_frame.pack(fill=BOTH, expand=True, pady=5)

        # --- Cột trái (Cam 1) ---
        left_frame = Frame(cam_frame, bg="#202020")
        left_frame.pack(side=LEFT, expand=True, padx=20, pady=10)

        Label(left_frame,  fg="white", bg="#202020", font=("Segoe UI", 13, "bold")).pack(pady=5)
        self.lbl_cam1 = Label(left_frame, bg="black", width=480, height=300)
        self.lbl_cam1.pack()

        # --- Cột phải (Cam 2) ---
        right_frame = Frame(cam_frame, bg="#202020")
        right_frame.pack(side=RIGHT, expand=True, padx=20, pady=10)

        Label(right_frame, fg="white", bg="#202020", font=("Segoe UI", 13, "bold")).pack(pady=5)
        self.lbl_cam2 = Label(right_frame, bg="black", width=480, height=300)
        self.lbl_cam2.pack()


        self.label_cam1 = Label(left_frame, text="Cam Trái", fg="white", bg="#202020", font=("Segoe UI", 33, "bold"))
        self.label_cam1.pack(pady=5)

        self.label_cam2 = Label(right_frame, text="Cam Phải", fg="white", bg="#202020", font=("Segoe UI", 33, "bold"))
        self.label_cam2.pack(pady=5)

        # ảnh nho
        self.frameGiua= Frame(self.tab_dashboard,bg="gray")
        self.frameGiua.pack(pady=0,padx=0)
        self.frameTrai= Frame(self.frameGiua)
        self.frameTrai.pack(side=LEFT)
        self.framePhai= Frame(self.frameGiua)
        self.framePhai.pack(side=RIGHT)

        self.frameTraiTren= Frame(self.frameTrai,highlightbackground='black', highlightthickness=1)
        self.frameTraiTren.pack(padx=5)
        self.framePhaiTren= Frame(self.framePhai,highlightbackground='black', highlightthickness=1)
        self.framePhaiTren.pack(padx=5)

        self.anhcrop_trai = Canvas(self.frameTraiTren, width=150, height=150, bg="#101010", highlightbackground='#00FF99', highlightthickness=2)
        self.anhcrop_trai.grid(row=0, column=0, padx=10, pady=10)

        self.anhcrop_phai = Canvas(self.framePhaiTren, width=150, height=150, bg="#101010", highlightbackground='#00FF99', highlightthickness=2)
        self.anhcrop_phai.grid(row=0, column=0, padx=10, pady=10)


        # --- Kết ---
        self.result_label = Label(
            self.tab_dashboard,
            text="Kết quả: -",
            fg="yellow",
            bg="#202020",
            font=("Segoe UI", 56, "bold")
        )
        self.result_label.pack(pady=15)

        # --- Console log ---
        Label(self.tab_dashboard, text="📜 Console log:", fg="white", bg="#202020", font=("Segoe UI", 11)).pack(anchor=W, padx=15)
        self.console = scrolledtext.ScrolledText(self.tab_dashboard, height=10, bg="#101010", fg="#00FF66",
                                                 insertbackground="white", font=("Consolas", 10))
        self.console.pack(fill=BOTH, padx=15, pady=5)

    # =====================================================
    # Utility
    # =====================================================
    def log(self, text):
        t = datetime.datetime.now().strftime("%H:%M:%S")
        msg = f"[{t}] {text}\n"
        self.console.insert(END, msg)
        self.console.yview(END)
        print(text)

    def load_yolo_model(self, name):
        path = os.path.join(MODEL_FOLDER, name)
        if not os.path.exists(path):
            self.log(f"⚠️ Không tìm thấy model: {path}")
            return None
        self.log(f"📦 Load YOLO model: {path}")
        return YOLO(path)

    def connect_arduino(self):
        try:
            self.board = pyfirmata.Arduino(self.arduino_port)
            self.log(f"✅ Arduino connected at {self.arduino_port}")
        except Exception as e:
            self.board = None
            self.log(f"⚠️ Không kết nối Arduino: {e}")
    def toggle_auto_detect(self):
        self.auto_detect = not self.auto_detect
        if self.auto_detect:
            self.btn_auto.config(text="Bật Auto Detect")
            self.log("🟢 Auto detect ON")
        else:
            self.btn_auto.config(text="Tắt Auto Detect")
            self.log("⚫ Auto detect OFF")

    # =====================================================
    # COM Control
    # =====================================================
    def connect_com(self, auto=False):
        port = self.com_port_name
        if not port:
            self.log("⚠️ Chưa cấu hình COM.")
            return
        try:
            self.serial_port = serial.Serial(port, 115200, timeout=1)
            self.serial_connected = True
            self.com_status.config(text=f"COM: {port} ✅", fg="lime")
            self.log(f"✅ Đã kết nối {port}")
            threading.Thread(target=self.listen_com, daemon=True).start()
        except Exception as e:
            self.serial_connected = False
            self.com_status.config(text=f"COM lỗi", fg="red")
            self.log(f"❌ Lỗi kết nối COM: {e}")
            if auto and self.auto_reconnect:
                self.root.after(3000, lambda: self.connect_com(auto=True))

    def listen_com(self):
        while self.running and self.serial_connected:
            try:
                line = self.serial_port.readline().decode(errors='ignore').strip().lower()
                if line in ["stat", "start", "trig"]:
                    self.log(f"⚡ Nhận tín hiệu: {line}")
                    self.capture_and_detect()
            except Exception as e:
                self.log(f"⚠️ Mất kết nối COM: {e}")
                self.serial_connected = False
                self.com_status.config(text="COM: Mất kết nối", fg="red")
                if self.auto_reconnect:
                    self.root.after(3000, lambda: self.connect_com(auto=True))
                break

    # =====================================================
    # CAMERA & YOLO
    # =====================================================
    def update_camera_frames(self):
        if not self.running:
            return

        r1, f1 = self.cam1.read()
        r2, f2 = self.cam2.read()
        self.frame_count += 1

        if r1:
            frame1_display = f1.copy()
            # detect mỗi detect_interval frame
            if self.auto_detect and self.frame_count % self.detect_interval == 0 and self.model_cam1:
                res1 = self.model_cam1.predict(frame1_display, conf=self.conf_thresh, verbose=False)
                frame1_display = res1[0].plot()

                # lấy crop từ frame gốc
                if len(res1[0].boxes) > 0:
                    self.show_detect_crop(self.anhcrop_trai, f1, res1[0].boxes)
                else:
                    self.show_detect_crop(self.anhcrop_trai, None, None)

            self.show_frame(self.lbl_cam1, frame1_display)

        if r2:
            frame2_display = f2.copy()
            if self.auto_detect and self.frame_count % self.detect_interval == 0 and self.model_cam2:
                res2 = self.model_cam2.predict(frame2_display, conf=self.conf_thresh, verbose=False)
                frame2_display = res2[0].plot()

                if len(res2[0].boxes) > 0:
                    self.show_detect_crop(self.anhcrop_phai, f2, res2[0].boxes)
                else:
                    self.show_detect_crop(self.anhcrop_phai, None, None)

            self.show_frame(self.lbl_cam2, frame2_display)

        # lặp lại
        self.root.after(200, self.update_camera_frames)


    def show_frame(self, label, frame):
        frame = cv2.resize(frame, (480, 300))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        imgtk = ImageTk.PhotoImage(image=img)
        label.imgtk = imgtk
        label.configure(image=imgtk)
    from PIL import Image, ImageTk

    def show_detect_crop(self, canvas, frame, boxes):
        try:
            if boxes is not None and len(boxes) > 0:
                # lấy box đầu tiên có độ tin cậy cao nhất
                best_box = boxes[0]
                x1, y1, x2, y2 = map(int, best_box.xyxy[0])
                crop = frame[y1:y2, x1:x2]

                # resize về 150x150 để hiển thị
                crop = cv2.resize(crop, (150, 150), interpolation=cv2.INTER_AREA)
                crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(crop)
                imgtk = ImageTk.PhotoImage(image=img)
                canvas.imgtk = imgtk
                canvas.create_image(0, 0, anchor="nw", image=imgtk)
            else:
                # xóa nội dung nếu không có detect
                canvas.delete("all")
                canvas.create_text(75, 75, text="Không phát hiện hing đen", fill="gray", font=("Segoe UI", 10, "italic"))
        except Exception as e:
            self.log(f"⚠️ Lỗi hiển thị crop: {e}")


    def capture_and_detect(self):
        r1, f1 = self.cam1.read()
        r2, f2 = self.cam2.read()
        if not (r1 and r2):
            self.log("❌ Không thể chụp ảnh từ camera.")
            return

        t0 = datetime.datetime.now()
        ddir = os.path.join(LOG_FOLDER, t0.strftime("%Y-%m-%d"))
        os.makedirs(ddir, exist_ok=True)

        res1 = self.model_cam1.predict(f1, conf=self.conf_thresh, verbose=False) if self.model_cam1 else None
        res2 = self.model_cam2.predict(f2, conf=self.conf_thresh, verbose=False) if self.model_cam2 else None
        f1d = res1[0].plot() if res1 else f1
        f2d = res2[0].plot() if res2 else f2
        self.show_detect_crop(self.anhcrop_trai, f1, res1[0].boxes)
        self.show_detect_crop(self.anhcrop_phai, f2, res2[0].boxes)

        ng_cam1 = True
        ng_cam2 = True

        if res1 and len(res1[0].boxes) > 0:
            for box in res1[0].boxes:
                if box.conf[0] >= self.conf_thresh:
                    ng_cam1 = False
                    break

        if res2 and len(res2[0].boxes) > 0:
            for box in res2[0].boxes:
                if box.conf[0] >= self.conf_thresh:
                    ng_cam2 = False
                    break

        # nếu thị trương đen thì cả 2 cam OK là OK
        market = self.cmb_market.get()
        if "đen" in market.lower():
            if ng_cam1==False and ng_cam2==False:
                is_ng = False
                self.trangthai = "OK"
            else:
                is_ng = True
                self.trangthai = "NG"
            if ng_cam1:
                self.label_cam1.config(fg="red")
            else:
                self.label_cam1.config(fg="lime")

            if ng_cam2:
                self.label_cam2.config(fg="red")
            else:
                self.label_cam2.config(fg="lime")

        # nếu thị trường trắng thì 2 cam NG là OK
        elif "trắng" in market.lower():
            if ng_cam1 and ng_cam2:
                is_ng = False
                self.trangthai = "OK"
            else:
                is_ng = True
                self.trangthai = "NG"
            if ng_cam1:
                self.label_cam1.config(fg="lime")
            else:
                self.label_cam1.config(fg="red")

            if ng_cam2:
                self.label_cam2.config(fg="lime")
            else:
                self.label_cam2.config(fg="red")
        else:
            self.result_label.config(text="Hãy chọn thị trường trước", fg="red")
            self.log("⚠️ Vui lòng chọn thị trường trước.")
            return

        ts = t0.strftime("%H-%M-%S")
        p1 = os.path.join(ddir, f"{ts}_camtrai.jpg")
        p2 = os.path.join(ddir, f"{ts}_camphai.jpg")
        cv2.imwrite(p1, f1d)
        cv2.imwrite(p2, f2d)

        self.show_frame(self.lbl_cam1, f1d)
        self.show_frame(self.lbl_cam2, f2d)
        self.result_label.config(text=f"Kết quả: {self.trangthai}", fg=("red" if self.trangthai=="NG" else "lime"))
        self.result_label.after(10000, self.reset_label)
        self.log(f"🎯 Kết quả: {self.trangthai}")
        if self.board:
            pin = self.pin_ng if is_ng else self.pin_ok
            self.board.digital[pin].write(1)
            time.sleep(0.3)
            self.board.digital[pin].write(0)

    def update_status(self):
        self.result_label.config(text=f"Kết quả: {self.trangthai}", 
                                fg=("red" if self.trangthai == "NG" else "lime"))
        self.result_label.after(10000, self.reset_label) 

    def reset_label(self):
        # Đặt lại văn bản và màu sắc ban đầu (ví dụ)
        self.result_label.config(text="Kết quả: Đang chờ start ...", fg="gray")

    

    # =====================================================
    # Misc actions
    # =====================================================
    def test_capture(self):
        self.log("🧪 Test detect...")
        self.label_cam1.config(fg="white")
        self.label_cam2.config(fg="white")

        self.capture_and_detect()

    def confirm_market(self):
        market = self.cmb_market.get()
        if market not in self.market_options:
            self.log("⚠️ Vui lòng chọn thị trường trước.")
            return

        # Khóa combobox
        self.cmb_market.config(state="disabled")

        # Đổi màu nền theo thị trường
        if "đen" in market.lower():
            self.tab_dashboard.config(bg="#202020")
            self.market_label.config(text="Thị trường: ĐEN", fg="white", bg="#202020",font=("Segoe UI", 20))
        elif "trắng" in market.lower():
            self.tab_dashboard.config(bg="#F0F0F0")
            self.market_label.config(text="Thị trường: TRẮNG", fg="black", bg="#F0F0F0",font=("Segoe UI", 20))

        self.log(f"✅ Đã xác nhận thị trường: {market}")


    def reset_market(self):
        # Mở lại combobox
        self.label_cam1.config(fg="white")
        self.label_cam2.config(fg="white")

        self.cmb_market.config(state="readonly")
        self.cmb_market.set("Chọn thị trường")

        # Reset màu nền & label
        self.tab_dashboard.config(bg="#202020")
        self.market_label.config(text="Thị trường: -", fg="white", bg="#303030")

        self.log("🔄 Đã đổi lại thị trường, có thể chọn mới.")


    def swap_cameras(self):
        self.cam1_index, self.cam2_index = self.cam2_index, self.cam1_index
        self.cam1.release()
        self.cam2.release()
        self.cam1 = cv2.VideoCapture(self.cam1_index)
        self.cam2 = cv2.VideoCapture(self.cam2_index)
        self.log("🔁 Đã hoán đổi camera.")

    # =====================================================
    # Exit
    # =====================================================
    def on_close(self):
        self.running = False
        try:
            if self.serial_port: self.serial_port.close()
            if self.board: self.board.exit()
            self.cam1.release()
            self.cam2.release()
        except: pass
        self.root.destroy()

    # =====================================================
    # TAB CONFIG (CẤU HÌNH)
    # =====================================================
    def build_config_tab(self):
        frame = self.tab_config
        for w in frame.winfo_children():
            w.destroy()

        Label(frame, text="⚙️ CẤU HÌNH HỆ THỐNG", fg="white", bg="#202020",
              font=("Segoe UI", 14, "bold")).pack(pady=10)

        form = Frame(frame, bg="#202020")
        form.pack(pady=10)

        # --- CAM 1 ---
        Label(form, text="Model Cam1:", bg="#202020", fg="white").grid(row=0, column=0, sticky=W, pady=5, padx=5)
        self.cmb_model_cam1 = ttk.Combobox(form, values=list_models(), width=30)
        self.cmb_model_cam1.set(self.model_cam1_name)
        self.cmb_model_cam1.grid(row=0, column=1, pady=5, padx=5)

        Label(form, text="Camera 1 Index:", bg="#202020", fg="white").grid(row=1, column=0, sticky=W, pady=5, padx=5)
        self.entry_cam1 = Entry(form, width=10)
        self.entry_cam1.insert(0, str(self.cam1_index))
        self.entry_cam1.grid(row=1, column=1, pady=5, padx=5, sticky=W)

        # --- CAM 2 ---
        Label(form, text="Model Cam2:", bg="#202020", fg="white").grid(row=2, column=0, sticky=W, pady=5, padx=5)
        self.cmb_model_cam2 = ttk.Combobox(form, values=list_models(), width=30)
        self.cmb_model_cam2.set(self.model_cam2_name)
        self.cmb_model_cam2.grid(row=2, column=1, pady=5, padx=5)

        Label(form, text="Camera 2 Index:", bg="#202020", fg="white").grid(row=3, column=0, sticky=W, pady=5, padx=5)
        self.entry_cam2 = Entry(form, width=10)
        self.entry_cam2.insert(0, str(self.cam2_index))
        self.entry_cam2.grid(row=3, column=1, pady=5, padx=5, sticky=W)

        # --- COM & ARDUINO ---
        Label(form, text="Cổng COM chính:", bg="#202020", fg="white").grid(row=4, column=0, sticky=W, pady=5, padx=5)
        self.cmb_com = ttk.Combobox(form, values=list_com_ports(), width=20)
        self.cmb_com.set(self.com_port_name)
        self.cmb_com.grid(row=4, column=1, pady=5, padx=5, sticky=W)

        Label(form, text="Arduino Port:", bg="#202020", fg="white").grid(row=5, column=0, sticky=W, pady=5, padx=5)
        self.cmb_arduino = ttk.Combobox(form, values=list_com_ports(), width=20)
        self.cmb_arduino.set(self.arduino_port)
        self.cmb_arduino.grid(row=5, column=1, pady=5, padx=5, sticky=W)

        Label(form, text="Pin OK:", bg="#202020", fg="white").grid(row=6, column=0, sticky=W, pady=5, padx=5)
        self.entry_pin_ok = Entry(form, width=10)
        self.entry_pin_ok.insert(0, str(self.pin_ok))
        self.entry_pin_ok.grid(row=6, column=1, pady=5, padx=5, sticky=W)

        Label(form, text="Pin NG:", bg="#202020", fg="white").grid(row=7, column=0, sticky=W, pady=5, padx=5)
        self.entry_pin_ng = Entry(form, width=10)
        self.entry_pin_ng.insert(0, str(self.pin_ng))
        self.entry_pin_ng.grid(row=7, column=1, pady=5, padx=5, sticky=W)

        # --- CONFIDENCE ---
        Label(form, text="Ngưỡng detect (conf):", bg="#202020", fg="white").grid(row=8, column=0, sticky=W, pady=5, padx=5)
        self.scale_conf = Scale(form, from_=0.1, to=1.0, resolution=0.05,
                                orient=HORIZONTAL, bg="#202020", fg="white",
                                highlightthickness=0, troughcolor="#303030", length=200)
        self.scale_conf.set(self.conf_thresh)
        self.scale_conf.grid(row=8, column=1, pady=5, padx=5, sticky=W)

        # --- AUTO RECONNECT ---
        self.var_auto_reconnect = BooleanVar(value=self.auto_reconnect)
        Checkbutton(form, text="Tự động reconnect COM", variable=self.var_auto_reconnect,
                    bg="#202020", fg="white", selectcolor="#404040").grid(row=9, column=1, sticky=W, pady=5)

        # --- BUTTONS ---
        btn_frame = Frame(frame, bg="#202020")
        btn_frame.pack(pady=10)
        ttk.Button(btn_frame, text="💾 Lưu cấu hình", command=self.save_config_ui).pack(side=LEFT, padx=10)
        ttk.Button(btn_frame, text="🔄 Nạp lại danh sách cổng", command=self.reload_ports).pack(side=LEFT, padx=10)

    def reload_ports(self):
        self.cmb_com["values"] = list_com_ports()
        self.cmb_arduino["values"] = list_com_ports()
        self.log("🔁 Đã cập nhật danh sách cổng COM.")

    def save_config_ui(self):
        cfg = {
            "cam1_index": int(self.entry_cam1.get()),
            "cam2_index": int(self.entry_cam2.get()),
            "model_cam1": self.cmb_model_cam1.get(),
            "model_cam2": self.cmb_model_cam2.get(),
            "com_port": self.cmb_com.get(),
            "arduino_port": self.cmb_arduino.get(),
            "pin_ok": int(self.entry_pin_ok.get()),
            "pin_ng": int(self.entry_pin_ng.get()),
            "conf_thresh": round(self.scale_conf.get(), 2),
            "auto_reconnect": self.var_auto_reconnect.get()
        }
        save_config(cfg)
        self.cfg = cfg
        self.log("✅ Đã lưu cấu hình.")
        messagebox = Toplevel(self.root)
        messagebox.title("Thông báo")
        Label(messagebox, text="✅ Đã lưu cấu hình, khởi động lại để áp dụng.", padx=30, pady=20).pack()
        ttk.Button(messagebox, text="Đóng", command=messagebox.destroy).pack(pady=10)

    # =====================================================
    # TAB TEMPLATE (HÌNH ẢNH MẪU)
    # =====================================================
    def build_template_tab(self):
        frame = self.tab_templates
        for w in frame.winfo_children():
            w.destroy()

        Label(frame, text="🖼️ HÌNH ẢNH MẪU THAM CHIẾU", fg="white", bg="#202020",
              font=("Segoe UI", 14, "bold")).pack(pady=10)

        area = Frame(frame, bg="#202020")
        area.pack(pady=10)

        # Cam1
        self.template_cam1_label = Label(area, bg="black", width=320, height=240)
        self.template_cam1_label.grid(row=0, column=0, padx=15, pady=10)
        ttk.Button(area, text="Cập nhật ảnh mẫu Cam1", command=lambda: self.update_template(1)).grid(row=1, column=0, pady=5)

        # Cam2
        self.template_cam2_label = Label(area, bg="black", width=320, height=240)
        self.template_cam2_label.grid(row=0, column=1, padx=15, pady=10)
        ttk.Button(area, text="Cập nhật ảnh mẫu Cam2", command=lambda: self.update_template(2)).grid(row=1, column=1, pady=5)

        self.load_template_images()

    def load_template_images(self):
        paths = [
            os.path.join(TEMPLATE_FOLDER, "template_cam1.jpg"),
            os.path.join(TEMPLATE_FOLDER, "template_cam2.jpg")
        ]
        labels = [self.template_cam1_label, self.template_cam2_label]
        for path, lbl in zip(paths, labels):
            if os.path.exists(path):
                img = Image.open(path).resize((320, 240))
                imgtk = ImageTk.PhotoImage(img)
                lbl.imgtk = imgtk
                lbl.config(image=imgtk)
            else:
                lbl.config(text="Chưa có ảnh mẫu", fg="white", bg="#404040")

    def update_template(self, cam_id):
        file = filedialog.askopenfilename(title="Chọn ảnh mẫu", filetypes=[("Ảnh", "*.jpg;*.png")])
        if not file:
            return
        dest = os.path.join(TEMPLATE_FOLDER, f"template_cam{cam_id}.jpg")
        img = Image.open(file)
        img.save(dest)
        self.log(f"🖼️ Đã cập nhật ảnh mẫu Cam{cam_id}: {dest}")
        self.load_template_images()


# =====================================================
# App Entry Point
# =====================================================
if __name__ == "__main__":
    root = Tk()
    app = AppMain(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
