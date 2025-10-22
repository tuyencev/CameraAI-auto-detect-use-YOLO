import cv2
from ultralytics import YOLO

# 1. Tải mô hình
# Thay 'path/to/your/best.pt' bằng đường dẫn thực tế của file .pt bạn đã train
model_path = 'hing_phai.pt'
model = YOLO(model_path)

# 2. Định nghĩa ảnh đầu vào
image_path = '13-28-33_cam2.jpg'

# 3. Chạy dự đoán (Inference)
# conf: Ngưỡng độ tin cậy (Confidence threshold)
# iou: Ngưỡng IOU cho Non-Maximum Suppression (lọc các bounding box trùng lặp)
# imgsz: Kích thước đầu vào (Nên giữ nguyên 640 hoặc kích thước bạn đã train)
results = model(
    source=image_path,
    conf=0.5,
    iou=0.45,
    imgsz=640
)

# 4. Xử lý và Hiển thị kết quả
for r in results:
    # Lấy mảng NumPy BGR đã được vẽ bounding box và nhãn
    im_array = r.plot()  
    
    # Chuyển từ BGR (OpenCV) sang RGB (nếu cần hiển thị với matplotlib/PIL, nhưng CV2 dùng BGR)
    
    # Hiển thị ảnh (Sử dụng OpenCV)
    cv2.imshow("YOLO Prediction", im_array)
    cv2.waitKey(0) # Đợi nhấn phím bất kỳ
    cv2.destroyAllWindows()
    
    # Hoặc lưu ảnh đã dự đoán
    # cv2.imwrite('predicted_output.jpg', im_array)
    
    # In thông tin chi tiết (tùy chọn)
    print(r.boxes) # In ra chi tiết các bounding box
    print(r.names) # In ra danh sách tên lớp
