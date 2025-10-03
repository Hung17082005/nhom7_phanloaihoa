 Giải thích code 
1.Khai báo thư viện
 
<img width="923" height="385" alt="image" src="https://github.com/user-attachments/assets/6e786325-9042-4a86-83d8-1582a9ab97f8" />

•	Đoạn code này nhập toàn bộ các thư viện cần thiết cho hệ thống.
•	Flask và Werkzeug: xây dựng web server và xử lý request.
•	Pillow (PIL): đọc ảnh đầu vào.
•	PyTorch, Torchvision: dùng để trích xuất đặc trưng từ ảnh bằng MobileNetV2.
•	Scikit-learn: hỗ trợ tính toán độ tương đồng và phân loại.
•	Joblib: nạp các mô hình ML huấn luyện sẵn.
•	SQLite3: quản lý cơ sở dữ liệu lịch sử.
 

2. Định nghĩa đường dẫn và Flask app
 
<img width="974" height="516" alt="image" src="https://github.com/user-attachments/assets/1bda5e6c-c9fc-4f4d-9742-c5e37594215d" />

•	Xác định thư mục gốc của ứng dụng và các thư mục con như weights, uploads, app_web.
•	DB_PATH trỏ đến file cơ sở dữ liệu SQLite.
•	Khởi tạo Flask app với thư mục templates (HTML) và static (CSS, JS).

3. Tiền xử lý ảnh và mô hình trích xuất đặc trưng
 
<img width="974" height="295" alt="image" src="https://github.com/user-attachments/assets/db96c3d2-6670-4499-be9f-5954208e2224" />

•	Định nghĩa pipeline tiền xử lý: resize, chuyển tensor, chuẩn hóa.
•	Chọn thiết bị chạy: ưu tiên GPU nếu có, ngược lại dùng CPU.
•	Tải MobileNetV2 pretrained trên ImageNet.
•	Thay classifier bằng nn.Identity() để chỉ lấy embedding.
•	Đặt chế độ eval() để mô hình chạy ở chế độ suy luận.

4. Hàm trích xuất embedding
 
<img width="902" height="181" alt="image" src="https://github.com/user-attachments/assets/5ea0ae5b-becf-4051-9c8c-5c7de28f7f5f" />

•	Input: ảnh PIL.
•	Ảnh được xử lý và thêm batch dimension.
•	Đưa qua backbone → thu vector đặc trưng 1280 chiều.
•	Trả kết quả dạng NumPy array để dùng trong ML hoặc tính toán cosine.

5. Hàm tìm ảnh tương tự và Hàm phân loại với mô hình học máy
 
<img width="974" height="429" alt="image" src="https://github.com/user-attachments/assets/19dd72df-1cb0-45ed-adaa-b6b451dafc94" />

•	Tính độ tương đồng cosine giữa embedding ảnh truy vấn và toàn bộ index.
•	Sắp xếp kết quả giảm dần, lấy ra k ảnh gần nhất.
•	Trả về danh sách gồm đường dẫn ảnh, nhãn, điểm số similarity.
•	Lấy model từ dictionary CLS_MODELS theo tên thuật toán.
•	Nếu model tồn tại và có predict_proba:
•	Tính xác suất cho tất cả lớp.
•	Ghép với tên lớp.
•	Trả về top-5 nhãn có xác suất cao nhất.
•	Nếu không có model: fallback sang tìm kiếm ảnh tương tự.

3.6. Kết quả 
1.Giao diện wed 
<img width="946" height="429" alt="image" src="https://github.com/user-attachments/assets/01fdd9a6-2bd3-4aef-a49a-e03b6ee0d900" />

2.Kết quả khi phân loại hoa
<img width="924" height="390" alt="image" src="https://github.com/user-attachments/assets/992da848-0091-4eee-aad0-a524135d4210" />
<img width="870" height="492" alt="image" src="https://github.com/user-attachments/assets/ac35f854-9462-457d-9cd5-45c246556905" />


