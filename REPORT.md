# Báo cáo Day 18

Mã số: 2A202603082

Link fork GitHub: https://github.com/quyenhoang0712/K5-L2-DAY18-HoangQuangQuyen-2A202603082-DomainGapAugmentation

Nơi train và thiết bị (CPU/GPU): Google Colab – GPU CUDA. Máy cá nhân MacBook M1 được sử dụng để rà nhãn, kiểm tra dữ liệu và quản lý repository.

## 1. Dữ liệu và rà nhãn

Bộ dữ liệu gồm 24 ảnh thật dùng để đánh giá, 30 ảnh thật dùng để huấn luyện, 448 ảnh mô phỏng CARLA và 24 ảnh mô phỏng dùng để đánh giá. Hai lớp đối tượng được sử dụng là `car` và `person`.

### Thống kê sau khi rà nhãn

| Chỉ số | Test | Train | Tổng |
|---|---:|---:|---:|
| Số ảnh | 24 | 30 | 54 |
| Car | 111 | 138 | 249 |
| Person | 33 | 15 | 48 |
| Tổng số box | 144 | 153 | 297 |
| Giữ nguyên | 143 | 148 | 291 |
| Chỉnh sửa | 0 | 1 | 1 |
| Thêm mới | 1 | 4 | 5 |
| Xóa | 0 | 28 | 28 |

Kết quả đối chiếu nhãn trước và sau khi rà soát:

- `r025.jpg`: bổ sung một bounding box thuộc lớp person.
- `r053.jpg`: bổ sung hai bounding box person và loại bỏ hai bounding box car.
- `r058.jpg`: bổ sung hai bounding box person, điều chỉnh một bounding box person và loại bỏ hai bounding box car.
- `r045.jpg`, `r047.jpg`: loại bỏ các bounding box car ở vùng sát đáy ảnh.

Một vấn đề đáng chú ý là nhiều nhãn car bị loại bỏ nằm ở vùng dưới cùng của ảnh. Các đối tượng người có kích thước nhỏ hoặc ở xa cũng cần được kiểm tra kỹ để tránh bỏ sót.

**Trường hợp khó quyết định:** Một số phương tiện ở xa có kích thước nhỏ và hình dạng không rõ ràng, gây khó khăn khi quyết định có nên gán nhãn hay không. Ngoài ra, một số người bị che khuất phần thân trên, chỉ nhìn thấy phần thân dưới nên khó xác định chính xác đối tượng và phạm vi bounding box. Trong những trường hợp này, cần dựa vào khả năng nhận diện, kích thước vật thể và chỉ gán nhãn sát phần nhìn thấy, không suy diễn phần bị che khuất.

Tập train sau rà soát có 138 nhãn car và 15 nhãn person, cho thấy sự mất cân bằng giữa hai lớp. Đây là yếu tố cần lưu ý khi bổ sung dữ liệu synthetic.  

## 2. Baseline và domain gap

Domain gap (điểm AP50): 53.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 51.2 | 59.3 | 43.2 | 83.5 |
| synth_only | 46.9 | 50.1 | 43.6 | 100.0 |

Domain gap được tính từ cấu hình `synth_only`:

100.0 - 46.9 = 53.1 điểm AP50.

Kết quả cho thấy model được huấn luyện hoàn toàn bằng ảnh mô phỏng đạt AP50 rất cao trên tập synthetic nhưng giảm đáng kể khi đánh giá trên ảnh thật. Điều này thể hiện sự khác biệt giữa hai miền dữ liệu.

Trên ảnh `r011.jpg`, kết quả dự đoán của `synth_only` không phát hiện được các đối tượng person tại ngưỡng confidence 0.25. Đây là một trường hợp bỏ sót có thể đối chiếu với `results/synth_only_misses.jpg` và `results/synth_only_pred.json`.

Ảnh thực tế và ảnh mô phỏng có thể khác nhau về ánh sáng, kết cấu bề mặt, độ chi tiết của vật thể và điều kiện môi trường. Những khác biệt này là các yếu tố có khả năng ảnh hưởng đến khả năng tổng quát hóa của model.

## 3. Quá trình thử nghiệm

### 3.1. Thiết lập chung

Các thử nghiệm sử dụng YOLO26n với cùng cấu hình:

- Iterations: 400.
- Image size: 480.
- Freeze: 10.
- Seed: 0.

Hai tập baseline và sáu cấu hình thử nghiệm sử dụng cùng bộ nhãn đã rà soát.

Ảnh synthetic được lựa chọn theo số lượng khai báo trong từng cấu hình và thứ tự xác định bằng seed 0. Không áp dụng bộ lọc ngày, đêm, mưa, sương hoặc danh sách loại ảnh thủ công. Cách thực hiện này nhằm khảo sát ảnh hưởng của số lượng synthetic trước khi xem xét những yếu tố khác.

### 3.2. Các thử nghiệm

| Thử nghiệm | Thay đổi | AP50 thật | So với real_only |
|---|---|---:|---:|
| thu1 | Thêm 200 ảnh synthetic | 64.2 | +13.0 |
| thu2 | Giảm còn 100 ảnh synthetic | 65.0 | +13.8 |
| thu3 | Bổ sung Flip ngang | 59.8 | +8.6 |
| thu4 | Mosaic trên cấu hình thu2 | 66.5 | +15.3 |
| thu5 | Lặp ảnh thật 3 lần | 65.8 | +14.6 |
| thu6 | Histogram Matching | 66.1 | +14.9 |

#### Thử nghiệm 1 – Trộn 200 ảnh synthetic

Giả thuyết: Bổ sung dữ liệu mô phỏng có thể cải thiện khả năng nhận diện trên ảnh thật.

Sử dụng 30 ảnh thật kết hợp với 200 ảnh synthetic, không áp dụng augmentation. AP50 thật đạt 64.2, tăng 13.0 điểm so với real_only.

Kết quả cho thấy dữ liệu mô phỏng có giá trị khi được kết hợp với dữ liệu thật. Thử nghiệm tiếp theo giảm lượng synthetic để đánh giá ảnh hưởng của tỷ lệ trộn.

#### Thử nghiệm 2 – Trộn 100 ảnh synthetic

Giảm số lượng synthetic từ 200 xuống 100, giữ nguyên các thông số còn lại.

AP50 thật đạt 65.0, tăng 0.8 điểm so với thu1. AP50 person tăng từ 59.8 lên 66.8, trong khi AP50 car giảm từ 68.6 xuống 63.3.

Kết quả cho thấy việc tăng số lượng dữ liệu không nhất thiết đem lại hiệu quả cao hơn. Cấu hình thu2 được sử dụng làm cơ sở cho các thử nghiệm augmentation tiếp theo.

#### Thử nghiệm 3 – Flip ngang

Sử dụng cấu hình thu2 và bổ sung `fliplr = 0.5`.

AP50 thật giảm từ 65.0 xuống 59.8. AP50 person giảm 10.1 điểm, trong khi AP50 car giảm 0.4 điểm.

Trong điều kiện thử nghiệm này, Flip ngang chưa cải thiện khả năng phát hiện vật thể. Vì vậy, thử nghiệm tiếp theo quay về cấu hình thu2 và sử dụng Mosaic thay cho Flip.

#### Thử nghiệm 4 – Mosaic

Sử dụng 30 ảnh thật, 100 ảnh synthetic và `mosaic = 0.5`.

AP50 thật đạt 66.5, tăng 1.5 điểm so với thu2 và 15.3 điểm so với real_only. Recall tăng từ 56.2 lên 59.7.

AP50 của car và person lần lượt đạt 66.8 và 66.3, cho thấy kết quả tương đối cân bằng giữa hai lớp.

Ảnh kiểm tra: `results/thu4_batch.jpg`.

Nhận xét trực quan: Sau khi áp dụng Mosaic, các ảnh thật và ảnh mô phỏng được ghép lại, tạo sự đa dạng về bối cảnh, ánh sáng và kích thước vật thể. Phần lớn bounding box vẫn bám theo đối tượng. Tuy nhiên, một số vật thể nằm gần đường biên ghép ảnh bị cắt một phần, khiến hình dạng không còn đầy đủ. Đây là hạn chế cần lưu ý khi sử dụng Mosaic để tăng cường dữ liệu.

#### Thử nghiệm 5 – Tăng tỷ trọng ảnh thật

Giữ nguyên cấu hình thu4 và tăng hệ số lặp ảnh thật từ 1 lên 3. Tập huấn luyện gồm 90 lượt ảnh thật và 100 ảnh synthetic.

AP50 thật đạt 65.8, giảm 0.7 điểm so với thu4. Tuy nhiên, Recall tăng lên 61.1 và Precision tăng lên 79.3.

Việc lặp lại ảnh thật cải thiện một số chỉ số tại ngưỡng confidence đang sử dụng nhưng không cải thiện AP50 tổng thể. Do đó, thu4 tiếp tục được giữ làm cấu hình tham chiếu.

#### Thử nghiệm 6 – Histogram Matching

Giữ cấu hình thu4 và bổ sung 100 bản sao synthetic thông qua Histogram Matching, sử dụng ảnh train thật làm tham chiếu.

AP50 thật đạt 66.1. AP50 person đạt 69.2, cao nhất trong các thử nghiệm, nhưng AP50 car giảm xuống 63.0.

Kết quả chưa vượt thu4 về AP50 tổng thể. Do thử nghiệm đồng thời bổ sung bản sao và thay đổi phong cách ảnh, chưa thể tách riêng mức ảnh hưởng của Histogram Matching.

Ảnh kiểm tra: `results/thu6_augmented.jpg` và `results/thu6_batch.jpg`.

Nhận xét trực quan: Sau khi áp dụng Histogram Matching, màu sắc, độ sáng và độ tương phản của ảnh thay đổi rõ rệt, trong khi hình dạng và vị trí vật thể được giữ nguyên. Tuy nhiên, một số ảnh ban đêm xuất hiện hiện tượng quá sáng, nhiễu màu và mất chi tiết tại vùng phản chiếu trên mặt đường, làm giảm tính tự nhiên của ảnh. Đây có thể là một trong những nguyên nhân khiến AP50 tổng thể của thu6 không vượt qua thu4.

## 4. Kết quả và kết luận

### 4.1. Bảng kết quả tổng hợp

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 51.2 | 59.3 | 43.2 | 50.0 | 75.8 | 83.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 46.9 | 50.1 | 43.6 | 35.4 | 92.7 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 66.5 | 66.8 | 66.3 | 59.7 | 76.1 | 100.0 |
| thu6 | 30+100+100 | 400 | 480 | 10 | 66.1 | 63.0 | 69.2 | 55.6 | 76.9 | 100.0 |
| thu5 | 90+100+0 | 400 | 480 | 10 | 65.8 | 67.0 | 64.6 | 61.1 | 79.3 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 65.0 | 63.3 | 66.8 | 56.2 | 77.1 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 64.2 | 68.6 | 59.8 | 59.0 | 80.2 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 59.8 | 62.9 | 56.7 | 55.6 | 74.8 | 100.0 |

### 4.2. Cấu hình được lựa chọn

**Cấu hình: thu4**

File cấu hình: `experiments/thu4.json`.

| Chỉ số | real_only | thu4 | Cải thiện |
|---|---:|---:|---:|
| AP50 thật | 51.2 | 66.5 | +15.3 |
| AP50 car | 59.3 | 66.8 | +7.5 |
| AP50 person | 43.2 | 66.3 | +23.1 |
| Recall | 50.0 | 59.7 | +9.7 |
| Precision | 75.8 | 76.1 | +0.3 |

Mức cải thiện AP50 tương đối so với baseline là khoảng 29.9%.

Cấu hình thu4 được lựa chọn vì đạt AP50 thật cao nhất trong tám lượt training, đồng thời duy trì sự cân bằng giữa hai lớp car và person.

### 4.3. Giới hạn của thử nghiệm

Tập ảnh thật dùng để so sánh cấu hình chỉ gồm 24 ảnh. Việc sử dụng cùng tập ảnh để đánh giá nhiều thử nghiệm có thể dẫn đến thiên lệch trong quá trình lựa chọn cấu hình.

Các thử nghiệm mới sử dụng một seed nên chưa đánh giá được độ ổn định khi thay đổi cách lấy mẫu dữ liệu.

Toàn bộ kết quả sử dụng cùng phiên bản quy trình training ban đầu của repository đã fork, tương ứng protocol 1. Kết quả chưa được kiểm chứng bằng protocol 2 được cập nhật sau đó hoặc bằng tập chấm riêng của Coach.

### 4.4. Kết luận

Kết quả thực nghiệm cho thấy việc kết hợp dữ liệu thật với dữ liệu mô phỏng có khả năng cải thiện hiệu quả phát hiện vật thể trong phạm vi bộ dữ liệu đã sử dụng.

Không phải mọi kỹ thuật augmentation đều đem lại kết quả tích cực. Flip ngang làm giảm AP50, trong khi Mosaic mang lại mức cải thiện tốt nhất trong các cấu hình đã thử. Việc tăng tỷ trọng ảnh thật và sử dụng Histogram Matching cũng tạo ra những thay đổi khác nhau đối với từng chỉ số đánh giá.

Cấu hình thu4 với 30 ảnh thật, 100 ảnh synthetic và Mosaic đạt AP50 thật 66.5, cải thiện 15.3 điểm so với baseline real_only. Kết quả này cần được kiểm chứng trên tập dữ liệu độc lập trước khi đưa ra kết luận về khả năng tổng quát hóa.