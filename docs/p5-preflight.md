# P5 preflight

Ngày 2026-12-06. Nhánh `upr/p5-preflight` bắt đầu từ `origin/main`
tại `21f89c55` để chuẩn bị dashboard và vận hành song song với P3–P4.
Nhánh `upr/p5-pilot-operations` đã tích hợp baseline P2 trên main; phần độc
lập triển khai song song theo yêu cầu owner. Kích hoạt model/paper vẫn cần
baseline P3–P4 được nghiệm thu. Xem [kết quả P5](p5-implementation.md).

## Lát triển khai đầu tiên

| Mục | Hợp đồng |
| --- | --- |
| Liveness | `GET /api/health/live` trả trạng thái tiến trình API. `/api/health` và `/health` tương thích với probe hiện tại. |
| Readiness | `GET /api/health/ready` kiểm tra PostgreSQL bằng `SELECT 1` và Redis bằng `PING`, tối đa một giây cho mỗi phép kiểm tra chạy song song. PostgreSQL lỗi trả HTTP 503. Cache Redis lỗi trả HTTP 200 với `degraded`. |
| System Status | Dashboard hiển thị trạng thái từ API và thời điểm kiểm tra. Lỗi mạng hoặc phản hồi sai hợp đồng hiện `Unknown`. Nút refresh chạy lại phép kiểm tra. |
| Phạm vi | Kafka, Spark, freshness EOD và model cần các nguồn đo riêng. Readiness hiện đo khả năng API lấy dữ liệu qua PostgreSQL và dùng cache Redis. |

Kiểm chứng trên stack dùng một lần gồm frontend, API, PostgreSQL và Redis.
Smoke test đi qua reverse proxy. Chrome ở chiều rộng 1440 và 390 px hiển thị
đúng `Operational`, `Degraded` và `Unavailable`. Khi dừng Redis, readiness
trả 200 với `degraded`. Khi dừng PostgreSQL, readiness trả 503 còn liveness
vẫn trả 200. Smoke test pass lại sau khi khôi phục hai dịch vụ.

## Backlog có thể triển khai song song

| Ưu tiên | Việc | Bằng chứng cần có |
| --- | --- | --- |
| 1 | Chiếu trạng thái freshness và quality của Gold lên Overview. Chốt giá trị timestamp, timezone, source và trạng thái stale/empty. | Contract test với dữ liệu đúng hạn, phiên thiếu và Gold chưa qua quality. E2E hiển thị cùng trạng thái với API. |
| 2 | Chốt mô hình danh tính và vai trò cho portfolio, signal, alert. Portfolio hiện có đường dẫn nhận `user_id`; kiểm soát quyền phải dựa trên người dùng đã xác thực. Alert hiện lưu trong state React. | Kiểm thử truy cập ẩn danh, quyền trên danh mục của chính mình và danh mục người khác. Alert tồn tại qua lần tải lại và có audit log trước pilot. |
| 3 | Nối monitoring ingestion, consumer lag, freshness, API error và kết quả backup. Chốt owner, severity và runbook cho mỗi alert. | Tạo tình huống lỗi trong môi trường cô lập, quan sát alert, khôi phục và xác minh alert đã hết. |
| 4 | Chuẩn bị backup/restore và bộ ca UAT với dữ liệu nghiên cứu. | Restore sang môi trường riêng, đối chiếu dữ liệu và ghi RTO/RPO đo được. UAT bao gồm lỗi, trạng thái trống, keyboard, màn hình hẹp và truy cập theo vai trò. |

## Điều kiện dành cho pilot

- Chỉ nối tín hiệu model/rule và danh mục paper sau khi P3–P4 đạt các gate
  tương ứng và các hợp đồng đã tích hợp vào baseline.
- Nghiệm thu P5 cần UAT có sign-off, kiểm tra quyền, cảnh báo đã diễn tập,
  restore có bằng chứng và quyết định go/no-go của owner.
