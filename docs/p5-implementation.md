# P5 — Product và vận hành

Ngày kiểm chứng: **2026-12-06**. Nhánh `upr/p5-pilot-operations`, từ
preflight `2c53dab2`, đã tích hợp `origin/main` có P2 tại `4f83fe32`.
Theo yêu cầu triển khai song song của owner, phần dashboard/vận hành được
phát triển trước khi P3–P4 đóng gate. Điều này không cấp quyền phát tín hiệu.

## Kết quả triển khai

| Phần | Kết quả |
| --- | --- |
| API | `/api/v1`, OpenAPI, validation, error có request ID, pagination alert, CORS allowlist; alias `/api` giữ cùng kiểm soát quyền. WebSocket legacy đóng với code 1008 vì sản phẩm dùng EOD REST. |
| Danh tính | Bearer token do operator cấp; server chỉ giữ SHA-256, scopes, user và hạn dùng. Không có tài khoản/token mặc định. Portfolio chỉ đọc `me` hoặc đúng người dùng. Token nằm trong bộ nhớ trình duyệt, mất khi reload; đăng xuất xóa state riêng. |
| Chống lạm dụng | Redis đếm tối đa 120 request/phút/người dùng; Nginx 10 request/giây/IP, burst 60. Redis lỗi chặn truy cập riêng với 503; public readiness thể hiện degraded. |
| Dữ liệu hiển thị | Chỉ đọc YFinance `1d` Gold có quality passed và đã khả dụng. Dropdown/alert dùng universe EOD cấu hình; `companies` chỉ bổ sung tên nên catalog legacy trống không che mất Gold. Có source, event time, available time, market calendar, freshness; không fallback bảng giá legacy hoặc số giả. Chỉ báo chưa đủ warmup trả null. |
| Cảnh báo giá | PostgreSQL migration `0007`, CRUD theo chủ sở hữu, request UUID chống tạo trùng, quota 200 alert/người, audit bền vững. Worker mỗi 60 giây, tối đa 200 alert/lượt, dùng khóa hàng và chỉ xét Gold của phiên EOD cần có. |
| Hành vi alert | Ngưỡng `>=` hoặc `<=`, không phải phát hiện giao cắt. Match một lần thì tạm dừng; resume mở lượt đánh giá mới. Audit trigger giữ event ID, quality run và giá quan sát. Chỉ hiển thị trong ứng dụng. |
| Dashboard | Đăng nhập, trạng thái lỗi/trống/loading, alert còn sau reload, nguồn/freshness và bố cục hẹp. Tổng định giá ẩn nếu có vị thế thiếu giá hoặc stale. Portfolio là holdings nghiên cứu hiện có, chưa được coi là ledger paper P4. |
| Model/signal | Luôn trả `blocked` cùng lý do P3/P4 pending; không dùng dự báo legacy, confidence giả hoặc tự mở BUY/SELL. Adapter phát hành model/rule chỉ được nối sau gate P3/P4. |
| Vận hành | System Status riêng theo scope `ops:read`; snapshot P2 mỗi 60 giây, telemetry quá 180 giây báo unknown. Có Gold completeness, lag/batch/checkpoint, stage/DLQ, backup và lỗi API. `/api/v1/metrics` xuất counters Prometheus có auth. |
| Backup | Dump PostgreSQL từ exported snapshot; restore sang database mới `p5_restore_*`, đối chiếu số hàng và hash từng bảng public, rồi xóa đúng database thử. Lịch 12 giờ; bằng chứng quá 24 giờ hoặc restore lỗi tạo critical alert. |
| Pilot manifest | Image pin theo SHA, không mount source; danh tính qua Compose secret và bằng chứng vận hành qua volume được provision riêng. Manifest chưa phải bằng chứng đã mở pilot. |

## Bằng chứng kiểm chứng

| Kiểm tra | Kết quả |
| --- | --- |
| Regression Python 3.12 | 98 passed, 4 skipped; giữ hai test module Spark trong job Spark riêng của CI. |
| Lint/cấu hình | Ruff E9/F63/F7/F82, YAML/JSON, frontend lint, Docker build API/web/backup/market-price và Compose config pass. |
| Database trống | Apply các migration 0001–0005 và 0007; số 0006 dành cho P4 trên nhánh riêng. Runner không yêu cầu số phiên bản liền nhau. |
| API integration | Anonymous/expired/revoked 401, scope và cross-user 403/404; idempotency 409, NaN 422; loại Gold failed; trigger đúng một lần; audit còn sau delete. |
| Tải cơ bản | 100 liveness request, 8 thread, không lỗi; lần chạy trên stack sạch 0,122 giây. Đây là smoke tải, chưa phải capacity/SLO cho pilot. |
| Browser | Chrome 1440 và 390 px: keyboard login, portfolio, tạo/pause alert, reload và đăng nhập lại, persisted alert, operations, model blocked, sign-out và đổi user không lộ dữ liệu. Kiểm tra không tràn trang mobile. |
| Diễn tập lỗi | Thu hồi token, rate limit, dừng/khôi phục Redis và PostgreSQL; liveness còn sống, readiness đúng; alert lag/backup xuất hiện và hết sau recovery, telemetry stale và tỷ lệ lỗi API được phát hiện. Chỉ chạy trên stack dùng một lần. |
| Restore stack thử | 31 bảng, restore và đối chiếu thành công; lần chạy sạch 0,451 giây. |
| Restore dữ liệu cục bộ | Trước migration: 71 bảng, 1,088 giây. Sau rollout: restore kiểm chứng 2,082 giây. Đây là thời gian pha restore/đối chiếu tại máy này, không phải RTO toàn hệ thống. |
| Runtime nghiên cứu | Smoke qua `localhost:5173` pass; user thật đã xác thực; Gold đủ 10/10 mã phiên yêu cầu, stage và pending DLQ bằng 0, telemetry observed, backup verified. Chỉ còn cảnh báo model release pending tại thời điểm kiểm tra. |

Các fixture P5 chỉ được seed vào database **`p5_test`**; script tự từ chối
database khác. Không đưa dữ liệu giả vào database nghiên cứu đang chạy.
Token và dump nằm trong thư mục Git-ignored, không ghi vào evidence tracked.

## Điều kiện đóng gate pilot

**Phần kỹ thuật dashboard/vận hành đã có triển khai và bằng chứng local.
Chưa tuyên bố P5 pilot accepted.** Các việc sau vẫn cần hoàn thành:

1. P3 có dữ liệu tiến cứu, model vượt baseline và reviewer/promotion theo
   policy đã duyệt; P4 có kết quả paper và nghiệm thu risk/backtest tương ứng.
2. Sau khi tích hợp P3/P4 vào baseline, thay trạng thái blocked bằng adapter
   chỉ đọc release đã được duyệt; kiểm thử model/rule version, no-signal,
   drift và ledger paper trên cùng dữ liệu thật.
3. Owner UAT và reviewer độc lập ký nghiệm thu trên image SHA đã qua CI;
   chọn SLO/RPO/RTO pilot trong phạm vi lỗi thành phần dựa trên load và diễn
   tập phục hồi, không suy từ smoke này.
4. Xác minh kênh nhận sự cố ngoài dashboard, backup cùng máy theo lựa chọn
   owner, phục hồi DB + checkpoint + artifact/registry và secrets vào môi
   trường biệt lập. Ghi rõ không bảo vệ được khi mất cả máy/ổ lưu trữ.
5. Ghi quyết định go/no-go và giới hạn research/paper. Chưa mở broker/live.

Runbook và cách chạy lại các phép kiểm chứng: [P5 operations](p5-operations.md).

## Sau P5

Roadmap này có P0–P5, **không có P6 bắt buộc**. Việc tiếp theo là đóng các
gate dữ liệu/model/paper còn mở, nghiệm thu tích hợp, diễn tập vận hành và
go/no-go. Sau nghiệm thu là bảo trì, kiểm tra backup, theo dõi chất lượng và
retraining theo policy. Scale hạ tầng, đổi provider hoặc broker là phạm vi
mới, chỉ lập kế hoạch khi có nhu cầu và phê duyệt riêng.
