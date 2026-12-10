# P5 — Runbook dashboard nghiên cứu

Áp dụng cho local EOD research; [trạng thái và giới hạn nghiệm thu](p5-implementation.md).
Các vai trò trong bảng incident phải được gán người trực cụ thể trước pilot.

## Danh tính và quyền

```bash
python scripts/p5_provision_access.py --directory secrets/dashboard --user-id <user> --days 7
```

Thư mục phải chưa tồn tại. `access-token.txt` chỉ đọc cục bộ và cấp qua kênh
riêng; tuyệt đối không đưa vào Git, URL hoặc log. API chỉ mount thư mục
`identities/` chứa hash và metadata, không mount file token thô. Đăng nhập
qua ô Access token; reload yêu cầu đăng nhập lại. User mới không tự được
gán holdings có sẵn của user khác. Scopes: `portfolio:read`, `research:read`,
`alerts:read`, `alerts:write`, `ops:read`; script hỗ trợ `--scopes`.

Muốn thêm/rotate user, tạo identity ở thư mục tạm riêng và hợp nhất hash vào
`principals.json` của môi trường bằng atomic replace, kiểm tra expiry có
timezone. Thu hồi bằng cách bỏ hash khỏi map. Với Compose local mount thư
mục, request tiếp theo đọc map mới và token cũ phải trả 401. Với pilot
Compose secret mount file, **recreate API sau khi thay secret** rồi kiểm tra
401 của token cũ. Không chỉ xóa file token thô vì hash phía server vẫn còn.
Đặt UID/GID trong `.env` khớp chủ sở hữu file 600, thư mục 700.

## Khởi chạy và kiểm tra

Chạy từ repository chứa cấu hình P5, với `.env` được cấp cục bộ. Dùng đúng
project name hiện hành; không tạo bản PostgreSQL thứ hai cùng tên container.

```bash
docker compose --profile p5 build dashboard-backend dashboard-frontend dashboard-backup
docker compose --profile p5 build market-price-worker
docker compose --profile p5 run --rm --no-deps dashboard-backup
docker compose run --rm --no-deps --entrypoint python dashboard-backend \
  -c 'from stock_pipeline.db.migrations import apply_migrations; print(apply_migrations())'
docker compose --profile p5 up -d --no-deps \
  dashboard-backend dashboard-frontend dashboard-monitor dashboard-backup-scheduler
./scripts/ci/smoke_dashboard.sh
```

Đường dẫn source/runtime của bản local được Compose resolve theo checkout.
Không dùng lệnh `up` toàn bộ stack để thay dịch vụ ingest khi chỉ nâng dashboard.
Dashboard ở loopback 5173, API loopback 8000; ngoài máy này cần TLS/reverse
proxy và review network riêng trước khi mở quyền truy cập.

`/api/v1/health/live` chỉ đo tiến trình. `/api/v1/health/ready` kiểm tra
PostgreSQL/Redis, không thay cho kiểm tra freshness. Redis lỗi trả degraded
cho public readiness nhưng auth cần rate control nên trả 503. System Status
cần `ops:read`; metrics cũng cần scope này. Request ID có trong response và
log; không log Authorization hoặc body chứa secret. Counter tổng reset khi
Redis mất dữ liệu hoặc không có traffic 24 giờ; alert lỗi dùng phút hiện tại
và bốn bucket phút trước, tối thiểu 100 request, tỷ lệ 5xx trên 1%.

Stock cache `api:stock:v3:*` TTL 300 giây, catalog `api:tickers:universe:v3:*`
TTL 3600 giây; freshness được tính lại khi đọc cache. Khi sửa/revoke quality
hoặc catalog, operator phải xóa đúng namespace liên quan bằng Redis SCAN
và UNLINK trước khi công bố correction; không FLUSHALL vì Redis có tác vụ
khác. Bản cache phản ánh snapshot quality lúc tạo và có thể cũ trong TTL.

Universe EOD trong settings là danh mục được phép theo dõi/tạo alert. Bảng
`companies` chỉ bổ sung tên hiển thị, không quyết định quyền bật/tắt mã của
luồng EOD. Khi đổi universe, cập nhật cấu hình nhất quán cho ingest/API và
collector; mã thiếu Gold vẫn có trong dropdown và hiển thị trạng thái trống.

## Incident response

| Mã/điều kiện | Mức / owner | Cách xử lý và bằng chứng phục hồi |
| --- | --- | --- |
| `eod_gold_incomplete`, `eod_session_stale` | Critical / data-engineering | Kiểm tra phiên XNYS cần có, quality run và DAG EOD. Rerun đúng run/session, không đổi timestamp ingest thành lịch sử khả dụng. Gold đủ từng mã, quality passed rồi refresh operations. |
| `consumer_lag`, `checkpoint_stalled`, `stage_batch_stalled`, `batch_slow`, `kafka_offset_regressed`, `stream_materialization_pending` | Critical / data-engineering | Theo runbook P2, đối chiếu Kafka end offsets, checkpoint commit, stage và batch. Không xóa checkpoint để làm lag bằng 0. Sau recovery, snapshot mới phải không còn mã lỗi và stage được xử lý. |
| `dlq_pending`, `dlq_delivery_pending` | Critical / data-engineering | Kiểm tra outbox và broker, gửi lại idempotently theo P2; không xóa bản ghi lỗi để che cảnh báo. Pending delivery về 0, DLQ đã gửi vẫn giữ để review. |
| `stream_monitor_unavailable`, `stream_telemetry_stale_or_missing` | Critical / data-engineering | Kiểm tra collector, quyền đọc checkpoint và quyền ghi evidence; snapshot có timestamp hợp lệ không quá 180 giây. Unknown không được coi là healthy. |
| `database_backup_unverified` | Critical / platform-owner | Kiểm tra scheduler, dung lượng, quyền tạo DB restore và log backup. Chạy lại one-off, chỉ hết alert khi restore verified với report không quá 24 giờ. |
| `api_error_ratio_high`, readiness unavailable | Critical / platform-owner | Dùng request ID, kiểm tra DB/Redis và giới hạn kết nối. Phục hồi dependency và xác minh endpoint thành công; tỷ lệ lỗi phải giảm trong cửa sổ bucket mới. |
| `api_metrics_unavailable` | Warning / platform-owner | Kiểm tra Redis; không diễn giải thiếu metrics là không có lỗi. |
| `model_release_pending` | Warning / ml-owner | Kiểm tra các gate P3/P4 và release evidence. Đây là trạng thái chặn có chủ đích; không sửa thành healthy hoặc nạp model legacy. |

Alert giá là notification trong ứng dụng, chỉ xét EOD close đã passed; không
gửi email/Slack và không đặt lệnh. Operations hiển thị tập sự cố đang tồn
tại, thay thế snapshot cũ khi refresh thay vì gửi lặp. Trước pilot phải cấu
hình và diễn tập kênh trực ngoài dashboard; không dùng trạng thái in-app làm
bằng chứng đã thông báo on-call khi toàn bộ stack chết.

Collector P3 có Docker healthcheck riêng. Dịch vụ opt-in
`p3-evidence-telegram` đã chạy từ 2026-12-07; Telegram xác nhận một tin thử
cùng cặp cảnh báo/phục hồi diễn tập bằng state tạm; owner xác nhận nhận đủ
hai tin diễn tập. Collector thật không đổi và vẫn healthy. Kênh này chỉ bao
phủ collector P3. Kênh P2/P5 bổ sung được mô tả bên dưới; cả hai cần người trực
được chỉ định trước pilot. Xem cách bật và kiểm chứng P3 trong
[runbook P3](p3-implementation.md#optional-s3minio-transfer-and-telegram-alert-delivery).
Kiểm tra trạng thái bằng `docker inspect
real-time_stock_prediction_pipeline-p3-eod-evidence-1 --format
'{{.State.Health.Status}}'` và chạy
`docker exec real-time_stock_prediction_pipeline-p3-eod-evidence-1 python
/app/scripts/p3_evidence_health.py --status-file
/out/p3-collection-status.json` khi nhận `p3_collector_stale`,
`p3_collection_failed`, `p3_gold_or_action_overdue`,
`p3_evidence_deadline_missed` hoặc bằng chứng thiếu.
Đối chiếu DAG, Gold quality, action snapshot và hạn mở cửa phiên sau; replay
được dùng để sửa lưu trữ nhưng không được gắn lại thời điểm để cứu phiên
nghiệm thu đã trễ.

Từ 2026-12-09, `p5-ops-telegram` đọc cảnh báo critical P2/P5 qua Operations
API bằng identity cục bộ `ops:read`, cộng với cảnh báo dung lượng/retention
backup. Nó bỏ qua `model_release_pending` vì đây là trạng thái chặn dự kiến.
Hai tin cảnh báo/phục hồi thử riêng đã được Telegram API xác nhận; cần lưu
xác nhận nhận tin của owner và chỉ định người trực trước pilot. Healthcheck
notifier báo lỗi nếu không poll hoặc gửi được trong thời gian quy định. Token
bot và token dashboard chỉ nằm trong file ignored được mount read-only. Xem
[policy backup cùng máy](p5-backup-retention-policy.md).

## Backup và phục hồi

Scheduler chạy mỗi 12 giờ. `backup-status.json` chứa snapshot time, checksum
dump và fingerprint bảng public; `stream-status.json` là telemetry, không
phải backup checkpoint. File được thay atomic. Chỉ mount thư mục operations
read-only vào API. Dump có mode 600; không đưa dump vào Git hoặc artifact CI
công khai.

Nếu backup thất bại do dependency chưa sẵn sàng khi host khởi động, scheduler
ghi trạng thái lỗi và thử lại sau 5 phút; chu kỳ 12 giờ chỉ áp dụng sau lần
thành công. Trên 2026-12-08, lỗi startup đã được xác nhận bằng một lượt
backup/restore thủ công thành công; kiểm tra trạng thái sau lần thử lại để bảo
đảm `restore_verified=true`.

`scripts/p5_backup_restore.py` giữ transaction REPEATABLE READ và exported
snapshot khi dump, restore vào DB mới có tiền tố riêng rồi so sánh từng bảng.
Không overwrite DB nguồn; finally chỉ drop DB restore vừa tạo. Trước diễn
tập sự cố thật, sao chép dump sang thư mục backup cục bộ đã chọn và kiểm tra
SHA-256; restore vào môi trường biệt lập, chạy migration checksum, đối chiếu
report và smoke. Cách này không phục hồi được khi cả máy hoặc ổ lưu trữ mất.
Chỉ chuyển ứng dụng sang DB đã phục hồi theo change record có owner.

Phạm vi kiểm chứng tự động hiện tại là PostgreSQL public tables. Chưa đo
RTO cho cấp hạ tầng/network/secrets, chưa thay cho phục hồi checkpoint,
model artifact và registry đồng bộ của P2–P4. Cadence 12 giờ là lịch kỹ thuật,
không phải cam kết RPO pilot đã được ký. Owner đã chọn backup cùng máy cho
nghiên cứu; ngưỡng retention và dung lượng hiện là mặc định vận hành nghiên
cứu, chờ owner chốt trước pilot.
Script không tự xóa dump cũ. [Kế hoạch phục hồi và UAT](p5-full-dr-uat-plan.md)
ghi thứ tự phục hồi và cách đo RPO/RTO trong phạm vi lỗi thành phần; chưa có
bằng chứng diễn tập đủ các thành phần.

`p5-backup-capacity` kiểm tra mỗi giờ: DB dump tối thiểu 30 ngày; bundle P3
giữ qua nghiệm thu và tối thiểu 180 ngày; dưới 10 GiB hoặc 10% trống sẽ báo
động. Quá tuổi giữ là yêu cầu review, không tự xóa. Kafka/checkpoint P2 đã
được phục hồi và replay trong stack biệt lập, với 213,3 giây từ khi dựng
stack đến lúc xác minh sink/offset; xem
[biên bản diễn tập P2](p2-kafka-checkpoint-recovery-20261209.md). Đây chưa phải
RTO/RPO toàn hệ thống.

Từ 2026-12-10, [bundle P2 đồng bộ](p2-coordinated-backup-20261210.md)
được tạo mỗi 12 giờ ở điểm Kafka/checkpoint/DB khớp nhau, kèm restore dump
vào DB tạm và checksum. `p5-backup-capacity` theo dõi cả bundle P2 (review
sau 180 ngày); `p5-ops-telegram` báo `p2_backup_unverified` nếu chu kỳ lỗi
hoặc trạng thái quá 14 giờ. Dữ liệu Kafka đã hết hạn trước snapshot không
thể phát lại; bản ghi đệm offset chỉ dùng trong broker thử nghiệm.

## Chạy lại kiểm chứng cô lập

```bash
export IMAGE_TAG=p5 P5_TEST_DIR=/tmp/p5-ci-test
export P5_TEST_UID="$(id -u)" P5_TEST_GID="$(id -g)"
python scripts/ci/p5_test_identities.py
docker compose -p p5-ci-test -f infrastructure/compose/p5-test.yml up -d --wait postgres redis dashboard-backend web
docker compose -p p5-ci-test -f infrastructure/compose/p5-test.yml exec -T dashboard-backend python \
  -c 'from stock_pipeline.db.migrations import apply_migrations; print(apply_migrations())'
docker compose -p p5-ci-test -f infrastructure/compose/p5-test.yml exec -T dashboard-backend python /workspace/scripts/ci/p5_api_drill.py
docker compose -p p5-ci-test -f infrastructure/compose/p5-test.yml run --rm --no-deps backup
npm --prefix apps/web ci
(cd apps/web && npx playwright install chromium)
export P5_TEST_URL="http://$(docker compose -p p5-ci-test -f infrastructure/compose/p5-test.yml port web 8080)"
node scripts/ci/p5_browser_smoke.cjs
python scripts/ci/p5_failure_drill.py --project p5-ci-test --compose-file infrastructure/compose/p5-test.yml
docker compose -p p5-ci-test -f infrastructure/compose/p5-test.yml down --volumes
```

Chỉ seed một lần trên DB trống; dùng stack mới khi chạy lại toàn bộ. Script
failure drill chỉ cho hai project thử có tên cố định và fixture dưới `/tmp`.
Không đổi project guard để trỏ vào database nghiên cứu hoặc CloudVault.

## Rollback

Giữ image ID, checkout và mount inventory trước rollout. Khi lỗi quyền hoặc
dữ liệu, dừng riêng API/frontend để fail closed, giữ P2 ingestion và collector
P3. Sửa/redeploy image đã kiểm chứng; migration 0007 có thể giữ vì không đổi
bảng cũ. Không tự chạy down migration trên DB có alert/audit người dùng;
rollback schema sẽ xóa những dữ liệu đó. Không quay lại API cũ có portfolio
không xác thực. Không `down --volumes`, prune hoặc remove-orphans trên stack
nghiên cứu dùng chung.
