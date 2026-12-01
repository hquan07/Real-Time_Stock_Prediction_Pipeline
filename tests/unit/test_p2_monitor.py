"""The monitor must only report offsets from committed Spark batches."""

import json

from stock_pipeline.streaming.ops.monitor import committed_checkpoint


def test_checkpoint_ignores_uncommitted_offsets(tmp_path):
    (tmp_path / "commits").mkdir()
    (tmp_path / "offsets").mkdir()
    (tmp_path / "commits" / "3").write_text("v1\n{}\n")
    for batch_id, offset in ((3, 7), (4, 50)):
        (tmp_path / "offsets" / str(batch_id)).write_text(
            "v1\n" + json.dumps({"batchTimestampMs": 1234}) + "\n"
            + json.dumps({"market_price_validated": {"0": offset}}) + "\n"
        )

    batch_id, offsets, age, started_ms = committed_checkpoint(tmp_path)
    assert batch_id == 3
    assert offsets == {0: 7}
    assert age is not None and age >= 0
    assert started_ms == 1234
