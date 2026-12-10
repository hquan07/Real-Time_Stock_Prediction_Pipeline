# P2 Kafka and checkpoint recovery drill — 2026-12-09

**Result: isolated resume and duplicate replay passed.** The drill used the
disposable `stock-p2-recovery-drill` Compose project with no published host
ports or shared Docker volumes. It did not stop or write to the research
broker, PostgreSQL, Spark, CloudVault or their checkpoints. The data files in
`/tmp` and the disposable project were removed after the checks.

## Frozen inputs

| Input | Provenance and consistency check |
| --- | --- |
| PostgreSQL | The verified 2026-12-09 03:34:11 UTC exported-snapshot dump had SHA-256 `43b8f6f3822e616a02f88c67489787018070cd8e0903eaefef2be42eba9ae20f`. Its source receipt recorded 2,610 Gold and stream bars, 13 stream batches, and no staged rows. The isolated restore used `pg_restore --exit-on-error` into a new `p5_test` DB. |
| Spark checkpoint | The read-only copy of `/checkpoints/market-price-v1/dev` had 56 files, inventory SHA-256 `640ce66e7d7b1bbcb74db745310e44d41c92af76cac075ff341d44f5c8a74b07`. Source hashes before and after copying matched the copy. Last committed batch was 12; its offsets were partition 0: 1045, partition 1: 261, partition 2: 1305. |
| Kafka | `market_price_validated` had three partitions, beginning offset 0 in each, retention 604800000 ms and 2,611 retained records. The create-only export's manifest SHA-256 was `b21b2eab111c300cdac0f52bc43bdec7315fa57d509a3834f1a9272eb97e24a3`; records SHA-256 was `4b9c04b44f2886f14bae7b502034eeb1fa5815c442e024bf504d2468eeffa2cb`. The topic did not move during export. The source broker's end offsets still matched the frozen snapshot after the drill. |
| Schema | The isolated Schema Registry registered the checked-in Avro v1 contract at subject `market_price_validated-value`, ID 1. |

The checkpoint's committed offsets equaled all three Kafka end offsets, and
the DB receipt's 13 batches covered batch IDs 0–12. The isolated broker used
the same partition count and retention setting. `scripts/p2_recovery_topic.py`
restored all records with their original partition and offset, then read back
the Kafka keys, values and headers. Kafka log timestamps were regenerated on
the isolated broker; the encoded market event times were unchanged.

## Resume result

Spark started from the copied checkpoint and restored database. One existing
validated event was appended **only to the isolated broker** at partition 0,
offset 1045. Spark committed batch 13 with one distinct event and zero new
sink rows. The sink remained at 2,610 rows, stage remained empty, and the
checkpoint advanced to offsets 1046/261/1305. The research broker remained at
1045/261/1305, with its monitor reporting batch 12, 2,610 inserted rows, no
stage rows, no pending DLQ and no alerts.

The measured rehearsal interval from starting the isolated stack at
06:08:37 UTC to its final sink/offset check at 06:12:11 UTC was **213.3
seconds**. For this frozen snapshot, no committed source event or sink row was
lost. This is a component-level recovery observation, not a pilot RTO/RPO
commitment or a host-loss test. The source dump and checkpoint were on the
same machine; a real incident may require a different recovery point.

Provenance: branch baseline `f8cefea33b82e85ce86ec6c1251251b84b771df0`;
recovery tool SHA-256 `7935c6d680db5cb4147f77766c6e4f4e3a876e2e508fd411f2899738ed08422e`;
disposable Compose SHA-256 `871a398ccd188ef4ff76187201515af98f31839082cf1704249c06fec3e91de7`.
Spark image `sha256:db18482e292c8aa7922edc73fdeacae10a3e4d643a740d3f7a21af2ee8129379`,
Kafka image `sha256:d87a8d474634b064b8f87bfe6fe8ece0d2fcb8a70f05449c536152c696e697ee`,
PostgreSQL image `sha256:2a4caaf0fc726d8323fb979c8b1acf2e807c3f9ba55e5f720e3a543fa853e998`.
No database credential or raw market record is in this tracked report.

## Remaining P5 recovery gates

- Make coordinated Kafka/checkpoint/DB snapshots repeatable and monitored.
  This drill used one verified quiet-period snapshot and temporary export.
- Restore an eligible P3 model and registry together, then replay the approved
  P4 paper ledger. Those artifacts do not yet exist in release-ready form.
- Complete owner UAT and independent review, set acceptable RPO/RTO and
  retention/capacity limits, and record that same-host backups do not cover
  machine or storage-device loss.
