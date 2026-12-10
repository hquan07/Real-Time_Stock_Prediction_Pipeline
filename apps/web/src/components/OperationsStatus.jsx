import { useEffect, useState } from 'react';
import { apiClient } from '../config/api';

export default function OperationsStatus() {
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    apiClient.get('/operations', { signal: controller.signal }).then((response) => {
      if (!controller.signal.aborted) { setResult(response.data); setError(''); }
    }).catch((failure) => {
      if (!controller.signal.aborted) { setResult(null); setError(failure?.response?.data?.detail || 'Operational status unavailable.'); }
    });
    return () => controller.abort();
  }, [revision]);
  return <section className="glass-card" style={{ marginTop: '16px' }} aria-labelledby="operations-heading">
    <h3 id="operations-heading">Research operations</h3>
    <button type="button" onClick={() => setRevision((value) => value + 1)}>Refresh operations</button>
    {error && <p role="alert">{error}</p>}
    {result && <>
      <p>Expected EOD session {result.expected_eod_session} · Gold quality {result.gold.quality}</p>
      <p>Missing or stale symbols {result.gold.missing_or_stale_symbols.join(', ') || 'None'}</p>
      <p>Materialized symbols {result.stream.materialized_symbols} · Pending stage {result.stream.pending_stage} · Pending DLQ {result.stream.pending_dlq}</p>
      <p>Database backup {result.backup.status}</p>
      <p>Stream telemetry {result.telemetry.status} · Consumer lag {result.telemetry.metrics.lag_records ?? 'Unknown'} · Last batch {result.telemetry.metrics.last_batch_duration_ms ?? 'Unknown'} ms</p>
      <ul>{result.alerts.map((alert) => <li key={alert.code}>{alert.code.replaceAll('_', ' ')} · {alert.severity} · {alert.owner}<br /><small>{alert.runbook}</small></li>)}</ul>
      <p>Checked <time dateTime={result.checked_at}>{new Date(result.checked_at).toLocaleString()}</time></p>
    </>}
  </section>;
}
