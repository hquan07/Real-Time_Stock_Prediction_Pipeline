import { useEffect, useState } from 'react';
import { apiClient } from '../config/api';
import OperationsStatus from './OperationsStatus';

const states = {
  ok: { label: 'Operational', color: '#6ee7b7' },
  degraded: { label: 'Degraded', color: '#fcd34d' },
  unavailable: { label: 'Unavailable', color: '#fca5a5' },
  unknown: { label: 'Unknown', color: '#cbd5e1' },
};

function validateResponse(response) {
  const report = response.data;
  const validChecks = ['ok', 'unavailable'];
  const { postgres, redis } = report?.checks ?? {};
  if (
    !validChecks.includes(postgres) || !validChecks.includes(redis)
    || typeof report.checked_at !== 'string' || !Number.isFinite(Date.parse(report.checked_at))
  ) {
    throw new Error('Invalid readiness response');
  }
  const expected = postgres === 'unavailable' ? 'unavailable' : redis === 'unavailable' ? 'degraded' : 'ok';
  if (report.status !== expected || response.status !== (expected === 'unavailable' ? 503 : 200)) {
    throw new Error('Inconsistent readiness response');
  }
  return report;
}

export default function SystemStatusTab({ session }) {
  const [requestVersion, setRequestVersion] = useState(0);
  const [result, setResult] = useState({ status: 'loading' });

  useEffect(() => {
    const controller = new AbortController();
    apiClient.get('/health/ready', {
      signal: controller.signal,
      validateStatus: (status) => status === 200 || status === 503,
    }).then((response) => {
      const report = validateResponse(response);
      if (!controller.signal.aborted) setResult({ status: 'loaded', report });
    }).catch(() => {
      if (!controller.signal.aborted) setResult({ status: 'error' });
    });
    return () => controller.abort();
  }, [requestVersion]);

  const refresh = () => {
    setResult({ status: 'loading' });
    setRequestVersion((version) => version + 1);
  };
  const report = result.report;
  const overall = states[report?.status ?? 'unknown'];

  return (
    <section className="glass-card" aria-labelledby="system-status-title">
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: '12px' }}>
        <h2 id="system-status-title" style={{ margin: 0 }}>System Status</h2>
        <button type="button" className="ops-refresh" onClick={refresh} disabled={result.status === 'loading'}>
          Refresh status
        </button>
      </div>
      <div className="ops-summary" role="status">
        {result.status === 'loading' && <p>Checking dashboard dependencies…</p>}
        {result.status === 'error' && <p>Readiness is unknown. The status check did not return a valid report.</p>}
        {report && (
          <p>
            <strong style={{ color: overall.color }}>{overall.label}</strong>
            {' · Checked '}
            <time dateTime={report.checked_at}>{new Date(report.checked_at).toLocaleString()}</time>
          </p>
        )}
      </div>
      <dl className="ops-check-grid">
        {[
          ['postgres', 'PostgreSQL', 'Dashboard data'],
          ['redis', 'Redis', 'Optional cache'],
        ].map(([name, label, detail]) => {
          const state = states[report?.checks[name] ?? 'unknown'];
          return (
            <div className="ops-check" key={name}>
              <dt>{label}</dt>
              <dd>
                <strong style={{ color: state.color }}>{state.label}</strong>
                <span>{detail}</span>
              </dd>
            </div>
          );
        })}
      </dl>
      <p className="ops-scope">Kafka, Spark, EOD freshness and model readiness require separate checks.</p>
      {session?.scopes.includes('ops:read') && <OperationsStatus key={session.user_id} />}
    </section>
  );
}
