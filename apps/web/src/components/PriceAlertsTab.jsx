import { useEffect, useState } from 'react';
import useStore from '../store/useStore';
import { apiClient } from '../config/api';

export default function PriceAlertsTab() {
  const { tickers, selectedTicker, setSelectedTicker, fetchTickers } = useStore();
  const [alerts, setAlerts] = useState([]);
  const [events, setEvents] = useState([]);
  const [price, setPrice] = useState('');
  const [condition, setCondition] = useState('ABOVE');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [offset, setOffset] = useState(0);
  const [revision, setRevision] = useState(0);
  const [loading, setLoading] = useState(true);

  useEffect(() => { fetchTickers(); }, [fetchTickers]);
  useEffect(() => {
    const controller = new AbortController();
    // oxlint-disable-next-line react/set-state-in-effect -- load the selected remote page
    setLoading(true);
    Promise.all([
      apiClient.get('/alerts', { params: { limit: 50, offset }, signal: controller.signal }),
      apiClient.get('/alerts/events', { params: { limit: 50 }, signal: controller.signal }),
    ]).then(([list, history]) => {
      if (!controller.signal.aborted) { setAlerts(list.data.data); setEvents(history.data.data); setError(''); }
    }).catch((failure) => {
      if (!controller.signal.aborted) { setAlerts([]); setEvents([]); setError(failure?.response?.data?.detail || 'Alerts unavailable.'); }
    }).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [offset, revision]);

  const change = async (operation) => {
    setBusy(true);
    setError('');
    try { await operation(); setRevision((value) => value + 1); }
    catch (failure) { setError(failure?.response?.data?.detail || 'Unable to save alert. Refresh before retrying.'); }
    finally { setBusy(false); }
  };
  const create = (event) => {
    event.preventDefault();
    change(async () => {
      await apiClient.post('/alerts', { ticker: selectedTicker, condition, price, request_id: crypto.randomUUID() });
      setPrice('');
      setOffset(0);
    });
  };
  return <section className="glass-card" aria-labelledby="price-alert-title">
    <h2 id="price-alert-title">EOD Price Alerts</h2>
    <p className="ops-scope">Checked against current quality-approved YFinance closes. A match pauses the alert and appears in its history.</p>
    <form className="access-panel" onSubmit={create}>
      <label>Ticker <select required value={selectedTicker} onChange={(event) => setSelectedTicker(event.target.value)}>
        {tickers.map((ticker) => <option key={ticker.value} value={ticker.value}>{ticker.label}</option>)}
      </select></label>
      <label>Condition <select value={condition} onChange={(event) => setCondition(event.target.value)}>
        <option value="ABOVE">At or above</option><option value="BELOW">At or below</option>
      </select></label>
      <label>Target price <input type="number" min="0.000001" step="0.000001" required value={price} onChange={(event) => setPrice(event.target.value)} /></label>
      <button type="submit" disabled={busy || !selectedTicker}>Save alert</button>
    </form>
    {error && <p role="alert">{error}</p>}
    <button type="button" disabled={busy} onClick={() => setRevision((value) => value + 1)}>Refresh alerts</button>
    {loading && <p role="status">Loading alerts…</p>}
    {!loading && !error && alerts.length === 0 && <p role="status">No alerts on this page.</p>}
    <ul className="alert-list">{alerts.map((alert) => <li key={alert.id}>
      <strong>{alert.ticker}</strong> {alert.condition === 'ABOVE' ? '≥' : '≤'} ${Number(alert.price).toFixed(2)}
      <span>{alert.active ? 'Active' : alert.triggered_at ? 'Triggered' : 'Paused'}</span>
      <button type="button" disabled={busy} aria-label={`${alert.active ? 'Pause' : 'Resume'} ${alert.ticker} alert`}
        onClick={() => change(() => apiClient.patch(`/alerts/${alert.id}`, { active: !alert.active }))}>{alert.active ? 'Pause' : 'Resume'}</button>
      <button type="button" disabled={busy} aria-label={`Delete ${alert.ticker} alert`}
        onClick={() => change(() => apiClient.delete(`/alerts/${alert.id}`))}>Delete</button>
    </li>)}</ul>
    <nav aria-label="Alert pages"><button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 50))}>Previous</button>
      <button disabled={alerts.length < 50} onClick={() => setOffset(offset + 50)}>Next</button></nav>
    <h3>Latest activity</h3>
    <ul className="alert-list">{events.map((event) => <li key={event.id}>
      <span>{event.operation}</span><time dateTime={event.created_at}>{new Date(event.created_at).toLocaleString()}</time>
      {event.gold_event_id && <span>Gold price ${Number(event.observed_price).toFixed(2)}</span>}
    </li>)}</ul>
  </section>;
}
