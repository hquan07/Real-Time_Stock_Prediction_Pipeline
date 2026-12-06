import { useState } from 'react';
import { apiClient, setAccessToken } from '../config/api';

export default function AccessPanel({ session, onSession }) {
  const [token, setToken] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const login = async (event) => {
    event.preventDefault();
    setBusy(true);
    setError('');
    setAccessToken(token);
    try {
      const result = await apiClient.get('/session');
      onSession(result.data);
      setToken('');
    } catch (failure) {
      setAccessToken('');
      setError(failure?.response?.data?.detail || 'Sign-in unavailable.');
    } finally { setBusy(false); }
  };
  if (session) return <div className="glass-card access-panel">
    <span>Signed in as {session.user_id}</span>
    <button type="button" onClick={() => { setAccessToken(''); onSession(null); }}>Sign out</button>
  </div>;
  return <form className="glass-card access-panel" onSubmit={login}>
    <label>Access token <input type="password" autoComplete="off" value={token}
      onChange={(event) => setToken(event.target.value)} required minLength={32} maxLength={512} /></label>
    <button disabled={busy} type="submit">{busy ? 'Signing in…' : 'Sign in'}</button>
    <span>Operator-issued access for portfolio, model research and alerts.</span>
    {error && <p role="alert">{error}</p>}
  </form>;
}
