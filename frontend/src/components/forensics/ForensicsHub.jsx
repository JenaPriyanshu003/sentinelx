import { useState } from 'react';
import { SearchIcon } from '../common/Icons';
import api from '../../api/client';

export default function ForensicsHub({ onSelectCase }) {
  const [caseIdInput, setCaseIdInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleSearch = async (e) => {
    e.preventDefault();
    const query = caseIdInput.trim().toUpperCase();
    if (!query) return;

    setLoading(true);
    setError(null);

    try {
      const data = await api.getForensicsCase(query);
      onSelectCase(data);
    } catch (err) {
      setError(err.message || `No record found matching Case ID '${query}'.`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="forensics-container">
      <div className="card forensics-card">
        <div className="forensics-intro">
          <h2>Forensic Dossier Search</h2>
          <p>Look up past scan records by entering the unique Case ID generated during analysis.</p>
        </div>

        <form onSubmit={handleSearch} className="search-form">
          <div className="search-field">
            <SearchIcon size={18} />
            <input
              type="text"
              className="search-input"
              placeholder="Enter Case ID (e.g. SX-20260913-XXXXXX)"
              value={caseIdInput}
              onChange={(e) => setCaseIdInput(e.target.value.toUpperCase())}
              required
            />
          </div>
          <button className="btn-primary" type="submit" disabled={loading}>
            {loading ? 'Searching...' : 'Search'}
          </button>
        </form>

        {error && <div className="error-box">{error}</div>}
      </div>
    </div>
  );
}
