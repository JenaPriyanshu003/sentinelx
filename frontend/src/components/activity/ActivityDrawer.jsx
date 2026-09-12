import { useEffect } from 'react';
import { CloseIcon, AlertTriangleIcon, CheckIcon } from '../common/Icons';

export default function ActivityDrawer({ isOpen, onClose, history, loading, onSelectScan }) {
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    if (isOpen) {
      window.addEventListener('keydown', handleKeyDown);
    }
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  return (
    <div className={`drawer-backdrop ${isOpen ? 'active' : ''}`} onClick={onClose}>
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-header">
          <div>
            <h3>Scan History</h3>
            <span className="drawer-sub">{history.length} total records</span>
          </div>
          <button className="icon-button" onClick={onClose} aria-label="Close">
            <CloseIcon size={18} />
          </button>
        </div>

        <div className="drawer-body">
          {loading ? (
            <div className="drawer-empty">
              <div className="spinner" />
              <span>Loading scan history...</span>
            </div>
          ) : history.length === 0 ? (
            <div className="drawer-empty">
              <p>No scans recorded yet. Perform an analysis while signed in to log history.</p>
            </div>
          ) : (
            <div className="history-items-list">
              {history.map((item) => {
                const isFake = item.prediction === 'Fake';
                return (
                  <div key={item._id || item.case_id} className="history-card">
                    <div className="history-card-top">
                      <span className={`status-badge ${isFake ? 'badge-danger' : 'badge-success'}`}>
                        {isFake ? <AlertTriangleIcon size={13} /> : <CheckIcon size={13} />}
                        {item.prediction} ({item.confidence}%)
                      </span>
                      <span className="history-date">
                        {item.timestamp ? new Date(item.timestamp).toLocaleDateString() : 'Recent'}
                      </span>
                    </div>

                    <div className="history-card-meta">
                      <span>{(item.analyzed_type || 'Media').toUpperCase()}</span>
                      {item.case_id && <span className="mono-text">{item.case_id}</span>}
                    </div>

                    <button
                      className="btn-secondary btn-sm"
                      onClick={() => {
                        onSelectScan(item);
                        onClose();
                      }}
                    >
                      View Dossier
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
