import { AlertTriangleIcon, CheckIcon } from '../common/Icons';

export default function AnalysisResultCard({ result, onOpenDossier }) {
  if (!result) {
    return (
      <div className="card empty-result-card">
        <div className="card-header">
          <h3>Verification Result</h3>
        </div>
        <div className="empty-state-body">
          <div className="empty-icon-box">🛡️</div>
          <h4>No analysis performed yet</h4>
          <p>Upload media on the left and click &quot;Analyze Media&quot; to inspect facial artifacts and authenticity.</p>
        </div>
      </div>
    );
  }

  const isFake = result.prediction === 'Fake';
  const isNoFace = result.status === 'no_face' || result.prediction === 'Unknown';

  if (isNoFace) {
    return (
      <div className="card result-card">
        <div className="card-header">
          <h3>Verification Result</h3>
          <span className="badge badge-neutral">No Face Detected</span>
        </div>
        <div className="empty-state-body">
          <div className="empty-icon-box">⚠️</div>
          <h4>Could not locate a face</h4>
          <p>No clear facial region was found in the media. Please upload a clear image or video containing visible faces.</p>
        </div>
      </div>
    );
  }

  return (
    <div className={`card result-card ${isFake ? 'is-fake' : 'is-real'}`}>
      <div className="card-header">
        <h3>Verification Result</h3>
        <span className="case-id-tag">{result.case_id}</span>
      </div>

      <div className="verdict-highlight">
        <div className="verdict-badge-row">
          <div className={`status-pill ${isFake ? 'pill-fake' : 'pill-real'}`}>
            {isFake ? <AlertTriangleIcon size={18} /> : <CheckIcon size={18} />}
            <span>{isFake ? 'Deepfake Detected' : 'Authentic Media'}</span>
          </div>
          <div className="confidence-label">
            <span className="conf-value">{result.confidence}%</span>
            <span className="conf-sub">Confidence</span>
          </div>
        </div>

        <div className="progress-track">
          <div
            className={`progress-bar ${isFake ? 'bar-fake' : 'bar-real'}`}
            style={{ width: `${result.confidence}%` }}
          />
        </div>
      </div>

      <div className="metrics-table">
        <div className="metric-row">
          <span className="metric-title">Classification</span>
          <span className="metric-data">{(result.analyzed_type || 'Media').toUpperCase()}</span>
        </div>
        <div className="metric-row">
          <span className="metric-title">Authentic Probability</span>
          <span className="metric-data">{result.score_real}%</span>
        </div>
        <div className="metric-row">
          <span className="metric-title">Manipulation Probability</span>
          <span className="metric-data">{result.score_fake}%</span>
        </div>
        <div className="metric-row">
          <span className="metric-title">Evidence Frames</span>
          <span className="metric-data">{result.evidence?.length || 0} extracted</span>
        </div>
      </div>

      <button className="btn-secondary btn-full" onClick={() => onOpenDossier(result)}>
        View Forensic Evidence & Report
      </button>
    </div>
  );
}
