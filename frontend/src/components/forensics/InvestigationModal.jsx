import { useMemo, useEffect } from 'react';
import { CloseIcon } from '../common/Icons';

export default function InvestigationModal({ scan, onClose }) {
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  const caseId = scan?.case_id || 'SX-RECORD';
  const timestampString = scan?.timestamp
    ? new Date(scan.timestamp).toLocaleString()
    : 'N/A';

  const userEmail = scan?.user_email;
  const maskedInvestigator = useMemo(() => {
    if (!userEmail || !userEmail.includes('@')) return 'Anonymous User';
    const [name, domain] = userEmail.split('@');
    if (name.length <= 2) return `**@${domain}`;
    return `${name[0]}${'*'.repeat(name.length - 2)}${name[name.length - 1]}@${domain}`;
  }, [userEmail]);

  if (!scan) return null;

  const isFake = scan.prediction === 'Fake';

  return (
    <div className="modal-backdrop active" onClick={onClose}>
      <div className="modal-card dossier-dialog" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h3>Forensic Investigation Report</h3>
            <span className="modal-sub">Case ID: {caseId}</span>
          </div>
          <button className="icon-button print-hide" onClick={onClose} aria-label="Close">
            <CloseIcon size={18} />
          </button>
        </div>

        <div className="modal-body">
          {/* Metadata Grid */}
          <div className="dossier-meta-panel">
            <div className="meta-col">
              <span className="meta-label">Verdict</span>
              <span className={`verdict-text ${isFake ? 'text-danger' : 'text-success'}`}>
                {isFake ? 'Manipulated (Deepfake)' : 'Authentic'} ({scan.confidence}%)
              </span>
            </div>
            <div className="meta-col">
              <span className="meta-label">Media Type</span>
              <span>{(scan.analyzed_type || 'Media').toUpperCase()}</span>
            </div>
            <div className="meta-col">
              <span className="meta-label">Timestamp</span>
              <span>{timestampString}</span>
            </div>
            <div className="meta-col">
              <span className="meta-label">Uploaded By</span>
              <span>{maskedInvestigator}</span>
            </div>
          </div>

          {/* Rationale Section */}
          <div className={`rationale-card ${isFake ? 'rationale-danger' : 'rationale-success'}`}>
            <h4>Inference Summary</h4>
            <p>{scan.why || 'Standard biometric check completed.'}</p>
          </div>

          {/* Evidence Slides */}
          <div className="evidence-section">
            <h4>Extracted Visual Evidence</h4>
            <div className="evidence-grid">
              {scan.evidence && scan.evidence.length > 0 ? (
                scan.evidence.map((slide, index) => (
                  <div key={index} className="evidence-item">
                    <div className="evidence-image-wrapper">
                      <img src={slide.img} alt={slide.label} className="evidence-img" />
                    </div>
                    <div className="evidence-details">
                      <h5>{slide.label}</h5>
                      <p>{slide.description}</p>
                    </div>
                  </div>
                ))
              ) : (
                <div className="empty-evidence">
                  <p>No visual evidence slides attached to this scan profile.</p>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Action buttons */}
        <div className="modal-footer print-hide">
          <button className="btn-primary" onClick={() => window.print()}>
            Print / Save as PDF
          </button>
          <button className="btn-secondary" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
