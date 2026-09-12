import { useState, useRef, useCallback } from 'react';
import { UploadIcon } from '../common/Icons';

export default function MediaUploader({ onAnalysisComplete, loading, setLoading }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [isVideo, setIsVideo] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState(null);

  const fileInputRef = useRef(null);

  const processFile = useCallback((selectedFile) => {
    if (!selectedFile) return;

    const isImg = selectedFile.type.startsWith('image/');
    const isVid = selectedFile.type.startsWith('video/');

    if (!isImg && !isVid) {
      setError('Please provide a valid image (PNG, JPG, WebP) or video (MP4, WebM).');
      return;
    }

    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(selectedFile);
    setIsVideo(isVid);
    setPreview(URL.createObjectURL(selectedFile));
    setError(null);
  }, [preview]);

  const handleDrag = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      processFile(e.dataTransfer.files[0]);
    }
  }, [processFile]);

  const handleExecuteAnalysis = async () => {
    if (!file || loading) return;
    setLoading(true);
    setError(null);

    try {
      await onAnalysisComplete(file, isVideo);
    } catch (err) {
      setError(err.message || 'Analysis failed. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    if (preview) URL.revokeObjectURL(preview);
    setFile(null);
    setPreview(null);
    setIsVideo(false);
    setError(null);
  };

  return (
    <div className="card uploader-card">
      <div className="card-header">
        <h3>Input Media</h3>
        {file && <span className="file-info-chip">{file.name}</span>}
      </div>

      {!preview ? (
        <div
          className={`drop-area ${dragActive ? 'drag-active' : ''}`}
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === 'Enter' && fileInputRef.current?.click()}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*,video/*"
            onChange={(e) => e.target.files?.[0] && processFile(e.target.files[0])}
            style={{ display: 'none' }}
          />
          <div className="upload-icon-circle">
            <UploadIcon size={24} />
          </div>
          <h4>Drop an image or video here</h4>
          <p className="upload-hint">or click to choose from your computer</p>
          <span className="supported-formats">PNG, JPG, WebP, MP4 up to 50MB</span>
        </div>
      ) : (
        <div className="preview-layout">
          <div className="preview-viewport">
            {isVideo ? (
              <video src={preview} controls className="media-element" />
            ) : (
              <img src={preview} alt="Upload preview" className="media-element" />
            )}

            {loading && (
              <div className="loading-curtain">
                <div className="spinner" />
                <span>Running neural verification...</span>
              </div>
            )}
          </div>

          <div className="action-row">
            <button
              className="btn-primary btn-large"
              onClick={handleExecuteAnalysis}
              disabled={loading}
            >
              {loading ? 'Analyzing...' : 'Analyze Media'}
            </button>
            <button
              className="btn-secondary"
              onClick={handleReset}
              disabled={loading}
            >
              Remove
            </button>
          </div>
        </div>
      )}

      {error && <div className="error-box">{error}</div>}
    </div>
  );
}
