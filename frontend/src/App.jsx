import { useState, useEffect, useCallback } from 'react';
import { AuthProvider, useAuth } from './context/AuthContext';
import api from './api/client';
import Navbar from './components/layout/Navbar';
import Footer from './components/layout/Footer';
import AuthModal from './components/auth/AuthModal';
import MediaUploader from './components/scanner/MediaUploader';
import AnalysisResultCard from './components/scanner/AnalysisResultCard';
import ForensicsHub from './components/forensics/ForensicsHub';
import InvestigationModal from './components/forensics/InvestigationModal';
import ActivityDrawer from './components/activity/ActivityDrawer';
import './App.css';

function MainApp() {
  const { user, isAuthenticated } = useAuth();

  // Navigation & Modal state
  const [activeView, setActiveView] = useState('dashboard');
  const [authModalMode, setAuthModalMode] = useState(null);
  const [isActivityOpen, setIsActivityOpen] = useState(false);
  const [investigatingScan, setInvestigatingScan] = useState(null);

  // Scanner state
  const [scanResult, setScanResult] = useState(null);
  const [scanLoading, setScanLoading] = useState(false);

  // History state
  const [history, setHistory] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);

  const loadHistory = useCallback(async () => {
    if (!isAuthenticated || !user?.email) {
      setHistory([]);
      return;
    }
    setHistoryLoading(true);
    try {
      const data = await api.getHistory(user.email);
      setHistory(Array.isArray(data) ? data : []);
    } catch (err) {
      console.error('[SentinelX] Error fetching history:', err);
    } finally {
      setHistoryLoading(false);
    }
  }, [isAuthenticated, user?.email]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const handleAnalysisComplete = async (file, isVideo) => {
    const result = await api.predictMedia(file, isVideo);
    setScanResult(result);
    if (isAuthenticated) {
      loadHistory();
    }
    return result;
  };

  return (
    <div className="app-container">
      {/* ── Modals & Drawers ── */}
      {authModalMode && (
        <AuthModal
          mode={authModalMode}
          onClose={() => setAuthModalMode(null)}
          onSwitchMode={(nextMode) => setAuthModalMode(nextMode)}
        />
      )}

      {investigatingScan && (
        <InvestigationModal
          scan={investigatingScan}
          onClose={() => setInvestigatingScan(null)}
        />
      )}

      <ActivityDrawer
        isOpen={isActivityOpen}
        onClose={() => setIsActivityOpen(false)}
        history={history}
        loading={historyLoading}
        onSelectScan={(scan) => setInvestigatingScan(scan)}
      />

      {/* ── Top Header Navigation ── */}
      <Navbar
        activeView={activeView}
        onViewChange={(view) => setActiveView(view)}
        onOpenAuth={(mode) => setAuthModalMode(mode)}
        onOpenActivity={() => setIsActivityOpen(true)}
      />

      {/* ── Main View Content ── */}
      <main className="content-container">
        {activeView === 'dashboard' ? (
          <div className="workspace-layout">
            <div className="workspace-header">
              <div>
                <h2>Media Verification</h2>
                <p>Upload an image or video to analyze facial authenticity and detect deepfakes.</p>
              </div>
            </div>

            <div className="operations-grid">
              <MediaUploader
                onAnalysisComplete={handleAnalysisComplete}
                loading={scanLoading}
                setLoading={setScanLoading}
              />
              <AnalysisResultCard
                result={scanResult}
                onOpenDossier={(scan) => setInvestigatingScan(scan)}
              />
            </div>
          </div>
        ) : (
          <ForensicsHub onSelectCase={(caseData) => setInvestigatingScan(caseData)} />
        )}
      </main>

      {/* ── Footer ── */}
      <Footer />
    </div>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <MainApp />
    </AuthProvider>
  );
}
