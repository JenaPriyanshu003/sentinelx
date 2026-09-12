import { ShieldIcon } from '../common/Icons';
import { useAuth } from '../../context/AuthContext';

export default function Navbar({ activeView, onViewChange, onOpenAuth, onOpenActivity }) {
  const { user, isAuthenticated, logout } = useAuth();

  return (
    <nav className="header">
      <div
        className="header-logo"
        role="button"
        tabIndex={0}
        onClick={() => onViewChange('dashboard')}
        onKeyDown={(e) => e.key === 'Enter' && onViewChange('dashboard')}
      >
        <ShieldIcon size={26} />
        <span className="logo-title">SentinelX</span>
      </div>

      <div className="header-right">
        <div className="nav-tabs">
          <button
            className={`nav-tab ${activeView === 'dashboard' ? 'active' : ''}`}
            onClick={() => onViewChange('dashboard')}
          >
            Detection
          </button>
          <button
            className={`nav-tab ${activeView === 'forensics' ? 'active' : ''}`}
            onClick={() => onViewChange('forensics')}
          >
            Forensics Search
          </button>
        </div>

        <div className="nav-divider" />

        {isAuthenticated ? (
          <div className="user-controls">
            <span className="user-chip" title={user.email}>
              <span className="online-dot" />
              {user.name || user.email}
            </span>
            <button className="btn-secondary" onClick={onOpenActivity}>
              History
            </button>
            <button className="btn-ghost" onClick={logout}>
              Sign out
            </button>
          </div>
        ) : (
          <div className="auth-buttons">
            <button className="btn-secondary" onClick={() => onOpenAuth('login')}>
              Sign in
            </button>
            <button className="btn-primary" onClick={() => onOpenAuth('register')}>
              Get started
            </button>
          </div>
        )}
      </div>
    </nav>
  );
}
