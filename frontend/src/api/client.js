/**
 * SentinelX Centralized API Client
 * Automatically resolves endpoint URLs, token headers, and errors.
 */

function getApiBaseUrl() {
  const custom = localStorage.getItem('sentinelx_api_url');
  if (custom) return custom.replace(/\/+$/, '');
  return (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
}

/**
 * Standard HTTP request wrapper.
 */
async function request(endpoint, options = {}) {
  const baseUrl = getApiBaseUrl();
  const url = `${baseUrl}${endpoint.startsWith('/') ? endpoint : `/${endpoint}`}`;
  const headers = { ...options.headers };

  // Attach JWT if available
  const storedUser = localStorage.getItem('sentinelx_user');
  if (storedUser) {
    try {
      const { token } = JSON.parse(storedUser);
      if (token && !headers['Authorization']) {
        headers['Authorization'] = `Bearer ${token}`;
      }
    } catch {
      // Ignore parse failure
    }
  }

  // Set default JSON Content-Type unless sending FormData
  if (!(options.body instanceof FormData) && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json';
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 25000);

  let response;
  try {
    response = await fetch(url, {
      ...options,
      headers,
      signal: controller.signal,
    });
  } catch (netErr) {
    clearTimeout(timeoutId);
    if (netErr.name === 'AbortError') {
      throw new Error('Verification request timed out. Please check that start_engine.bat is running.');
    }
    throw new Error(`Cannot connect to Neural Engine at ${baseUrl}. Ensure start_engine.bat is running.`);
  } finally {
    clearTimeout(timeoutId);
  }

  let data;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const errorMessage = data?.detail || data?.message || `Request failed with status ${response.status}`;
    const error = new Error(errorMessage);
    error.status = response.status;
    error.data = data;
    throw error;
  }

  return data;
}

export const api = {
  // Auth
  login: (credentials) =>
    request('/auth/login', {
      method: 'POST',
      body: JSON.stringify(credentials),
    }),

  register: (payload) =>
    request('/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getMe: () => request('/auth/me'),

  // Prediction
  predictMedia: (file, isVideo) => {
    const formData = new FormData();
    formData.append('file', file);
    const endpoint = isVideo ? '/predict/video' : '/predict/image';
    return request(endpoint, {
      method: 'POST',
      body: formData,
    });
  },

  // Forensics & History
  getHistory: (email) => {
    const param = email ? `?user_email=${encodeURIComponent(email)}` : '';
    return request(`/history${param}`);
  },

  getForensicsCase: (caseId) =>
    request(`/forensics/${encodeURIComponent(caseId)}`),

  // Health
  checkHealth: () => request('/'),
};

export default api;
