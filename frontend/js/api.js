/**
 * API Service for communicating with the Flask backend.
 * Handles fetch() requests, error formatting, and endpoint URLs.
 */

// Determine API Base URL dynamically:
// If served from Flask server (e.g. port 5000), use relative origin or window.location.origin.
// If served as static file or different dev server, fallback to Flask default http://127.0.0.1:5000.
export const API_BASE_URL = (() => {
  if (typeof window !== 'undefined' && window.location.protocol.startsWith('http')) {
    // If running on Flask port 5000, use origin
    if (window.location.port === '5000') {
      return window.location.origin;
    }
  }
  return 'http://127.0.0.1:5000';
})();

/**
 * Checks backend health status.
 * @returns {Promise<{status: string, service: string}>}
 */
export async function checkHealth() {
  const response = await fetch(`${API_BASE_URL}/api/health`);
  if (!response.ok) {
    throw new Error(`Health check failed with status: ${response.status}`);
  }
  return await response.json();
}

/**
 * Dynamically fetches the list of available Indian states from the indexed policy corpus.
 * @returns {Promise<string[]>}
 */
export async function fetchStates() {
  try {
    const response = await fetch(`${API_BASE_URL}/api/states`);
    if (!response.ok) {
      throw new Error(`Failed to load states: ${response.statusText} (${response.status})`);
    }
    const data = await response.json();
    return data.states || [];
  } catch (error) {
    console.error('Error fetching states from Flask API:', error);
    throw new Error(
      'Unable to connect to the policy database. Please ensure the Flask backend is running at ' +
        API_BASE_URL
    );
  }
}

/**
 * Sends current water scenario parameters to generate evidence-based policy recommendations.
 * @param {Object} situation - The 7 water situation indicators
 * @returns {Promise<Object>} RecommendationResponse payload
 */
export async function fetchRecommendations(situation) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/recommend`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(situation),
    });
  } catch (networkError) {
    console.error('Network error calling Flask /api/recommend:', networkError);
    throw new Error(
      'Unable to reach the recommendation server. Please check your network or ensure the Flask backend is active on ' +
        API_BASE_URL
    );
  }

  if (!response.ok) {
    if (response.status === 422) {
      const errorData = await response.json().catch(() => null);
      const detailMsg = errorData?.detail
        ? Array.isArray(errorData.detail)
          ? errorData.detail.map((d) => d.msg || JSON.stringify(d)).join(', ')
          : String(errorData.detail)
        : 'Invalid situation parameters provided.';
      throw new Error(`Validation Error (422): ${detailMsg}`);
    }

    if (response.status === 500) {
      throw new Error('Server Error (500): The recommendation engine encountered an unexpected internal error.');
    }

    throw new Error(`Recommendation request failed with status: ${response.status} ${response.statusText}`);
  }

  const data = await response.json();
  return data;
}
