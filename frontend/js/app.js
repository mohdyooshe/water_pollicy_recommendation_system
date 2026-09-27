/**
 * Water Policy Analyzer — Frontend Application Logic
 * Pure Vanilla JavaScript controlling state, DOM updates, event listeners, and API interactions.
 */

import { checkHealth, fetchStates, fetchRecommendations } from './api.js';

// ==============================================================================
// PRESETS & INITIAL STATE
// ==============================================================================
const INITIAL_SITUATION = {
  state: 'Maharashtra',
  season: 'SUMMER',
  water_availability: 'Low',
  reservoir_level: '25%',
  rainfall_status: 'Below Normal',
  shortage_severity: 'Severe',
  primary_water_demand: 'DRINKING_WATER',
};

const PRESET_SCENARIOS = [
  {
    label: 'Maharashtra Severe',
    data: {
      state: 'Maharashtra',
      season: 'SUMMER',
      water_availability: 'Low',
      reservoir_level: '25%',
      rainfall_status: 'Below Normal',
      shortage_severity: 'Severe',
      primary_water_demand: 'DRINKING_WATER',
    },
  },
  {
    label: 'Maharashtra Normal',
    data: {
      state: 'Maharashtra',
      season: 'MONSOON',
      water_availability: 'High',
      reservoir_level: '80%',
      rainfall_status: 'Above Normal',
      shortage_severity: 'None',
      primary_water_demand: 'MIXED',
    },
  },
  {
    label: 'Tamil Nadu Mild',
    data: {
      state: 'Tamil Nadu',
      season: 'POST_MONSOON',
      water_availability: 'Normal',
      reservoir_level: '50%',
      rainfall_status: 'Normal',
      shortage_severity: 'Mild',
      primary_water_demand: 'AGRICULTURE',
    },
  },
  {
    label: 'Karnataka Moderate',
    data: {
      state: 'Karnataka',
      season: 'WINTER',
      water_availability: 'Low',
      reservoir_level: '45%',
      rainfall_status: 'Below Normal',
      shortage_severity: 'Moderate',
      primary_water_demand: 'AGRICULTURE',
    },
  },
  {
    label: 'Rajasthan Severe',
    data: {
      state: 'Rajasthan',
      season: 'SUMMER',
      water_availability: 'Very Low',
      reservoir_level: '18%',
      rainfall_status: 'Severe Deficit',
      shortage_severity: 'Severe',
      primary_water_demand: 'DRINKING_WATER',
    },
  },
];

// App State
const state = {
  availableStates: [],
  situation: { ...INITIAL_SITUATION },
  isLoading: false,
  error: null,
  result: null,
  backendConnected: null,
  evidenceFilter: 'ALL', // 'ALL' | 'PRIMARY' | 'SECONDARY'
};

// ==============================================================================
// SVG ICONS DICTIONARY (Lucide-matching inline SVGs)
// ==============================================================================
const ICONS = {
  droplets: `<svg class="icon" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 16.3c2.2 0 4-1.83 4-4.05 0-1.16-.57-2.26-1.71-3.19S7.29 6.75 7 5.3c-.29 1.45-1.14 2.84-2.29 3.76S3 11.1 3 12.25c0 2.22 1.8 4.05 4 4.05z"/><path d="M12.56 6.6A10.97 10.97 0 0 0 14 3.02c.5 2.5 2 4.9 4 6.5s3 3.5 3 5.5a6.98 6.98 0 0 1-11.91 4.97"/></svg>`,
  activity: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>`,
  layers: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>`,
  bookOpen: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>`,
  bookOpenLg: `<svg class="icon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>`,
  sparkles: `<svg class="icon" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/></svg>`,
  search: `<svg class="icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>`,
  searchLg: `<svg class="icon" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>`,
  database: `<svg class="icon spin" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/></svg>`,
  mapPin: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/></svg>`,
  calendar: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="18" x="3" y="4" rx="2" ry="2"/><line x1="16" x2="16" y1="2" y2="6"/><line x1="8" x2="8" y1="2" y2="6"/><line x1="3" x2="21" y1="10" y2="10"/></svg>`,
  droplet: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/></svg>`,
  gauge: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/></svg>`,
  cloudRain: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/><path d="M16 14v6"/><path d="M8 14v6"/><path d="M12 16v6"/></svg>`,
  alertCircle: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/></svg>`,
  alertTriangle: `<svg class="icon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" x2="12" y1="9" y2="13"/><line x1="12" x2="12.01" y1="17" y2="17"/></svg>`,
  target: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>`,
  zap: `<svg class="icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>`,
  trendingUp: `<svg class="icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>`,
  shieldAlert: `<svg class="icon" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/></svg>`,
  shield: `<svg class="icon" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>`,
  shieldCheck: `<svg class="icon" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>`,
  clock: `<svg class="icon" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>`,
  award: `<svg class="icon" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="7"/><polyline points="8.21 13.89 7 23 12 20 17 23 15.79 13.88"/></svg>`,
  fileText: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/><line x1="16" x2="8" y1="13" y2="13"/><line x1="16" x2="8" y1="17" y2="17"/><line x1="10" x2="8" y1="9" y2="9"/></svg>`,
  checkCircle2: `<svg class="icon" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>`,
  globe: `<svg class="icon" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="2" x2="22" y1="12" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>`,
  quote: `<svg class="icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 21c3 0 7-1 7-8V5c0-1.25-.756-2.017-2-2H4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2 1 0 1 0 1 1v1c0 1-1 2-2 2s-1 .008-1 1.031V20c0 1 0 1 1 1z"/><path d="M15 21c3 0 7-1 7-8V5c0-1.25-.757-2.017-2-2h-4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2 1 0 1 0 1 1v1c0 1-1 2-2 2s-1 .008-1 1.031V20c0 1 0 1 1 1z"/></svg>`,
  info: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="16" y2="12"/><line x1="12" x2="12.01" y1="8" y2="8"/></svg>`,
  refreshCw: `<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/></svg>`,
};

// ==============================================================================
// HELPER FORMATTING FUNCTIONS
// ==============================================================================
function formatActionName(actionKey) {
  if (!actionKey) return '';
  return actionKey
    .replace(/_/g, ' ')
    .toLowerCase()
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

function formatDemand(demand) {
  if (!demand) return 'Mixed';
  return demand.replace(/_/g, ' ').toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
}

function formatSeason(season) {
  if (!season) return 'Summer';
  return season.replace(/_/g, ' ').toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
}

function getSeverityBadgeClass(severity) {
  switch (severity?.toUpperCase()) {
    case 'CRITICAL':
      return 'badge-critical';
    case 'HIGH':
      return 'badge-high';
    case 'MODERATE':
      return 'badge-moderate';
    case 'LOW':
    default:
      return 'badge-low';
  }
}

function getQualityBadgeClass(quality) {
  switch (quality?.toUpperCase()) {
    case 'STRONG':
      return 'badge-quality-strong';
    case 'MODERATE':
      return 'badge-quality-moderate';
    case 'WEAK':
      return 'badge-quality-weak';
    default:
      return 'badge-quality-insufficient';
  }
}

// ==============================================================================
// DOM ELEMENT SELECTION
// ==============================================================================
const elements = {
  statusBadge: document.getElementById('status-badge'),
  statusText: document.getElementById('status-text'),
  presetsContainer: document.getElementById('presets-container'),
  situationForm: document.getElementById('situation-form'),
  stateSelect: document.getElementById('state-select'),
  seasonSelect: document.getElementById('season-select'),
  waterAvailSelect: document.getElementById('water-availability-select'),
  rainfallSelect: document.getElementById('rainfall-status-select'),
  severitySelect: document.getElementById('shortage-severity-select'),
  demandSelect: document.getElementById('primary-demand-select'),
  reservoirSlider: document.getElementById('reservoir-slider'),
  reservoirBadge: document.getElementById('reservoir-badge'),
  submitBtn: document.getElementById('submit-btn'),
  submitBtnText: document.getElementById('submit-btn-text'),
  submitBtnIcon: document.getElementById('submit-btn-icon'),
  loadingState: document.getElementById('loading-state'),
  errorState: document.getElementById('error-state'),
  errorMessage: document.getElementById('error-message'),
  retryBtn: document.getElementById('retry-btn'),
  resultsContainer: document.getElementById('results-container'),
  situationSummary: document.getElementById('situation-summary'),
  normalConditionsCard: document.getElementById('normal-conditions-card'),
  timeframeSections: document.getElementById('timeframe-sections'),
  evidenceSection: document.getElementById('evidence-section'),
  disclaimerCard: document.getElementById('disclaimer-card'),
  disclaimerText: document.getElementById('disclaimer-text'),
};

// ==============================================================================
// STATE UPDATE & FORM BINDING
// ==============================================================================
function updateBackendStatus(connected) {
  state.backendConnected = connected;
  elements.statusBadge.className = 'status-badge';

  if (connected === true) {
    elements.statusBadge.classList.add('connected');
    elements.statusBadge.innerHTML = `<span class="pulse-indicator text-emerald-500">${ICONS.activity}</span><span>API Connected</span>`;
  } else if (connected === false) {
    elements.statusBadge.classList.add('offline');
    elements.statusBadge.innerHTML = `<span class="text-rose-600">${ICONS.activity}</span><span>API Offline</span>`;
  } else {
    elements.statusBadge.classList.add('connecting');
    elements.statusBadge.innerHTML = `<span class="text-slate-400">${ICONS.activity}</span><span>Connecting...</span>`;
  }
}

function updateSeveritySelectClass(severityValue) {
  elements.severitySelect.classList.remove('severity-severe', 'severity-moderate', 'severity-mild', 'severity-none');
  switch (severityValue) {
    case 'Severe':
      elements.severitySelect.classList.add('severity-severe');
      break;
    case 'Moderate':
      elements.severitySelect.classList.add('severity-moderate');
      break;
    case 'Mild':
      elements.severitySelect.classList.add('severity-mild');
      break;
    default:
      elements.severitySelect.classList.add('severity-none');
      break;
  }
}

function updateReservoirUI(percentValue) {
  const num = parseInt(String(percentValue).replace('%', ''), 10) || 50;
  elements.reservoirSlider.value = num;
  elements.reservoirBadge.textContent = `Reservoir Level: ${num}%`;

  elements.reservoirBadge.classList.remove('critical', 'moderate', 'adequate');
  if (num <= 25) {
    elements.reservoirBadge.classList.add('critical');
  } else if (num <= 50) {
    elements.reservoirBadge.classList.add('moderate');
  } else {
    elements.reservoirBadge.classList.add('adequate');
  }
}

function syncFormWithState() {
  elements.stateSelect.value = state.situation.state;
  elements.seasonSelect.value = state.situation.season;
  elements.waterAvailSelect.value = state.situation.water_availability;
  elements.rainfallSelect.value = state.situation.rainfall_status;
  elements.severitySelect.value = state.situation.shortage_severity;
  elements.demandSelect.value = state.situation.primary_water_demand;

  updateSeveritySelectClass(state.situation.shortage_severity);
  updateReservoirUI(state.situation.reservoir_level);
}

function applyPreset(presetData) {
  state.situation = { ...presetData };
  syncFormWithState();
}

function renderPresets() {
  elements.presetsContainer.innerHTML = '';
  PRESET_SCENARIOS.forEach((preset) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'preset-btn';
    btn.textContent = preset.label;
    btn.addEventListener('click', () => applyPreset(preset.data));
    elements.presetsContainer.appendChild(btn);
  });
}

function renderStatesOptions(states) {
  elements.stateSelect.innerHTML = '';
  states.forEach((st) => {
    const opt = document.createElement('option');
    opt.value = st;
    opt.textContent = st;
    if (st === state.situation.state) opt.selected = true;
    elements.stateSelect.appendChild(opt);
  });
}

// ==============================================================================
// RENDERING FUNCTIONS
// ==============================================================================
function renderSituationSummary(situation, status) {
  const isSevere = situation.shortage_severity === 'Severe';
  const isModerate = situation.shortage_severity === 'Moderate';
  const isMild = situation.shortage_severity === 'Mild';

  const pillClass = isSevere
    ? 'severe'
    : isModerate
    ? 'moderate'
    : isMild
    ? 'mild'
    : 'none';

  const statusLabel =
    status === 'NORMAL_CONDITIONS' ? 'Normal Baseline' : `${situation.shortage_severity} Shortage`;

  const sevColorClass = isSevere
    ? 'text-red-700'
    : isModerate
    ? 'text-amber-800'
    : isMild
    ? 'text-sky-800'
    : 'text-emerald-700';

  elements.situationSummary.innerHTML = `
    <div class="summary-header">
      <div class="summary-title-wrap">
        <span class="summary-tag">ANALYSIS RESULT</span>
        <span style="color: var(--slate-300);">|</span>
        <h3 class="summary-title">${situation.state} Policy Evaluation</h3>
      </div>
      <span class="severity-pill ${pillClass}">
        ${statusLabel}
      </span>
    </div>

    <div class="summary-grid">
      <div class="summary-item">
        <div class="summary-item-header">
          <span style="color: var(--sky-600);">${ICONS.mapPin}</span>
          <span>State</span>
        </div>
        <div class="summary-item-val">${situation.state}</div>
      </div>

      <div class="summary-item">
        <div class="summary-item-header">
          <span style="color: var(--sky-600);">${ICONS.calendar}</span>
          <span>Season</span>
        </div>
        <div class="summary-item-val">${formatSeason(situation.season)}</div>
      </div>

      <div class="summary-item">
        <div class="summary-item-header">
          <span style="color: var(--sky-600);">${ICONS.droplet}</span>
          <span>Availability</span>
        </div>
        <div class="summary-item-val">${situation.water_availability}</div>
      </div>

      <div class="summary-item">
        <div class="summary-item-header">
          <span style="color: var(--sky-600);">${ICONS.gauge}</span>
          <span>Reservoir</span>
        </div>
        <div class="summary-item-val">${situation.reservoir_level}</div>
      </div>

      <div class="summary-item">
        <div class="summary-item-header">
          <span style="color: var(--sky-600);">${ICONS.cloudRain}</span>
          <span>Rainfall</span>
        </div>
        <div class="summary-item-val">${situation.rainfall_status}</div>
      </div>

      <div class="summary-item">
        <div class="summary-item-header">
          <span style="color: ${isSevere ? 'var(--red-600)' : isModerate ? 'var(--amber-600)' : 'var(--emerald-600)'};">${ICONS.alertCircle}</span>
          <span>Severity</span>
        </div>
        <div class="summary-item-val" style="color: ${isSevere ? 'var(--red-700)' : isModerate ? 'var(--amber-800)' : 'var(--emerald-700)'};">${situation.shortage_severity}</div>
      </div>

      <div class="summary-item" style="grid-column: span 2;">
        <div class="summary-item-header">
          <span style="color: var(--sky-600);">${ICONS.target}</span>
          <span>Demand Focus</span>
        </div>
        <div class="summary-item-val">${formatDemand(situation.primary_water_demand)}</div>
      </div>
    </div>
  `;
}

function renderNormalConditions(result) {
  const recsHtml =
    result.recommendations && result.recommendations.length > 0
      ? `
      <div style="margin-top: 1.25rem; padding-top: 1rem; border-top: 1px solid rgba(167, 243, 208, 0.8);">
        <div style="display: flex; align-items: center; gap: 0.375rem; font-size: 0.75rem; font-weight: 700; color: var(--emerald-900); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.75rem;">
          <span style="color: var(--emerald-600);">${ICONS.info}</span>
          <span>Routine Baseline Water Management Measures:</span>
        </div>
        <div class="cards-stack">
          ${result.recommendations.map(renderRecommendationCard).join('')}
        </div>
      </div>
    `
      : '';

  elements.normalConditionsCard.innerHTML = `
    <div class="normal-card">
      <div class="normal-header">
        <div class="normal-icon-box">
          ${ICONS.shieldCheck}
        </div>
        <div>
          <div style="display: flex; align-items: center; gap: 0.5rem;">
            <h3 class="normal-title">NORMAL WATER CONDITIONS</h3>
            <span class="normal-badge">No Rationing Active</span>
          </div>
          <p class="normal-message">${result.message || 'No rationing recommendation was triggered.'}</p>
          <p class="normal-explanation">
            The hydrological indicators for ${result.situation.state} reflect adequate water availability and satisfactory reservoir storage.
            Under statutory water policy rules, emergency rationing quotas, agricultural canal curtailment, and industrial water restrictions are neither required nor authorized.
          </p>
        </div>
      </div>
      ${recsHtml}
    </div>
  `;
}

function renderRecommendationCard(rec) {
  const sevClass = getSeverityBadgeClass(rec.severity);
  const qualClass = getQualityBadgeClass(rec.evidence_quality);

  const docsHtml =
    rec.supporting_documents && rec.supporting_documents.length > 0
      ? `
      <div class="rec-docs-footer">
        <span style="color: var(--slate-400); margin-top: 0.125rem;">${ICONS.fileText}</span>
        <div>
          <span style="font-weight: 600; color: var(--slate-700);">Supporting Documents (${rec.evidence_count} clause${rec.evidence_count !== 1 ? 's' : ''}): </span>
          <span class="doc-list-text">${rec.supporting_documents.join(', ')}</span>
        </div>
      </div>
    `
      : '';

  return `
    <div class="rec-card">
      <div class="rec-card-top">
        <div>
          <span class="rec-action-label">RECOMMENDED POLICY ACTION</span>
          <h4 class="rec-action-title">${formatActionName(rec.action)}</h4>
        </div>
        <div class="rec-badges-wrap">
          <span class="badge ${sevClass}">
            ${ICONS.shieldAlert}
            <span>Severity: ${rec.severity}</span>
          </span>
          <span class="badge badge-timeframe">
            ${ICONS.clock}
            <span>Timeframe: ${rec.timeframe.replace('_', ' ')}</span>
          </span>
          <span class="badge ${qualClass}">
            ${ICONS.award}
            <span>Evidence: ${rec.evidence_quality}</span>
          </span>
        </div>
      </div>

      <div class="rec-body">
        <p class="rec-measure-text">
          <strong style="color: var(--slate-900); font-weight: 600;">Policy Measure: </strong>
          ${rec.policy_measure}
        </p>
      </div>

      ${docsHtml}
    </div>
  `;
}

function renderTimeframeSections(recommendations) {
  if (!recommendations || recommendations.length === 0) {
    elements.timeframeSections.innerHTML = '';
    return;
  }

  const immediate = recommendations.filter((r) => r.timeframe.toUpperCase() === 'IMMEDIATE');
  const shortTerm = recommendations.filter((r) => r.timeframe.toUpperCase() === 'SHORT_TERM');
  const longTerm = recommendations.filter((r) => r.timeframe.toUpperCase() === 'LONG_TERM');

  let html = '';

  // 1. Immediate Actions
  if (immediate.length > 0) {
    html += `
      <section class="timeframe-group">
        <div class="timeframe-header immediate">
          <div class="timeframe-icon-box immediate">${ICONS.zap}</div>
          <h3 class="timeframe-title immediate">IMMEDIATE ACTIONS (${immediate.length})</h3>
          <span class="timeframe-desc immediate">Emergency interventions requiring immediate notification and enforcement</span>
        </div>
        <div class="cards-stack">
          ${immediate.map(renderRecommendationCard).join('')}
        </div>
      </section>
    `;
  }

  // 2. Short-Term Measures
  if (shortTerm.length > 0) {
    html += `
      <section class="timeframe-group">
        <div class="timeframe-header short-term">
          <div class="timeframe-icon-box short-term">${ICONS.calendar}</div>
          <h3 class="timeframe-title short-term">SHORT-TERM MEASURES (${shortTerm.length})</h3>
          <span class="timeframe-desc short-term">Seasonal adjustments, quota regulations, and water-use auditing</span>
        </div>
        <div class="cards-stack">
          ${shortTerm.map(renderRecommendationCard).join('')}
        </div>
      </section>
    `;
  }

  // 3. Long-Term Measures
  if (longTerm.length > 0) {
    html += `
      <section class="timeframe-group">
        <div class="timeframe-header long-term">
          <div class="timeframe-icon-box long-term">${ICONS.trendingUp}</div>
          <h3 class="timeframe-title long-term">LONG-TERM MEASURES (${longTerm.length})</h3>
          <span class="timeframe-desc long-term">Structural resilience, wastewater recycling, and watershed conservation</span>
        </div>
        <div class="cards-stack">
          ${longTerm.map(renderRecommendationCard).join('')}
        </div>
      </section>
    `;
  }

  elements.timeframeSections.innerHTML = html;
}

function renderEvidenceCard(ev, userState) {
  const isPrimary = ev.evidence_type.toUpperCase() === 'PRIMARY';
  const cardClass = isPrimary ? 'primary' : 'secondary';
  const badgeClass = isPrimary ? 'badge-primary-evidence' : 'badge-secondary-evidence';
  const badgeIcon = isPrimary ? ICONS.checkCircle2 : ICONS.globe;
  const badgeText = isPrimary ? 'PRIMARY EVIDENCE' : 'SECONDARY EVIDENCE';

  const contextCallout = isPrimary
    ? `<div class="evidence-context-callout"><p class="callout-primary"><span style="color: var(--blue-600);">${ICONS.checkCircle2}</span> Direct statutory precedent enacted by ${ev.state}.</p></div>`
    : `<div class="evidence-context-callout"><p class="callout-secondary"><span style="color: var(--slate-500);">${ICONS.globe}</span> Cross-state comparative precedent from ${ev.state} (evaluated for ${userState}).</p></div>`;

  return `
    <div class="evidence-card ${cardClass}">
      <div class="evidence-top">
        <div class="evidence-meta-left">
          <span class="${badgeClass}">
            ${badgeIcon}
            <span>${badgeText}</span>
          </span>
          <div style="display: flex; align-items: center; gap: 0.25rem; font-size: 0.75rem; color: var(--slate-600); font-weight: 500;">
            <span style="color: var(--slate-400);">${ICONS.mapPin}</span>
            <span>Jurisdiction: <strong style="color: var(--slate-800);">${ev.state}</strong></span>
          </div>
          <span style="color: var(--slate-300);">•</span>
          <div style="display: flex; align-items: center; gap: 0.25rem; font-size: 0.75rem; color: var(--slate-600); font-family: monospace;">
            <span style="color: var(--slate-400);">${ICONS.fileText}</span>
            <span>${ev.document}</span>
          </div>
        </div>

        <div>
          <span class="score-badge">
            Composite Relevance: <strong class="score-num">${Number(ev.score).toFixed(4)}</strong>
          </span>
        </div>
      </div>

      ${contextCallout}

      <div class="evidence-tags-row">
        <span class="tag-badge">Action: ${ev.action.replace(/_/g, ' ')}</span>
        <span class="tag-badge" style="display: inline-flex; align-items: center; gap: 0.25rem;">
          <span style="color: var(--slate-500);">${ICONS.shield}</span>
          Severity: ${ev.severity}
        </span>
        <span class="tag-badge">Timeframe: ${ev.timeframe.replace('_', ' ')}</span>
      </div>

      <div class="clause-quote-box">
        <span style="color: var(--sky-500); margin-top: 0.125rem;">${ICONS.quote}</span>
        <div>
          <span style="font-weight: 600; color: var(--slate-900); display: block; margin-bottom: 0.125rem;">Policy Clause:</span>
          <span class="clause-text">&ldquo;${ev.clause}&rdquo;</span>
        </div>
      </div>
    </div>
  `;
}

function renderEvidenceSection(evidenceList, userState, activeFilter) {
  if (!evidenceList || evidenceList.length === 0) {
    elements.evidenceSection.innerHTML = '';
    return;
  }

  const primaryCount = evidenceList.filter((e) => e.evidence_type.toUpperCase() === 'PRIMARY').length;
  const secondaryCount = evidenceList.filter((e) => e.evidence_type.toUpperCase() === 'SECONDARY').length;

  const filteredEvidence = evidenceList.filter((e) => {
    if (activeFilter === 'PRIMARY') return e.evidence_type.toUpperCase() === 'PRIMARY';
    if (activeFilter === 'SECONDARY') return e.evidence_type.toUpperCase() === 'SECONDARY';
    return true;
  });

  elements.evidenceSection.innerHTML = `
    <div class="card" style="margin-top: 1.5rem;">
      <div class="evidence-section-header">
        <div>
          <div class="evidence-title-group">
            <span style="color: var(--sky-700);">${ICONS.bookOpenLg}</span>
            <h3 class="evidence-title">HISTORICAL POLICY EVIDENCE</h3>
            <span class="evidence-count-badge">${evidenceList.length} Clauses Retrieved</span>
          </div>
          <p style="font-size: 0.75rem; color: var(--slate-500); margin-top: 0.25rem;">
            Semantic excerpts retrieved from indexed government enactments. Primary evidence represents ${userState}’s own statutes; Secondary evidence represents comparative precedents from other states.
          </p>
        </div>

        <div class="filter-pills-bar">
          <button type="button" class="filter-btn ${activeFilter === 'ALL' ? 'active-all' : ''}" data-filter="ALL">
            All (${evidenceList.length})
          </button>
          <button type="button" class="filter-btn ${activeFilter === 'PRIMARY' ? 'active-primary' : ''}" data-filter="PRIMARY">
            ${ICONS.checkCircle2} Primary (${primaryCount})
          </button>
          <button type="button" class="filter-btn ${activeFilter === 'SECONDARY' ? 'active-secondary' : ''}" data-filter="SECONDARY">
            ${ICONS.globe} Secondary (${secondaryCount})
          </button>
        </div>
      </div>

      <div class="cards-stack">
        ${filteredEvidence.map((ev) => renderEvidenceCard(ev, userState)).join('')}
      </div>
    </div>
  `;

  // Bind filter button listeners
  const filterButtons = elements.evidenceSection.querySelectorAll('.filter-btn');
  filterButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.evidenceFilter = btn.dataset.filter;
      renderEvidenceSection(evidenceList, userState, state.evidenceFilter);
    });
  });
}

function renderResults(result) {
  elements.resultsContainer.classList.remove('hidden');

  // Render situation summary
  renderSituationSummary(result.situation, result.status);

  // Check if normal baseline
  const isNormal =
    result.status === 'NORMAL_CONDITIONS' || result.situation.shortage_severity === 'None';

  if (isNormal) {
    elements.normalConditionsCard.classList.remove('hidden');
    elements.timeframeSections.classList.add('hidden');
    renderNormalConditions(result);
  } else {
    elements.normalConditionsCard.classList.add('hidden');
    elements.timeframeSections.classList.remove('hidden');
    renderTimeframeSections(result.recommendations);
  }

  // Render evidence
  renderEvidenceSection(result.evidence, result.situation.state, state.evidenceFilter);

  // Disclaimer
  if (result.disclaimer) {
    elements.disclaimerCard.classList.remove('hidden');
    elements.disclaimerText.textContent = result.disclaimer;
  } else {
    elements.disclaimerCard.classList.add('hidden');
  }
}

// ==============================================================================
// FORM ACTION: ANALYZE WATER SITUATION
// ==============================================================================
async function handleAnalyze(e) {
  if (e) e.preventDefault();

  state.isLoading = true;
  state.error = null;

  // UI state: loading
  elements.loadingState.classList.remove('hidden');
  elements.errorState.classList.add('hidden');
  elements.resultsContainer.classList.add('hidden');

  elements.submitBtn.disabled = true;
  elements.submitBtnText.textContent = 'Analyzing Water Situation...';
  elements.submitBtnIcon.innerHTML = `
    <svg class="icon spin" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="4">
      <circle opacity="0.25" cx="12" cy="12" r="10" stroke="currentColor"></circle>
      <path opacity="0.75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
    </svg>
  `;

  try {
    const response = await fetchRecommendations(state.situation);
    state.result = response;
    updateBackendStatus(true);
    renderResults(response);
  } catch (err) {
    console.error('Error in handleAnalyze:', err);
    state.error = err.message || 'An unexpected error occurred while analyzing the water situation.';
    elements.errorMessage.textContent = state.error;
    elements.errorState.classList.remove('hidden');
    state.result = null;
  } finally {
    state.isLoading = false;
    elements.loadingState.classList.add('hidden');
    elements.submitBtn.disabled = false;
    elements.submitBtnText.textContent = 'ANALYZE WATER SITUATION';
    elements.submitBtnIcon.innerHTML = ICONS.search;
  }
}

// ==============================================================================
// INITIALIZATION
// ==============================================================================
async function initializeApp() {
  renderPresets();
  syncFormWithState();

  // Setup form event listeners
  elements.stateSelect.addEventListener('change', (e) => {
    state.situation.state = e.target.value;
  });

  elements.seasonSelect.addEventListener('change', (e) => {
    state.situation.season = e.target.value;
  });

  elements.waterAvailSelect.addEventListener('change', (e) => {
    state.situation.water_availability = e.target.value;
  });

  elements.rainfallSelect.addEventListener('change', (e) => {
    state.situation.rainfall_status = e.target.value;
  });

  elements.severitySelect.addEventListener('change', (e) => {
    state.situation.shortage_severity = e.target.value;
    updateSeveritySelectClass(e.target.value);
  });

  elements.demandSelect.addEventListener('change', (e) => {
    state.situation.primary_water_demand = e.target.value;
  });

  elements.reservoirSlider.addEventListener('input', (e) => {
    const val = `${e.target.value}%`;
    state.situation.reservoir_level = val;
    updateReservoirUI(val);
  });

  elements.situationForm.addEventListener('submit', handleAnalyze);

  elements.retryBtn.addEventListener('click', () => {
    handleAnalyze();
  });

  // Perform backend connectivity check and dynamic states load
  try {
    await checkHealth();
    updateBackendStatus(true);
  } catch (err) {
    console.warn('Backend health check failed on mount:', err);
    updateBackendStatus(false);
  }

  try {
    const states = await fetchStates();
    if (states && states.length > 0) {
      state.availableStates = states;
      renderStatesOptions(states);
      if (!states.includes(state.situation.state)) {
        state.situation.state = states[0];
        elements.stateSelect.value = states[0];
      }
    }
  } catch (err) {
    console.warn('Could not load states dynamically:', err);
    if (!state.error && state.backendConnected === false) {
      elements.errorMessage.textContent = err.message;
      elements.errorState.classList.remove('hidden');
    }
  }
}

// Start application when DOM is ready
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initializeApp);
} else {
  initializeApp();
}
