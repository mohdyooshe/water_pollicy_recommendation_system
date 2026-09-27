# Water Policy Analyzer — Frontend

Pure HTML5, CSS3, and modern Vanilla JavaScript single-page application for the NLP-based Water Rationing Policy Recommendation System.

## Architecture

- **`index.html`**: Semantic single-page HTML5 markup with accessible forms, sliders, recommendation containers, and evidence sections.
- **`css/style.css`**: Pure CSS design system featuring tailored typography, responsive multi-column grids, custom sliders, and severity color palettes (Critical/High/Moderate/Low).
- **`js/api.js`**: Native ES6 `fetch()` API client communicating asynchronously with the Flask backend.
- **`js/app.js`**: Client-side state manager, event listeners, dynamic DOM generation, preset loaders, and evidence filtering.

## Zero Build Tools Needed

This frontend does not require Node.js, npm, Vite, Webpack, React, TypeScript, or Tailwind CSS. It is served directly by the Flask server or can be opened with any static HTTP server.
