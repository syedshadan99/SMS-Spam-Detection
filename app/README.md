# SpamSense frontend
Back up the old app outside the repository and compare against latest main before replacing. Only app/ is included. Run from repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app/streamlit_app.py
```

Optional GSAP setup (network was unavailable during packaging; CSS fallback is included):

```powershell
Invoke-WebRequest -Uri 'https://cdn.jsdelivr.net/npm/gsap@3.13.0/dist/gsap.min.js' -OutFile 'app/components/intro/vendor/gsap.min.js'
```

Retain upstream license notices. Original SVG artwork is included locally. No runtime CDN requests. Test splash, onboarding, all four navigation pages, six samples, blank and oversized input, exact prediction/score/evidence parity with old app, all seven result tables, narrow viewport and reduced motion. Run python -m pytest -q and review git diff --stat before committing. No backend changes or automatic training/push. Browser and actual inference not verified in packaging environment because Streamlit and backend dependencies are unavailable.

## Dark theme installation
Copy the five settings from `app/theme/config.toml` into the project's root `.streamlit/config.toml` under `[theme]` (preserve other existing settings). Restart Streamlit. This config is necessary for native controls and popovers to inherit the same palette. The CSS also supplies dark component overrides. Original experiment PNGs are downloadable rather than embedded because their original backgrounds are light. Interactive charts and scrollable result tables use the dark palette. Altair is supplied by Streamlit's normal dependencies.
