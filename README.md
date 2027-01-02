# BlackAngelSK GitHub Pages

A personal static website hosted with GitHub Pages. It contains browser-based tools, games and experiments, gaming guides, live data visualisations, and school projects.

**Website:** https://blackangelsk.github.io/

## Project overview

### Main website

- `index.html` — Main landing page with navigation, project cards and the live GitHub repository list
- `style.css` / `cfg.css` — Main stylesheets
- `title.js` — Shared title typewriter effect (re-reads the title when the language changes)
- `indexold.html` — Preserved older version of the website
- `logo.svg`, `logo-mark.svg`, `logo.png` — Site branding assets
- `robots.txt` — Search engine crawling rules
- `assets/` — Shared project assets
- `i18n/` — Client-side language support used by `index.html` and `games/index.html`
  - `i18n/locales.js` — dictionaries for English, Slovenčina, Čeština, Polski, Magyar, Deutsch, Français, Español, Italiano and Русский
  - `i18n/i18n.js` — engine: detects the language (`?lang=`, `localStorage`, `navigator.languages`), applies translations, builds the language picker, exposes `window.I18n`
  - `i18n/i18n.css` — language picker styling
  - Mark up text with `data-i18n="key"` (`data-i18n-attr="title:key"` for attributes); dynamic scripts call `I18n.t('key')`

## Tools and utilities

The browser tools in `usefull_tools/` are designed to run locally without uploading files to a server:

- `tools.html` — Tools directory and navigation page
- `pdf_creator.html` — Create PDFs from text or images
- `pdf_tools.html` — Merge, split, sign, export, shrink, OCR and watermark PDFs
- `photo_editor.html` — Basic photo editing and watermark tools
- `image_converter.html` — Batch image conversion, resizing and compression
- `qr_generator.html` — Generate QR codes for text, URLs, Wi-Fi and other data
- `barcode_generator.html` — Generate common barcode formats
- `password_generator.html` — Generate secure passwords and passphrases
- `video_watermark.html` — Video watermark experiment, with development stopped
- `bonny.html` — Additional utility page
- `tranlator3.py` — Python translation utility
- `fonts/` — Bundled fonts

Administrative scripts are kept in `scripts/`, including `logger.ps1`.

## Games and interactive projects

- `games/` — Games section entry point
- `game-of-life/` — Conway's Game of Life simulator
- `space-invaders/` — Browser-based Space Invaders game
- `rogue-like-game/zbojnik.html` — Slovak folk-themed roguelike with procedural zones, turn-based combat and permadeath
- `globe/` — 3D maritime trade-route globe and annotated map
  - Includes local proxy/server utilities and map variants
  - `GLOBE_TODO.md` documents planned work
  - `release/` contains packaged platform-specific versions
- `weather-radar/` — Animated weather radar using Leaflet and RainViewer
  - 2 h of past radar frames + nowcast, frame date/time and feed age, UTC/local toggle
  - Satellite cloud cover (EUMETSAT Meteosat IR 10.8, natural colour, convection RGB)
  - Storm cells (RDT) and wildfire hotspot overlays
  - Current conditions card, click-to-probe, 12 h precipitation outlook chart, air quality
  - Units (metric/imperial), geolocation, search, colour schemes, shareable map links
  - All data from free, keyless sources: RainViewer, EUMETSAT, Open-Meteo, Nominatim, Esri/OSM
- `food-review/` — A food-review interface with ratings and review submission
- `galery/` — Image gallery

## Gaming guides

### Team Fortress 2

`ft2/` contains Team Fortress 2 Mann vs Machine resources:

- Character and class data
- Map information and layouts
- TF2 guide pages
- Local character, map, robot and token artwork

### Payday 2

`payday-2/` contains Payday 2 builds and configuration guides:

- Main build index
- Anarchist build variants
- Shared stylesheet and JavaScript

## GitHub projects

The landing page includes a **GitHub Projects** section that lists every public repository on [BlackAngelSk's GitHub](https://github.com/BlackAngelSk) and pulls data live from the GitHub REST API:

- Repository name, description, primary language and last-push date
- Optional client-side filter by name, description or language
- Results cached in `localStorage` for one hour to stay within the unauthenticated API rate limit
- Falls back to a direct GitHub link if the API is unavailable
- The `BlackAngelSK.github.io` repository is hidden from the list

## School projects and experiments

- `hviezodlavov/` — Slovak school project about the village Hviezdoslavov (named after Pavol Országh Hviezdoslav)
  - Village history (`historia.html`) with a portrait/statue and historical information
  - `Podháj`, gardens and local-place pages
  - Photo gallery and local styles/scripts
- `alepth-0/` — Three.js visualisation of countable infinity (ℵ₀)
  - Hilbert's Hotel, number spirals, bijections and Cantor's diagonal argument
  - Menger Sponge and rational-number enumeration
  - Bundled Three.js and OrbitControls scripts
- `acii/` — ASCII-art editor for turning images into text-mode artwork
- `bad-apple/` — Bad Apple!! shadow-art PV rendered live as ASCII characters
  - Canvas text renderer samples each video frame into a character grid (no pre-baked frames)
  - Audio-reactive phosphor bloom, CRT scanlines, four palettes, three grid densities

## Technologies

- HTML, CSS and vanilla JavaScript
- Leaflet and RainViewer for weather and mapping features
- Three.js for 3D visualisations
- Canvas APIs for games and interactive graphics
- Python utilities for selected tools
- PowerShell scripts for local administration

No build step is required for the static pages. Open `index.html` directly or serve the repository with any local static-file server.

## Running locally

```sh
cd /home/black/Documents/GitHub/BlackAngelSK.github.io
python3 -m http.server 8000
```

Then open http://localhost:8000/.

## Notes

This repository contains personal projects, school work, gaming resources and web-development experiments. Individual projects may use their own assets, scripts or external CDNs.
