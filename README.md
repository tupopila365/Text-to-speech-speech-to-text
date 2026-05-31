# Namibian AI Languages

Speech-to-text and text-to-speech for **Oshiwambo**, **Silozi**, and **Thimbukushu**.

## Phase 1 — Start here (data collection & cleanup)

You already have audio on Google Drive and from [jw.org](https://www.jw.org). This repo gives you scripts to inventory, clean, normalize, transcribe, and package data for Hugging Face.

### Quick start

The virtual environment lives at **`C:\Projects\namibian-ai-langs\.venv`** (outside OneDrive Desktop to avoid file-lock errors).

```powershell
cd "C:\Users\kauna\Desktop\Test to speach speach to text"
.\activate.ps1
```

Or manually:

```powershell
& "C:\Projects\namibian-ai-langs\.venv\Scripts\Activate.ps1"
pip install -r requirements-phase1.txt   # Phase 1 data tools (~500 MB)
pip install -r requirements.txt          # Full stack incl. PyTorch (~2 GB+) — Phase 2+
```

> **Disk space:** You need at least **3 GB free** on C: for the full install. Phase 1 only needs ~1 GB.

### Recommended folder layout

Organize raw files by language and source:

```
data/
  raw/
    oshiwambo/
      jw_org/          ← Bible readings, articles with audio
      google_drive/    ← synced from Drive
      field/           ← your own recordings
    silozi/
      jw_org/
      google_drive/
    thimbukushu/
      google_drive/
      field/
  processed/           ← 16 kHz mono WAV after cleanup
  hf/                  ← Hugging Face AudioFolder exports
reports/               ← inventory, quality, logs
```

---

## Step-by-step workflow

### Step 1 — Pull data from Google Drive

**If the folder is shared publicly:**

```powershell
python scripts/sync_gdrive.py --url "https://drive.google.com/drive/folders/1Jn4ucRMqL4Eaqw496hxJMENcBtKcwC7E" --output data/raw/google_drive
```

This downloads all four subfolders (Oshiwambo, clean Oshiwambo, Silozi, Thimbukushu). Duplicate filenames on Drive get a short ID suffix so nothing is overwritten.

**If the folder is private**, use Google Drive API mode:

1. Create a project in [Google Cloud Console](https://console.cloud.google.com/)
2. Enable **Google Drive API**
3. Create **OAuth Desktop** credentials → save as `credentials.json` in project root
4. Run:

```powershell
python scripts/sync_gdrive.py --folder-id YOUR_FOLDER_ID --output data/raw/oshiwambo/google_drive --api
```

Repeat per language folder.

---

### Step 2 — Add JW.org audio & articles

JW.org is useful because publications often ship **matching text + audio** in the same language.

| Language    | JW.org codes | Where to look |
|-------------|--------------|---------------|
| Oshiwambo   | `ngu`, `ndo` | [jw.org search → Oshindonga / Oshikwanyama](https://www.jw.org) |
| Silozi      | `loz`        | Publications → audio downloads |
| Thimbukushu | —            | Likely not on JW; use Drive + field recordings |

**Manual download workflow:**

1. Open the article on jw.org in the target language
2. Download the MP3 (audio icon on the page)
3. Copy the article text into a `.txt` file with the **same base name** as the audio  
   Example: `genesis-1.mp3` + `genesis-1.txt`
4. Save both under `data/raw/{language}/jw_org/`

**Tips:**

- Bible books (`nwts`), brochures, and magazines often have chapter-level audio
- Prefer **studio/narration** audio over music-heavy content
- Note the publication name in your tracker for traceability

> **Copyright:** JW.org content is copyrighted. Use it only for research/personal model training unless you have explicit permission to redistribute datasets publicly.

---

### Step 3 — Inventory what you have

```powershell
python scripts/inventory_audio.py data/raw
```

This prints total hours per language and saves `reports/inventory.json`. Compare against the **4 hour** Phase 1 target per language (see `config/languages.yaml`).

---

### Step 4 — Normalize to 16 kHz mono WAV

```powershell
python scripts/normalize_audio.py data/raw/oshiwambo data/processed/oshiwambo
python scripts/normalize_audio.py data/raw/silozi data/processed/silozi
python scripts/normalize_audio.py data/raw/thimbukushu data/processed/thimbukushu
```

---

### Step 5 — Split long JW.org readings (optional)

Bible chapters are often 5–30+ minutes. Whisper training works best with **≤30 s clips**:

```powershell
python scripts/split_long_audio.py data/processed/oshiwambo/jw_org --output data/processed/oshiwambo/segments
```

Then align each segment's transcript (see Step 6).

---

### Step 6 — Quality check

```powershell
python scripts/check_quality.py data/processed/oshiwambo
```

Review `reports/rejected_clips.txt`. Re-record or exclude bad clips (heavy noise, clipping, mostly silence).

---

### Step 7 — Create & fill transcripts

Generate a spreadsheet template:

```powershell
python scripts/create_transcript_template.py data/processed/oshiwambo --source jw.org
```

Open `data/processed/oshiwambo/transcripts.csv` and fill in the `text` column so it **matches the audio exactly** (same words, same order). Mark `verified=yes` after a native speaker checks it.

**For JW.org content:** paste the matching paragraph/sentence for each segment. If you split a long file, split the article text the same way.

---

### Step 8 — Package for Hugging Face

```powershell
python scripts/prepare_hf_dataset.py --language oshiwambo --input data/processed/oshiwambo --output data/hf/oshiwambo --require-transcript
```

Upload `data/hf/oshiwambo/` to Hugging Face when ready.

---

### Step 9 — Update your Google Sheets tracker

Import `templates/data_tracker.csv` into your sheet, or append rows as you process clips. Track:

- `duration_hours` per source
- `transcripted_clips` / `verified_clips`
- `status`: pending → normalized → transcribed → verified → packaged

---

## Phase 1 checklist

- [ ] Sync Google Drive data per language
- [ ] Download JW.org audio + save matching text
- [ ] Run inventory (know your hours gap)
- [ ] Normalize all audio to 16 kHz mono WAV
- [ ] Split long files into ≤30 s segments
- [ ] Quality-check and remove bad clips
- [ ] Transcripts 100% aligned + native speaker verified
- [ ] Export Hugging Face datasets
- [ ] Update Google Sheets tracker

---

## Scripts reference

| Script | Purpose |
|--------|---------|
| `sync_gdrive.py` | Download from Google Drive |
| `inventory_audio.py` | Count hours & files |
| `normalize_audio.py` | 16 kHz mono WAV conversion |
| `split_long_audio.py` | Split long readings into segments |
| `check_quality.py` | SNR, silence, clipping checks |
| `create_transcript_template.py` | Blank transcripts CSV |
| `prepare_hf_dataset.py` | Hugging Face AudioFolder export |

---

## Next phases (later)

- **Phase 2:** Fine-tune Whisper on `data/hf/{language}`
- **Phase 3:** Train Piper TTS voices
- **Phase 4:** Demo app (STT + TTS)
- **Phase 5:** Native speaker testing & iteration
