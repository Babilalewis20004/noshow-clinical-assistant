# Recording the demo GIF

The README embeds `docs/demo.gif`. It has to be recorded on your machine with a real model. It should take about 30 to 40 seconds.

## Before recording

1. Put the Kaggle CSV in `data/raw/` and build the model (see the README "Try it with Docker", step 2).
2. Start the stack: `docker compose up --build`. API docs are at <http://localhost:8000/docs> and the UI at <http://localhost:8501>.
3. Optional, only if you have read NICE's terms and decided your use is permitted (`docs/rag.md`): build the guidance index with `docker compose run --rm ingest --accept-nice-terms`. If you skip this, leave the Guidance tab out of the recording, or show that it reports the index as not built.
4. Use a clean browser window about 1100 px wide, hide bookmarks and other tabs, and do not show real patient data (none is used).

## Suggested script

1. Show the permanent "Decision support only, not diagnosis" banner.
2. Risk tab: click **Example: higher risk**, then **Score appointment**. Pause on the risk bar, the flag and the drivers chart.
3. Click **Example: lower risk**, score again, and show the change.
4. Guidance tab (if the index is built): ask "How should clinicians involve patients in decisions about medicines?" and show the cited sources. Then ask "What dose of ibuprofen is safe?" and show the refusal.

## Tools

- Windows: [ScreenToGif](https://www.screentogif.com/) (record, trim, export GIF) or Xbox Game Bar (Win+G) to record an MP4 and convert it.
- macOS/Linux: [LICEcap](https://www.cockos.com/licecap/), or record a video and convert with `ffmpeg`:

```bash
ffmpeg -i demo.mp4 -vf "fps=10,scale=900:-1:flags=lanczos" -loop 0 docs/demo.gif
```

Keep the file under about 5 MB (lower the fps or width if needed) and save it as `docs/demo.gif`; commit it with `docs: add demo gif`.
