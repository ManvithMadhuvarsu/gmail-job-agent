# MailAI

MailAI is an automated Gmail agent for job-search workflows. It classifies incoming emails, applies structured Gmail labels, and optionally creates draft replies.

The project supports local execution (Python), containerized execution (Docker), and cloud deployment (Railway).

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Railway Deploy](https://img.shields.io/badge/Railway-Deploy-0B0D0E?logo=railway&logoColor=white)](https://railway.app/)

## Quick Start (60 Seconds)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create your env file:
   ```bash
   cp .env.example .env
   ```
3. Add `GROQ_API_KEY` in `.env`, then provide Gmail OAuth credentials via `config/credentials.json` or `GMAIL_CREDENTIALS_JSON`.
4. Verify your install:
   ```bash
   python cli.py doctor
   ```
5. Process emails in safe dry-run mode first:
   ```bash
   python cli.py run --dry-run
   ```
6. Start continuous mode:
   ```bash
   python cli.py daemon
   ```

Or use the web onboarding wizard at `/setup` (recommended for non-developer buyers).

## Core Capabilities

- Classifies job-related emails into actionable categories
- Applies Gmail labels under a consistent `Job/*` taxonomy
- Optionally generates reply drafts (never auto-sends)
- Adds important interviews, meetings, assessments, tests, and submission deadlines to Google Calendar
- Includes a product landing page, `/setup` onboarding wizard, status page, and optional signed license gate for paid local/self-hosted builds
- Per-email audit log at `data/audit.jsonl` (subject, sender, category, action, draft id, calendar event id)
- `python cli.py undo --since <window>` reverses recent labels, drafts, and calendar events
- `python cli.py doctor` self-diagnoses Python version, OAuth scopes, LLM reachability, and data dir permissions
- `MAILAI_DRY_RUN=true` mode classifies and audit-logs without modifying Gmail or Calendar
- Pre-LLM allow/deny rules in `data/rules.yaml` or `data/rules.json` for power users
- `/health` returns last-run state, error counts, and 24h action summary
- License expiry banners at 14 / 7 / 1 days + optional email reminders via Resend or SMTP
- Service templates for systemd, launchd, and Windows Scheduler in `packaging/`
- Runs continuously in daemon mode with configurable polling
- Supports Groq (cloud LLM) and Ollama (local LLM)
- Supports historical mailbox backfill without relabeling already-labeled messages

## Architecture

### Main Components

- `main.py`: one-shot scan and process pipeline
- `daemon.py`: continuous polling loop for 24/7 operation
- `agents/classifier_agent.py`: category and action decision logic
- `agents/calendar_agent.py`: important-date extraction for Calendar events
- `tools/gmail_tool.py`: Gmail OAuth, fetch, labels, drafts
- `tools/calendar_tool.py`: Google Calendar event creation and duplicate prevention
- `backfill.py`: historical labeling pass with date windows
- `railway_app.py`: web OAuth + background loop for Railway deployments
- `tools/s3_state.py`: optional S3-compatible token persistence
- `tools/license_tool.py`: optional offline signed license verification
- `scripts/generate_license.py`: seller utility for issuing paid licenses

### Data and State

- `config/credentials.json`: Google OAuth client credentials (not committed)
- `data/token.pickle`: Gmail OAuth token (generated at runtime)
- `data/processed.json`: processed message tracking

## Writing Style and Job-Hunt Mode

- `agents/writer.py` holds the writing rules for every draft: plain words, no hype, one real detail that is checked against the other side's own text, and no draft when nothing passes. Set `YOUR_SHORT_NAME` and `YOUR_INTRO` (one line: who you are and who you help; `intro_short` in the profile is the version for LinkedIn notes), or point `JOBHUNT_DIR` at a folder with `data/profile.json`.
- `jobhunt_sync.py` runs after `main.py` with `JOBHUNT_DIR` set. It keeps one tracker row per company and drafts recruiter emails, referral requests and one follow-up after 7 quiet days. For each job it also writes a LinkedIn connection note (200 characters at most) and first messages for you to copy; it never opens LinkedIn. Private facts and results stay in that folder, not here.
- For CI, `GMAIL_CLIENT_ID`, `GMAIL_CLIENT_SECRET` and `GMAIL_REFRESH_TOKEN` replace the token file.

## Google Calendar Reminders

MailAI can create Google Calendar events only for important job dates, such as:

- Interviews and recruiter meetings
- Assessments, coding challenges, and tests
- Assignment, document, or submission deadlines

It does not create events for every email. It skips vague updates, application confirmations,
rejections, newsletters, OTPs, and requests for availability that do not include a concrete date.

Calendar events are de-duplicated with a private `mailaiEmailId` marker, so the same email does
not create repeated reminders.

Important: this feature adds the Google Calendar Events OAuth scope. Enable the Google Calendar API
in the same Google Cloud project, then open `/login` once after deployment and complete Google consent
again. If you use `GMAIL_TOKEN_PICKLE_B64`, regenerate that value from the newly authorized
`data/token.pickle`.

## Categories and Labeling

MailAI sorts job mail into exactly three classes, each with one Gmail label:

| Class | Label | What goes there |
|---|---|---|
| `APPLIED` | `Job/Applied` | Application received / submitted, under review, on hold, waitlisted |
| `SHORTLISTED` | `Job/Shortlisted` | Any step forward: interview, screening call, assessment or coding test, next round, document or availability requests for the next step, offer |
| `REJECTED` | `Job/Rejected` | Not selected, not moving forward, position filled |

Everything else (job alerts, newsletters, OTPs, promotions) is `IRRELEVANT` and gets no label.

**Rejected-mail retention.** Every cycle, mail labelled `Job/Rejected` that is older than `REJECTED_RETENTION_DAYS`
(default **39**) is moved to Gmail Trash (Gmail empties Trash after 30 days). Starred mail is never touched, so star
any rejection you want to keep. Set `REJECTED_RETENTION_DAYS=0` to turn this off. Dry-run mode only counts.

**Upgrading from the old six labels.** `python scripts/migrate_labels.py` shows what would move
(`Job/Interview` and `Job/Follow-Up` → `Job/Shortlisted`, `Job/On-Hold` → `Job/Applied`, `Job/Rejection` → `Job/Rejected`).
Add `--apply` to relabel, and `--delete-old-labels` to remove the empty old labels (mail is never deleted by this script).
Old category names in `data/rules.yaml` keep working and are mapped to the new classes.

## Local Setup

1. Create and activate a Python 3.11+ environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create your environment file:

```bash
cp .env.example .env
```

4. Provide Google OAuth credentials using one of:
   - `config/credentials.json` file
   - `GMAIL_CREDENTIALS_JSON` environment variable (full JSON)

5. Run once:

```bash
python main.py
```

## Run Modes

### One-Shot Processing

```bash
python main.py
```

### Continuous Daemon

```bash
python daemon.py
```

### Product Web Surface

```bash
set MAILAI_DISABLE_DAEMON=true
uvicorn railway_app:app --host 0.0.0.0 --port 8080
```

Open:

- `/` for the public product landing page
- `/profile` for user identity, Google OAuth, and license connection status
- `/status` for Gmail/license status, latest run telemetry, and a guarded manual "Run MailAI now" control
- `/license` to install a signed local license key

The `/status` manual run button starts one background processing cycle and is dry-run by default.
Uncheck dry-run only when you are ready for live Gmail labels, drafts, and Calendar events.

### Backfill Historical Emails

```bash
python backfill.py
```

Backfill supports explicit date windows with:

- `BACKFILL_START_DATE` (`YYYY-MM-DD`)
- `BACKFILL_END_DATE` (`YYYY-MM-DD`)
- `BACKFILL_WINDOW_DAYS`
- `BACKFILL_MAX_PER_WINDOW`

### Backfill Calendar Events Only

```bash
python scripts/backfill_calendar_events.py
```

This scans the configured date window, disables draft generation, leaves Gmail labels unchanged,
and creates only de-duplicated Calendar events for important interviews, meetings, assessments,
tests, submissions, and deadlines.

Calendar backfill supports:

- `CALENDAR_BACKFILL_DAYS` (default `30`)
- `CALENDAR_BACKFILL_START_DATE` (`YYYY-MM-DD`)
- `CALENDAR_BACKFILL_END_DATE` (`YYYY-MM-DD`)
- `CALENDAR_BACKFILL_MAX_TOTAL`
- `CALENDAR_BACKFILL_SLEEP_SECONDS`
- `CALENDAR_BACKFILL_TERMS` for optional comma-separated Gmail search terms

## Docker Deployment

Build and run:

```bash
docker compose up -d --build
```

Key notes:

- OAuth callback defaults to port `8080`
- `config/credentials.json` is intentionally excluded from image build
- Use mounted `./config` or `GMAIL_CREDENTIALS_JSON`
- Data persists via mounted `./data`

View logs:

```bash
docker logs mailai-agent -f
```

Stop:

```bash
docker compose down
```

## Railway Deployment

### Service Start Command

Use:

```bash
sh -c "uvicorn railway_app:app --host 0.0.0.0 --port $PORT"
```

### Required Variables

- `PUBLIC_BASE_URL`
- `GMAIL_CREDENTIALS_JSON`
- `POLL_INTERVAL_MINUTES`
- LLM config (`GROQ_API_KEY` and/or Ollama settings)

### Optional Gmail Token Bootstrap

If `data/token.pickle` is not persisted yet, hosted environments can bootstrap
Gmail auth from:

- `GMAIL_TOKEN_PICKLE_B64`
- S3-compatible restore via `MAILAI_STATE_S3_*`

Startup order is:

1. Existing local `data/token.pickle`
2. S3 restore into `data/token.pickle`
3. `GMAIL_TOKEN_PICKLE_B64` materialized into `data/token.pickle`

### Google OAuth Configuration

Use a **Web application** OAuth client in Google Cloud and set:

- Authorized JavaScript origin: `https://<your-domain>`
- Authorized redirect URI: `https://<your-domain>/oauth/callback`

### Persistence Without Volumes

If persistent volumes are unavailable, enable S3-compatible token storage:

- `MAILAI_STATE_S3_ENABLED=true`
- `MAILAI_STATE_S3_ENDPOINT_URL=...`
- `MAILAI_STATE_S3_BUCKET=...`
- `MAILAI_STATE_S3_PREFIX=mailai`
- `AWS_ACCESS_KEY_ID=...`
- `AWS_SECRET_ACCESS_KEY=...`
- `AWS_REGION=auto`

If you do not want to use S3, you can instead set `GMAIL_TOKEN_PICKLE_B64`
to a base64-encoded `token.pickle` and the app will materialize it on startup.

## Configuration Reference

See `.env.example` for the complete, up-to-date variable list.

Important variables:

- Identity/signature: `YOUR_NAME`, `YOUR_PHONE`, `YOUR_EMAIL`, `YOUR_LINKEDIN`
- Runtime: `SCAN_DAYS`, `POLL_INTERVAL_MINUTES`
- Gmail OAuth: `GMAIL_CREDENTIALS_JSON`, `PUBLIC_BASE_URL`
- LLM: `USE_OLLAMA`, `OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `GROQ_API_KEY`
- Calendar: `ENABLE_CALENDAR_EVENTS`, `GOOGLE_CALENDAR_ID`, `CALENDAR_TIMEZONE`, `CALENDAR_REMINDER_MINUTES`
- Licensing: `MAILAI_LICENSE_REQUIRED`, `MAILAI_LICENSE_PUBLIC_KEY`, `MAILAI_LICENSE_KEY`
- Backfill: `BACKFILL_*`

## Productization

MailAI can be sold as a local/self-hosted product before becoming a hosted SaaS.
See `docs/PRODUCTIZATION.md` for pricing structure, license issuing, and launch steps.

## Security Best Practices

- Never commit `.env`, `config/credentials.json`, or token files
- Rotate credentials immediately if exposed
- Prefer least-privilege API keys
- Use separate OAuth clients for local and hosted environments

## Troubleshooting

### `redirect_uri_mismatch`

- OAuth client is incorrect type or missing hosted callback URI
- Use a Web OAuth client and set Railway callback URL exactly

### `invalid_grant` / missing PKCE verifier

- Ensure latest `railway_app.py` is deployed
- Restart login flow from `/login`

### `Could not restore data/token.pickle from S3 ... 403 Forbidden`

- Verify `MAILAI_STATE_S3_BUCKET`, `MAILAI_STATE_S3_ENDPOINT_URL`, and `MAILAI_STATE_S3_PREFIX`
- Verify `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`
- Confirm the bucket policy allows read/write for `mailai/data/token.pickle`
- As a fallback, set `GMAIL_TOKEN_PICKLE_B64` so the app can boot without S3

### `credentials.json not found`

- Set `GMAIL_CREDENTIALS_JSON` correctly
- Or provide `config/credentials.json` in runtime filesystem

### Ollama not reachable from Docker

- Set `OLLAMA_BASE_URL` to a reachable host (for Docker on Windows often `http://host.docker.internal:11434`)

## License

Add your preferred license in a `LICENSE` file before public distribution.
