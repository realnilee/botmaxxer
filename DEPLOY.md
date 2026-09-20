# Botmaxxer deployment (face-only MVP)

Target: Ubuntu 24.04 LTS VPS that already runs another site. This bot uses
Telegram long polling — it never opens an inbound port, so nothing here
touches nginx, firewall rules, SSL, or any other service already running on
the host.

Everything in this document is additive: a new system user, a new
directory (`/opt/botmaxxer`), and two new systemd units. Nothing here
modifies an existing nginx config, Docker container, systemd service,
firewall rule, database, or port. If a future step genuinely needs to touch
shared host state, that will be called out explicitly — this MVP does not.

## 0. Prerequisites check

Python 3.11 is **required**, not a suggestion — `mediapipe==0.10.21` (pinned
in `requirements.txt`) has no published wheel for Python 3.12+ and none
below 3.9. Verify what Ubuntu 24.04 ships before assuming `python3` is
usable:

```bash
python3 --version
```

Ubuntu 24.04's default `python3` is 3.12 — **not** compatible with this
project's pinned `mediapipe` version. Install 3.11 alongside it via the
deadsnakes PPA (does not remove/replace the system Python 3.12, which the
OS and other tools depend on):

```bash
sudo apt update
sudo apt install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.11 python3.11-venv sqlite3
```

## 1. Create a dedicated system user

Runs the bot as an unprivileged user, isolated from whatever user runs the
existing site on this VPS.

```bash
sudo useradd --system --no-create-home --home-dir /opt/botmaxxer --shell /usr/sbin/nologin botmaxxer
sudo mkdir -p /opt/botmaxxer
sudo chown botmaxxer:botmaxxer /opt/botmaxxer
```

`--no-create-home` on purpose: `useradd --create-home` populates the new
directory from `/etc/skel` (`.bashrc`, `.profile`, `.bash_logout`) before
anything else touches it — `git clone` then refuses to run because its
target directory is non-empty. Creating the directory ourselves and
`chown`-ing it to `botmaxxer` avoids that entirely; this account is a
service account, not an interactive login, so it has no real use for a
shell profile anyway (`--shell /usr/sbin/nologin` already blocks login).

## 2. Get the code onto the server

```bash
sudo -u botmaxxer git clone https://github.com/realnilee/botmaxxer.git /opt/botmaxxer
cd /opt/botmaxxer
```

`git clone` into an existing-but-empty directory (as created in step 1)
works the same as cloning into a fresh path — this only fails if the
directory already has content in it, which it won't at this point.

(If the repo is private, set up deploy credentials the way you normally
would — out of scope here.)

## 3. Create the virtualenv and install dependencies

```bash
sudo -u botmaxxer python3.11 -m venv /opt/botmaxxer/.venv
sudo -u botmaxxer /opt/botmaxxer/.venv/bin/pip install --upgrade pip
sudo -u botmaxxer /opt/botmaxxer/.venv/bin/pip install -r /opt/botmaxxer/requirements.txt
```

This step downloads MediaPipe (~30-50MB) and OpenCV — expect a few minutes
on first install.

## 4. Verify the MediaPipe models are present

The repo ships the required `.task`/`.tflite` model files committed
directly (not Git LFS, not downloaded at install time) under `models/`:

```bash
ls -la /opt/botmaxxer/models/
# expect: face_landmarker.task, pose_landmarker.task, selfie_multiclass_256x256.tflite
```

If any are missing (e.g. a shallow/partial clone), re-clone rather than
trying to hand-fetch — see the repo's own model-source documentation.

**Non-ASCII path warning**: MediaPipe's C++ backend cannot open these model
files if the path contains non-ASCII characters (a real bug hit during
development on Windows). `/opt/botmaxxer` is plain ASCII, so this does not
apply on a standard Ubuntu deployment — only relevant if you choose a
different, non-ASCII install path.

## 5. Configure secrets

```bash
sudo -u botmaxxer cp /opt/botmaxxer/.env.example /opt/botmaxxer/.env
sudo -u botmaxxer nano /opt/botmaxxer/.env
```

Fill in:

```
TELEGRAM_BOT_TOKEN=<your real bot token from @BotFather>
DATABASE_PATH=data/analyses.sqlite3
```

`.env` is gitignored — it is never committed, never logged, and is only
readable by the `botmaxxer` system user (default file permissions from the
`cp` above; tighten further with `chmod 600` if you want to be explicit):

```bash
sudo chmod 600 /opt/botmaxxer/.env
```

## 6. Create the data and backup directories

```bash
sudo -u botmaxxer mkdir -p /opt/botmaxxer/data /opt/botmaxxer/backups
```

(`telegram_bot/history.py::init_db` also auto-creates `data/` on first run
if it's missing — this step just makes the intent explicit and sets
ownership up front.)

## 7. Install the systemd service

```bash
sudo cp /opt/botmaxxer/deploy/botmaxxer.service /etc/systemd/system/botmaxxer.service
sudo systemctl daemon-reload
sudo systemctl enable --now botmaxxer.service
```

`enable` makes it start automatically on every VPS reboot; `--now` also
starts it immediately. `Restart=always` (set inside the unit file) means a
crash — an unhandled exception, an OOM kill, a MediaPipe segfault — is
followed by an automatic restart 5 seconds later, with **no SSH session
required**.

Verify it's actually running (see section "Operating the bot" below).

## 8. Install the backup timer

```bash
sudo cp /opt/botmaxxer/deploy/botmaxxer-backup.service /etc/systemd/system/botmaxxer-backup.service
sudo cp /opt/botmaxxer/deploy/botmaxxer-backup.timer /etc/systemd/system/botmaxxer-backup.timer
sudo systemctl daemon-reload
sudo systemctl enable --now botmaxxer-backup.timer
```

This runs a SQLite backup daily at 03:30 UTC (± up to 10 minutes of jitter,
see `RandomizedDelaySec` in the timer unit) via `deploy/backup_db.sh`, kept
for 14 days, then rotated out automatically. See "Backups" below for the
manual commands.

## 9. Log rotation / journald limits

The bot logs to stdout only (`logging.basicConfig`, no file handler) —
`StandardOutput=journal`/`StandardError=journal` in the unit file routes
that straight into journald, which already rotates and caps its own disk
usage by default on Ubuntu. To set an explicit, conservative cap so this
bot's logs can never meaningfully eat into the 40GB disk shared with the
other site on this VPS:

```bash
sudo mkdir -p /etc/systemd/journald.conf.d
cat <<'EOF' | sudo tee /etc/systemd/journald.conf.d/botmaxxer-limits.conf
[Journal]
SystemMaxUse=500M
EOF
sudo systemctl restart systemd-journald
```

This is a **host-wide** journald setting, not specific to this one
service — if the existing site on this VPS already has a `SystemMaxUse`
configured, check it first (`journalctl --disk-usage`, `systemctl status
systemd-journald`) rather than silently overwriting it. 500M is a
reasonable ceiling for one lightweight bot's logs; raise it if journald
already serves other services on this host at a larger volume.

## Operating the bot

```bash
# status (also shows the last several log lines)
sudo systemctl status botmaxxer.service

# live logs
sudo journalctl -u botmaxxer.service -f

# logs from the last hour
sudo journalctl -u botmaxxer.service --since "1 hour ago"

# restart (e.g. after an update, or to recover from a stuck state)
sudo systemctl restart botmaxxer.service

# stop / start
sudo systemctl stop botmaxxer.service
sudo systemctl start botmaxxer.service
```

## Updating the bot after a `git pull`

```bash
cd /opt/botmaxxer
sudo -u botmaxxer git pull
sudo -u botmaxxer /opt/botmaxxer/.venv/bin/pip install -r requirements.txt
sudo systemctl restart botmaxxer.service
sudo systemctl status botmaxxer.service   # confirm it came back up cleanly
```

The `pip install -r requirements.txt` step is a fast no-op if dependencies
didn't change, so it's safe to run on every update rather than trying to
detect whether it's needed.

**A restart mid-analysis** (someone's photo is being processed exactly when
you restart) is handled gracefully by the existing application code — the
in-memory session for that one user is lost (they simply have to resend
their photo), but no data is corrupted: nothing is written to SQLite until
a full, successful analysis completes (see `telegram_bot/handlers.py`'s
`_finalize`), so there's no half-written history row to worry about.

## Backups

**Automatic**: the `botmaxxer-backup.timer` installed in step 8 runs daily.
Check it actually ran:

```bash
sudo systemctl list-timers botmaxxer-backup.timer
sudo journalctl -u botmaxxer-backup.service --since "2 days ago"
ls -la /opt/botmaxxer/backups/
```

**Manual backup** (e.g. right before a risky update):

```bash
sudo -u botmaxxer /opt/botmaxxer/deploy/backup_db.sh
```

**Restore from a backup** (stop the bot first — never restore into a file
the running process has open):

```bash
sudo systemctl stop botmaxxer.service
sudo -u botmaxxer gunzip -k /opt/botmaxxer/backups/analyses_<TIMESTAMP>.sqlite3.gz -c > /tmp/restored.sqlite3
sudo -u botmaxxer sqlite3 /tmp/restored.sqlite3 "PRAGMA integrity_check;"   # confirm it's "ok" before overwriting anything
sudo -u botmaxxer cp /opt/botmaxxer/data/analyses.sqlite3 /opt/botmaxxer/data/analyses.sqlite3.before-restore   # safety copy of the current (possibly broken) file
sudo -u botmaxxer cp /tmp/restored.sqlite3 /opt/botmaxxer/data/analyses.sqlite3
sudo systemctl start botmaxxer.service
```

Backups never contain user photos — the pre-launch privacy fix strips
`front_image`/`profile_image` before anything is ever written to
`analyses.sqlite3`, so a backup (or a leak of one) exposes analysis
results (scores, metrics, recommendations) but never the original photo.

## Known operational limits accepted for this MVP

- **One global lock serializes all analyses** — the bot will never crash
  from parallel MediaPipe load on this 2-core host, but a burst of users
  arriving at once queues behind each other. Users now see an explicit
  "N people ahead of you" message instead of a silent hang (see
  `telegram_bot/services.py::current_analysis_queue_depth`), but total
  wait time during a burst is still real. Not addressed in this pass —
  see the audit's roadmap for when to revisit (load-test first, then size
  a semaphore from real numbers, not a guess).
- **No monitoring/alerting** (e.g. Sentry, uptime checks) is set up. If the
  bot silently stops responding, `systemctl status`/`journalctl` are the
  only way to find out right now — nothing pages anyone automatically.
- **In-memory rate limiting resets on every restart.** Acceptable at ~100
  users/day; would need a persisted store only if abuse becomes a real,
  observed problem.

## Running the English bot (Face Verdict) next to the Russian one

Same checkout, same virtualenv, same code -- a second systemd service with
its own environment file. Nothing here touches the Russian bot's service,
token, database or payments.

1. Create the bot in @BotFather (name/about/description), keep its token.
2. Create `/opt/botmaxxer/.env.en` from `.env.en.example` (BOT_LANG=en, the
   new token, `DATABASE_PATH=data/analyses_en.sqlite3`, `PAYMENT_PROVIDER=stars`,
   ADMIN_USER_IDS, the SELLER_* requisites) and lock it down:
   `sudo -u botmaxxer nano /opt/botmaxxer/.env.en` then
   `sudo chmod 600 /opt/botmaxxer/.env.en`.
3. `sudo cp /opt/botmaxxer/deploy/botmaxxer-en.service /etc/systemd/system/`
   `sudo systemctl daemon-reload && sudo systemctl enable --now botmaxxer-en.service`
4. Logs: `sudo journalctl -u botmaxxer-en.service -f`. Update both bots with
   one `git pull`, then restart both services.
5. Backups: re-copy `deploy/botmaxxer-backup.service` (it now lists both
   databases) and `sudo systemctl daemon-reload`.

Memory: each bot process loads its own MediaPipe models (a few hundred MB
between them); check `free -h` before starting the second one. Analyses are
serialized per process, not across the two, so on this 2-core host a burst in
both bots at once is slower than either alone.

Stars payments need no provider setup. Refunds: `/refund <charge_id>` from an
ADMIN_USER_IDS account (the charge id is in the log line
`event=stars_payment_received`).
