#!/usr/bin/env bash
# Pre-launch hardening: daily SQLite backup for the analysis-history
# database. Uses sqlite3's own online ".backup" command (NOT a plain `cp`)
# -- .backup is safe to run while the bot process has the WAL-mode database
# open and writing to it; a raw file copy of a live SQLite file (even in
# WAL mode) risks copying it mid-write and producing a corrupt backup.
#
# Retention: keeps the last N daily backups (default 14) so this never
# grows unbounded on a 40GB disk -- a single analyses.sqlite3 for ~100
# users/day storing text-only JSON (no photos, see the pre-launch privacy
# fix) is expected to stay in the low tens of MB for a long time, so 14
# days of backups is a large safety margin, not a tight budget.
set -euo pipefail

DB_PATH="${DATABASE_PATH:-/opt/botmaxxer/data/analyses.sqlite3}"
BACKUP_DIR="${BACKUP_DIR:-/opt/botmaxxer/backups}"
KEEP_DAYS="${BACKUP_KEEP_DAYS:-14}"

if [ ! -f "$DB_PATH" ]; then
    echo "backup_db.sh: no database at $DB_PATH yet, nothing to back up" >&2
    exit 0
fi

mkdir -p "$BACKUP_DIR"

timestamp="$(date -u +%Y%m%d_%H%M%S)"
dest="$BACKUP_DIR/analyses_${timestamp}.sqlite3"

sqlite3 "$DB_PATH" ".backup '${dest}'"

# integrity check on the BACKUP COPY, not the live DB -- catches a backup
# that silently came out corrupt without ever touching the live database.
if ! sqlite3 "$dest" "PRAGMA integrity_check;" | grep -q "^ok$"; then
    echo "backup_db.sh: integrity check FAILED for $dest -- removing bad backup" >&2
    rm -f "$dest"
    exit 1
fi

gzip "$dest"
echo "backup_db.sh: wrote ${dest}.gz"

# retention: delete backups older than KEEP_DAYS
find "$BACKUP_DIR" -name 'analyses_*.sqlite3.gz' -mtime "+${KEEP_DAYS}" -delete

echo "backup_db.sh: done, $(ls "$BACKUP_DIR" | wc -l) backup(s) retained"
