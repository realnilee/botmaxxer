#!/usr/bin/env bash
# Pre-launch hardening: daily SQLite backup for the analysis-history
# database(s). Uses sqlite3's own online ".backup" command (NOT a plain `cp`)
# -- .backup is safe to run while the bot process has the WAL-mode database
# open and writing to it; a raw file copy of a live SQLite file (even in
# WAL mode) risks copying it mid-write and producing a corrupt backup.
#
# Several bots can share one server (the Russian and the English one each
# have their own database), so DATABASE_PATHS takes a space-separated list;
# the older single DATABASE_PATH still works. A database that doesn't exist
# yet is skipped, not an error.
#
# Retention: keeps the last N daily backups (default 14) so this never
# grows unbounded on a 40GB disk -- a single analyses.sqlite3 for ~100
# users/day storing text-only JSON (no photos, see the pre-launch privacy
# fix) is expected to stay in the low tens of MB for a long time, so 14
# days of backups is a large safety margin, not a tight budget.
set -euo pipefail

DB_PATHS="${DATABASE_PATHS:-${DATABASE_PATH:-/opt/botmaxxer/data/analyses.sqlite3}}"
BACKUP_DIR="${BACKUP_DIR:-/opt/botmaxxer/backups}"
KEEP_DAYS="${BACKUP_KEEP_DAYS:-14}"

mkdir -p "$BACKUP_DIR"

timestamp="$(date -u +%Y%m%d_%H%M%S)"
failed=0

for DB_PATH in $DB_PATHS; do
    if [ ! -f "$DB_PATH" ]; then
        echo "backup_db.sh: no database at $DB_PATH yet, skipping" >&2
        continue
    fi

    name="$(basename "$DB_PATH" .sqlite3)"
    dest="$BACKUP_DIR/${name}_${timestamp}.sqlite3"

    sqlite3 "$DB_PATH" ".backup '${dest}'"

    # integrity check on the BACKUP COPY, not the live DB -- catches a backup
    # that silently came out corrupt without ever touching the live database.
    if ! sqlite3 "$dest" "PRAGMA integrity_check;" | grep -q "^ok$"; then
        echo "backup_db.sh: integrity check FAILED for $dest -- removing bad backup" >&2
        rm -f "$dest"
        failed=1
        continue
    fi

    gzip "$dest"
    echo "backup_db.sh: wrote ${dest}.gz"
done

# retention: delete backups older than KEEP_DAYS (covers every bot's files --
# analyses_<ts>.sqlite3.gz and analyses_en_<ts>.sqlite3.gz)
find "$BACKUP_DIR" -name 'analyses*.sqlite3.gz' -mtime "+${KEEP_DAYS}" -delete

echo "backup_db.sh: done, $(ls "$BACKUP_DIR" | wc -l) backup(s) retained"
exit "$failed"
