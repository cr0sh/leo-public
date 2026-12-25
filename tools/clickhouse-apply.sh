#!/bin/bash
# Apply the committed Leo schema (idempotent). Defaults to the lock host's ClickHouse at 127.0.0.1:8123.
set +x  # Never trace credential handling, even if invoked with bash -x.
set -euo pipefail

die() { echo "clickhouse-apply: $*" >&2; exit 1; }
[[ $# -le 2 ]] || die "usage: $0 [http-url [user]]"
url=${1:-http://127.0.0.1:8123}
user=${2:-default}
schema="$(dirname "$0")/../ops/clickhouse/leo.sql"

password=${LEO_CLICKHOUSE_PASSWORD:-}
if [[ -z $password ]]; then
  file="$HOME/.config/leo/clickhouse-password"
  [[ -f $file ]] || die "set LEO_CLICKHOUSE_PASSWORD or create $file (mode 0600)"
  mode=$(stat -f '%Lp' "$file")
  (( (8#$mode & 077) == 0 )) || die "$file must not be accessible to group or others (chmod 600 it)"
  # First line, with surrounding whitespace ignored, as in leo-obs.
  password=$(awk 'NR == 1 { sub(/^[[:space:]]+/, ""); sub(/[[:space:]]+$/, ""); print; exit }' "$file")
fi
[[ -n $password ]] || die "empty ClickHouse password"

# This schema is simple, semicolon-terminated DDL. Drop full-line SQL comments (which can contain semicolons).
# Send one statement per POST; feed the headers through stdin so the password never appears in argv.
awk '!/^[[:space:]]*--/ { printf "%s ", $0 }' "$schema" |
  while IFS= read -r -d ';' sql; do
    [[ $sql =~ [^[:space:]] ]] || continue
    printf 'X-ClickHouse-User: %s\nX-ClickHouse-Key: %s\n' "$user" "$password" |
      curl --disable --silent --show-error --fail-with-body --connect-timeout 5 --max-time 30 \
        --header @- --data-binary "$sql" "$url"
  done

echo 'ClickHouse schema applied (leo).'
