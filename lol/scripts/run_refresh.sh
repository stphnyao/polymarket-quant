#!/usr/bin/env bash
# Canonical name for the daily OE refresh — delegates to refresh_local.sh.
# Kept as a wrapper so the systemd unit (paper-lol-refresh.service still
# points at refresh_local.sh) doesn't need a coordinated change, but
# every sport now has run_refresh.sh in scripts/.
exec "$(dirname "$0")/refresh_local.sh" "$@"
