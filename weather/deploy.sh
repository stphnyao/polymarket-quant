#!/usr/bin/env bash
set -euo pipefail

# ── Configuration ──
# Change these to match your VPS
REMOTE_USER="${REMOTE_USER:-root}"
REMOTE_HOST="${REMOTE_HOST:?Set REMOTE_HOST (e.g. 1.2.3.4 or myserver.com)}"
REMOTE_DIR="/opt/polymarket-weather"
SERVICE_NAME="polymarket-weather"
BINARY_NAME="polymarket-weather-rs"

echo "=== Building release binary (linux/amd64) ==="

# Cross-compile for Linux x86_64
# Requires: rustup target add x86_64-unknown-linux-gnu
# Or use cross: cargo install cross && cross build --release --target x86_64-unknown-linux-gnu
if command -v cross &>/dev/null; then
    cross build --release --target x86_64-unknown-linux-gnu
    BINARY="target/x86_64-unknown-linux-gnu/release/${BINARY_NAME}"
else
    echo "cross not found. Install with: cargo install cross"
    echo "Then: rustup target add x86_64-unknown-linux-gnu"
    echo ""
    echo "Or build directly on your VPS by copying the source."
    echo "Falling back to local build (won't work if your VPS is Linux and you're on macOS)..."
    cargo build --release
    BINARY="target/release/${BINARY_NAME}"
fi

echo "=== Deploying to ${REMOTE_USER}@${REMOTE_HOST} ==="

# Create remote directory
ssh "${REMOTE_USER}@${REMOTE_HOST}" "mkdir -p ${REMOTE_DIR}"

# Copy binary
scp "${BINARY}" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/${BINARY_NAME}"

# Copy .env (only if it doesn't exist on remote — don't overwrite secrets)
ssh "${REMOTE_USER}@${REMOTE_HOST}" "test -f ${REMOTE_DIR}/.env || echo 'NEEDS_ENV=true'"
if [ $? -eq 0 ]; then
    echo "NOTE: .env already exists on remote. Not overwriting."
    echo "      Edit manually: ssh ${REMOTE_USER}@${REMOTE_HOST} nano ${REMOTE_DIR}/.env"
else
    scp .env "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/.env"
fi

# Copy systemd service
scp "${SERVICE_NAME}.service" "${REMOTE_USER}@${REMOTE_HOST}:/etc/systemd/system/${SERVICE_NAME}.service"

# Set permissions and install service
ssh "${REMOTE_USER}@${REMOTE_HOST}" bash <<REMOTE
chmod +x ${REMOTE_DIR}/${BINARY_NAME}
chmod 600 ${REMOTE_DIR}/.env
systemctl daemon-reload
systemctl enable ${SERVICE_NAME}
systemctl restart ${SERVICE_NAME}
sleep 2
systemctl status ${SERVICE_NAME} --no-pager
echo ""
echo "=== Deployment complete ==="
echo "Logs: journalctl -u ${SERVICE_NAME} -f"
REMOTE
