#!/usr/bin/env bash
# Deploy paper-dashboard to VPS.
# - rsyncs source (no node_modules / .next)
# - installs deps + builds on the VPS (faster than shipping artifacts)
# - installs/enables systemd units
# - first-time runs generate /opt/paper-dashboard/.env with a random pass
set -euo pipefail

VPS="${VPS:-root@45.82.95.149}"
REMOTE_DIR="${REMOTE_DIR:-/opt/paper-dashboard}"

cd "$(dirname "$0")"

echo "=== sync_to_vps START → $VPS:$REMOTE_DIR ==="

ssh "$VPS" "mkdir -p $REMOTE_DIR/logs"

rsync -avz --delete \
  --exclude 'node_modules' \
  --exclude '.next' \
  --exclude '*.log' \
  --exclude '.env' \
  --exclude 'logs/' \
  ./ "$VPS:$REMOTE_DIR/"

echo "=== installing deps + building on VPS ==="
ssh "$VPS" "cd $REMOTE_DIR && npm install --omit=dev=false 2>&1 | tail -3 && npm run build 2>&1 | tail -10"

echo "=== ensuring .env exists (first run only) ==="
ssh "$VPS" "
if [[ ! -f $REMOTE_DIR/.env ]]; then
  PASS=\$(openssl rand -base64 18 | tr -d '/+=' | cut -c1-24)
  cat > $REMOTE_DIR/.env <<EOF
DASHBOARD_USER=admin
DASHBOARD_PASS=\$PASS
DASHBOARD_SNAPSHOT=/opt/shared/dashboard/snapshot.json
EOF
  chmod 600 $REMOTE_DIR/.env
  echo
  echo '*** GENERATED .env ***'
  echo \"   user: admin\"
  echo \"   pass: \$PASS\"
  echo '*** save these somewhere safe — they will not be shown again ***'
  echo
else
  echo '   .env already present — leaving credentials unchanged'
fi
"

echo "=== installing systemd units ==="
rsync -avz \
  ../shared/systemd/paper-dashboard.service \
  ../shared/systemd/paper-dashboard-export.service \
  ../shared/systemd/paper-dashboard-export.timer \
  ../shared/dashboard_export.py \
  "$VPS:/tmp/dashboard-deploy/"
ssh "$VPS" "
mv /tmp/dashboard-deploy/paper-dashboard.service /etc/systemd/system/
mv /tmp/dashboard-deploy/paper-dashboard-export.service /etc/systemd/system/
mv /tmp/dashboard-deploy/paper-dashboard-export.timer /etc/systemd/system/
mv /tmp/dashboard-deploy/dashboard_export.py /opt/shared/dashboard_export.py
chmod +x /opt/shared/dashboard_export.py
rmdir /tmp/dashboard-deploy
systemctl daemon-reload
systemctl enable --now paper-dashboard-export.timer
systemctl restart paper-dashboard.service
systemctl enable paper-dashboard.service
"

echo "=== status ==="
ssh "$VPS" "
systemctl status paper-dashboard.service --no-pager -n 5
echo
systemctl status paper-dashboard-export.timer --no-pager -n 3
"

echo "=== sync_to_vps DONE ==="
echo "Access: http://45.82.95.149:3000  (basic auth from .env)"
