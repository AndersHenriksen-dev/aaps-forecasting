#!/bin/bash
# Install or update the settings review on the Nightscout VM. Run with sudo from the folder deploy/package.sh made
# (the app archive, pinned requirements, the systemd units and the nginx snippet). Safe to run again for an update.
#
# On the first install it creates the review password and prints it once: store it in the password manager, then enter
# it in the AAPS app and when the browser asks. The Nightscout read token is the connector's, copied, never printed.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
site=/etc/nginx/sites-enabled/default
home=/var/lib/aapsreview

# A system user that owns the app, its data and the built site.
dpkg -s python3.12-venv >/dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq python3.12-venv; }
id aapsreview >/dev/null 2>&1 || useradd --system --home-dir "$home" --shell /usr/sbin/nologin aapsreview
# The home and app folders let nginx (group www-data) reach the site; the raw data stays the service's alone.
install -d -o aapsreview -g www-data -m 750 "$home" "$home/app"
install -d -o aapsreview -g aapsreview -m 700 "$home/app/data" "$home/.cache"
install -d -o aapsreview -g www-data -m 2750 "$home/app/site"
# The query tables, for the Claude connector to read and nothing else.
install -d -o aapsreview -g aapsconnector -m 2750 /var/lib/aapsquery

# The Nightscout URL and read-only token, taken from the connector's environment: readable by the service only.
install -d -m 755 /etc/aapsreview
grep -E '^(NIGHTSCOUT_URL|NIGHTSCOUT_TOKEN)=' /etc/aapsconnector/env > /etc/aapsreview/env
chown root:aapsreview /etc/aapsreview/env
chmod 640 /etc/aapsreview/env

# The application: its source in the app folder (it keeps its data next to it), installed into its own environment
# with the dependency versions pinned in uv.lock.
rm -rf "$home/app/src"
tar -xzf "$here/app.tar.gz" -C "$home/app"
chown -R aapsreview:aapsreview "$home/app/src" "$home/app/pyproject.toml"
[ -d "$home/venv" ] || python3 -m venv "$home/venv"
"$home/venv/bin/pip" install -q --upgrade pip
"$home/venv/bin/pip" install -q -r "$here/requirements.txt"
"$home/venv/bin/pip" install -q --no-deps -e "$home/app"

# The daily job.
install -m 644 "$here/aapsreview.service" /etc/systemd/system/aapsreview.service
install -m 644 "$here/aapsreview.timer" /etc/systemd/system/aapsreview.timer
systemctl daemon-reload
systemctl enable --now aapsreview.timer >/dev/null

# The password, created once and shown once.
if [ ! -f /etc/nginx/aapsreview.htpasswd ]; then
  password="$(openssl rand -base64 18 | tr -d '/+=' | cut -c1-20)"
  printf 'aaps:%s\n' "$(openssl passwd -apr1 "$password")" > /etc/nginx/aapsreview.htpasswd
  chown root:www-data /etc/nginx/aapsreview.htpasswd
  chmod 640 /etc/nginx/aapsreview.htpasswd
  echo
  echo "Review login, shown only now. User: aaps   Password: $password"
  echo
fi

# The nginx route, included once in the HTTPS server block, right after the connector's routes. The site file is
# backed up first, and nginx is only reloaded if the new configuration passes its own check.
install -m 644 "$here/nginx-aapsreview.conf" /etc/nginx/snippets/aapsreview.conf
if ! grep -q "snippets/aapsreview.conf" "$site"; then
  grep -q "include /etc/nginx/snippets/aapsconnector.conf;" "$site" || { echo "Connector include not found in $site"; exit 1; }
  cp "$site" "/etc/nginx/default.before-aapsreview.$(date +%Y%m%d%H%M%S)"
  perl -0pi -e 's/(\n([ \t]*)include \/etc\/nginx\/snippets\/aapsconnector\.conf;\n)/$1$2include \/etc\/nginx\/snippets\/aapsreview.conf;\n/' "$site"
fi
nginx -t
systemctl reload nginx

# A first run now, so the site is there straight away (a few minutes on the first full download).
echo "Running the first review..."
systemctl start aapsreview.service
systemctl --no-pager --lines=5 status aapsreview.service || true
# The site shares the host with Nightscout, so its address comes from the Nightscout URL rather than from this file.
nightscout_url="$(sed -n 's/^NIGHTSCOUT_URL=//p' /etc/aapsreview/env)"
echo "Done. The site is at ${nightscout_url%/}/review/"
