#!/usr/bin/env bash
# Run as root on the trial instance after copying the source and serving artifacts.
set -euo pipefail

root=/opt/playlist-lab
app="$root/app"
artifacts="$root/artifacts"
encoder="$root/encoder-venv"
service_user=playlist-lab

if (( EUID != 0 )); then
    printf 'Run this script with sudo on the trial instance.\n' >&2
    exit 1
fi

for file in index/index.faiss index/catalog.json index/metadata.json \
    evaluation-app-lookup.sqlite clap.npz seed-youtube-clap.npz SHA256SUMS; do
    if [[ ! -r "$artifacts/$file" ]]; then
        printf 'Missing serving artifact: %s\n' "$artifacts/$file" >&2
        exit 1
    fi
done
(cd "$artifacts" && sha256sum --check SHA256SUMS)
# The retrieval unit always passes --arm-data (the bundle below), so that bundle is required.
arm_bundle=$(sed -n 's/.*--arm-data \([^ ]*\).*/\1/p' "$app/deploy/aws/playlist-lab-retrieval.service")
if [[ -z "$arm_bundle" || ! -r "$arm_bundle/SHA256SUMS" ]]; then
    printf 'Missing arm bundle: %s (export it with evaluation_app.stack_service and upload it)\n' \
        "${arm_bundle:-?}/SHA256SUMS" >&2
    exit 1
fi
(cd "$arm_bundle" && sha256sum --check SHA256SUMS)
chmod -R a+rX "$arm_bundle"   # rsync -rt keeps the uploader's umask; the service user must read it

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y ca-certificates curl ec2-instance-connect libgomp1 libsndfile1 python3.12 rsync

if [[ ! -x /usr/local/bin/uv ]]; then
    curl -fsSL https://astral.sh/uv/0.9.26/install.sh |
        env UV_UNMANAGED_INSTALL=/usr/local/bin sh
fi
uv=/usr/local/bin/uv
export UV_PYTHON_DOWNLOADS=never
cd "$app"
"$uv" sync --frozen --no-dev --python /usr/bin/python3.12
"$uv" pip install --python "$app/.venv/bin/python" 'waitress==3.0.2'
# Bundle-arm serving (stack, clap_plus) imports scipy and scikit-learn; kept out of the lockfile.
"$uv" pip install --python "$app/.venv/bin/python" \
    'scipy==1.18.1' 'scikit-learn==1.9.1' 'joblib==1.6.0' 'threadpoolctl==3.8.0'

"$uv" venv --allow-existing --python /usr/bin/python3.12 "$encoder"
"$uv" pip install --python "$encoder/bin/python" \
    --index https://download.pytorch.org/whl/cpu 'torch==2.14.1+cpu'
"$uv" pip install --python "$encoder/bin/python" \
    'transformers==5.17.0' 'numpy==2.4.6' 'librosa==0.11.0'

if ! id "$service_user" >/dev/null 2>&1; then
    useradd --system --user-group --no-create-home --home-dir /var/lib/playlist-lab \
        --shell /usr/sbin/nologin "$service_user"
fi
install -d -m 0750 -o "$service_user" -g "$service_user" /var/lib/playlist-lab
install -d -m 0750 -o root -g "$service_user" /etc/playlist-lab
units=(playlist-lab-encoder.service playlist-lab-retrieval.service playlist-lab-app.service)
for unit in "${units[@]}"; do
    install -m 0644 "$app/deploy/aws/$unit" "/etc/systemd/system/$unit"
done
systemd-analyze verify "${units[@]/#//etc/systemd/system/}"
systemctl daemon-reload
systemctl enable "${units[@]}"
systemctl restart "${units[@]}"
