#!/usr/bin/env bash
# Pull the lean experiment data set from Babel to the DGX (idempotent, resumable).
#
# Usage: scripts/babel/pull_data.sh [DEST]      (DEST defaults to $MLIP_DATA or ~/mlip-data)
#
# /data/user_data is mounted only on compute nodes, so this holds a CPU sleeper
# job via Babel's node-alloc helper (name: mlip-pull) and rsyncs through it.
# Re-run after preemption; rsync resumes. Stop the job afterwards with:
#   ssh babel '~/.claude/scripts/node-alloc.sh stop --name mlip-pull'
set -euo pipefail

DEST="${1:-${MLIP_DATA:-$HOME/mlip-data}}"
BABEL_USER="${BABEL_USER:-ksnair}"
KS=/data/user_data/ksnair/mlip
HP=/data/user_data/hpoonia/mlip

# source path on the node -> destination relative to DEST
SOURCES=(
  "$HP/aws-serving-v1/|serving"
  "$HP/retrieval/mpd-v1/snapshot/tracks.sqlite|snapshot/tracks.sqlite"
  "$HP/retrieval/mpd-v1/snapshot/manifest.json|snapshot/manifest.json"
  "$KS/embeddings/ytm-eval/|ytm-eval"
  "$KS/data/mpd/archive.zip|mpd/archive.zip"
  "$KS/data/mpd/archive.source.json|mpd/archive.source.json"
  "$KS/data/mpd/catalog.sqlite|mpd/catalog.sqlite"
  "$KS/data/mpd/catalog.summary.json|mpd/catalog.summary.json"
)
# Readable from the login node (no job needed).
LOGIN_SOURCES=(
  "/home/hpoonia/mlip/data/retrieval/|reports/hpoonia-retrieval"
)

read -r JOB NODE < <(ssh -o BatchMode=yes babel \
  "~/.claude/scripts/node-alloc.sh start --name mlip-pull --cpus 4 --mem 8G --time 2-00:00:00")
echo "using job $JOB on $NODE"
SSH_NODE="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -J babel"
REMOTE="$BABEL_USER@$NODE"

for entry in "${SOURCES[@]}"; do   # fail fast on unreadable sources
  src="${entry%%|*}"
  $SSH_NODE "$REMOTE" "test -r '$src'" || { echo "not readable on $NODE: $src" >&2; exit 1; }
done

mkdir -p "$DEST"
for entry in "${SOURCES[@]}"; do
  src="${entry%%|*}"; dst="$DEST/${entry##*|}"
  mkdir -p "$(dirname "$dst")"
  rsync -a --partial --info=progress2 -e "$SSH_NODE" "$REMOTE:$src" "$dst"
done
for entry in "${LOGIN_SOURCES[@]}"; do
  src="${entry%%|*}"; dst="$DEST/${entry##*|}"
  mkdir -p "$dst"
  # Optional teammate reports: some files are not world-readable; warn, don't abort.
  rsync -a --partial -e "ssh -o BatchMode=yes" "babel:$src" "$dst" \
    || echo "warning: some files under $src were not readable (skipped)" >&2
done

# Verify the serving bundle against its own checksums.
(cd "$DEST/serving" && sha256sum -c SHA256SUMS)
echo "pulled into $DEST; write MANIFEST with: python scripts/babel/manifest.py $DEST"
