#!/bin/bash
# Bring upstream changes into this fork.
#
# Branch layout:
#   master            exact mirror of ashalliants/ninfer-3090 master (fast-forward only, never commit here)
#   ppc64le-cuda12.4  the ppc64le / CUDA 12.4 port: a few commits rebased on top of master
#
# Usage (from the repository root, with push access to the fork):
#   scripts/ppc64le/sync-upstream.sh            # fetch, fast-forward master, rebase the port, push both
#   NO_PUSH=1 scripts/ppc64le/sync-upstream.sh  # same, without pushing
set -euo pipefail

PORT_BRANCH=${PORT_BRANCH:-ppc64le-cuda12.4}
UPSTREAM_URL=${UPSTREAM_URL:-https://github.com/ashalliants/ninfer-3090.git}

cd "$(git rev-parse --show-toplevel)"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "Uncommitted changes: commit or stash first" >&2; exit 1; }
git remote get-url upstream >/dev/null 2>&1 || git remote add upstream "$UPSTREAM_URL"

git fetch upstream
git fetch origin

echo "=== master <- upstream/master (fast-forward)"
git checkout -q master
git merge --ff-only upstream/master

echo "=== $PORT_BRANCH rebased on master"
git checkout -q "$PORT_BRANCH"
before=$(git rev-parse HEAD)
if ! git rebase master; then
  echo "Rebase conflict: resolve the files, 'git add' them, then 'git rebase --continue'" >&2
  echo "(or 'git rebase --abort' to go back to $before)" >&2
  exit 1
fi
git log --oneline master..HEAD

if [[ "${NO_PUSH:-0}" != 1 ]]; then
  git push origin master
  git push --force-with-lease origin "$PORT_BRANCH"
fi
echo "Done. Rebuild in the VM: scripts/ppc64le/build.sh (SKIP_DEPS=1 if the dependencies are built)"
