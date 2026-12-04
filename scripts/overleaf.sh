#!/bin/bash
# Keep overleaf/ in this repo and the live Overleaf project in step, in one command.
#
#   scripts/overleaf.sh pull            bring Overleaf edits into overleaf/ (never overwrites local edits)
#   scripts/overleaf.sh push "message"  pull, then commit overleaf/, push to main, wait for the sync
#
# Needs a local clone of the Overleaf project (git login stored in the keychain). Default location:
# next to the main checkout, as nlp-final-project-overleaf. Override with OVERLEAF_CLONE.
# Push skips global git hooks (the producer-tag sound) and plays ~/.claude/sounds/c_push.wav instead.
# Prints one line per step; exits non-zero and changes nothing more if Overleaf and local both edited a file.

set -euo pipefail

REPO=$(git rev-parse --show-toplevel)
MAIN=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
CLONE=${OVERLEAF_CLONE:-$(dirname "$MAIN")/nlp-final-project-overleaf}
SOUND="$HOME/.claude/sounds/c_push.wav"
SKIP='^(README\.md|Proposal\.tex|figures/\.gitkeep)$'   # files that live on only one side

die() { echo "overleaf: $*" >&2; exit 1; }
[ -d "$CLONE/.git" ] || die "no Overleaf clone at $CLONE (set OVERLEAF_CLONE)"

pull_clone() {
  GIT_TERMINAL_PROMPT=0 git -C "$CLONE" -c http.version=HTTP/1.1 pull --ff-only -q \
    || die "could not pull Overleaf (login or network)"
}

# Take every Overleaf edit into overleaf/. A file differs either because Overleaf changed it (local file is
# still as committed: copy it in) or because we changed it locally (Overleaf still has the committed
# version: keep ours). If both changed, stop.
merge_in() {
  local taken=0 conflict=0 f ol loc head
  while IFS= read -r f; do
    [[ "$f" =~ $SKIP ]] && continue
    ol="$CLONE/$f"; loc="$REPO/overleaf/$f"
    [ -f "$ol" ] || continue
    if [ -f "$loc" ] && cmp -s "$ol" "$loc"; then continue; fi
    head=$(git -C "$REPO" show "HEAD:overleaf/$f" 2>/dev/null | shasum | cut -c1-40 || true)
    if [ ! -f "$loc" ] || [ "$(shasum < "$loc" | cut -c1-40)" = "$head" ]; then
      mkdir -p "$(dirname "$loc")"; cp "$ol" "$loc"; echo "took from Overleaf: $f"; taken=$((taken + 1))
    elif [ "$(shasum < "$ol" | cut -c1-40)" = "$head" ]; then
      :  # only we changed it
    else
      echo "CONFLICT (edited on Overleaf and here): $f" >&2; conflict=1
    fi
  done < <(cd "$CLONE" && git ls-files)
  [ $conflict -eq 0 ] || die "resolve the conflicts above first; nothing was pushed"
  echo "pulled Overleaf $(git -C "$CLONE" log -1 --format=%h), took $taken file(s)"
}

wait_for_sync() {
  local sha=$1 id="" r=""
  for _ in $(seq 1 15); do
    id=$(gh run list --workflow overleaf-sync.yml --commit "$sha" --json databaseId -q '.[0].databaseId' 2>/dev/null || true)
    [ -n "$id" ] && break; sleep 4
  done
  [ -n "$id" ] || die "pushed ${sha:0:7}, but no sync run showed up"
  for _ in $(seq 1 30); do
    r=$(gh run view "$id" --json status,conclusion -q '.status+" "+.conclusion')
    [[ "$r" == completed* ]] && break; sleep 4
  done
  echo "sync run $id: $r"
  [[ "$r" == "completed success" ]] || die "sync did not succeed"
  pull_clone
}

cmd=${1:-}
case "$cmd" in
  pull)
    pull_clone; merge_in ;;
  push)
    msg=${2:-}; [ -n "$msg" ] || die 'usage: scripts/overleaf.sh push "message"'
    pull_clone; merge_in
    git -C "$REPO" add overleaf/
    git -C "$REPO" diff --cached --quiet && die "nothing to push in overleaf/"
    git -C "$REPO" commit -q -m "$msg" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
    git -C "$REPO" fetch -q
    git -C "$REPO" rebase -q origin/main
    git -C "$REPO" -c core.hooksPath=/dev/null push -q origin HEAD:main
    [ -f "$SOUND" ] && (afplay "$SOUND" >/dev/null 2>&1 &)
    sha=$(git -C "$REPO" rev-parse HEAD); echo "pushed ${sha:0:7}"
    wait_for_sync "$sha" ;;
  *)
    die 'usage: scripts/overleaf.sh pull | push "message"' ;;
esac
