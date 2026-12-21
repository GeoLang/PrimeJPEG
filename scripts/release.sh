#!/usr/bin/env bash
# release.sh : automates a PrimeJPEG release end to end.
#
#   scripts/release.sh <major|minor|patch|X.Y.Z> [options]
#
#   scripts/release.sh patch                        bump X.Y.(Z+1), tag, wait for release workflow, bump website
#   scripts/release.sh minor                        bump X.(Y+1).0, tag, wait for release workflow, bump website
#   scripts/release.sh major                        bump (X+1).0.0, tag, wait for release workflow, bump website
#   scripts/release.sh <X.Y.Z>                      release an explicit semver version
#
# Options:
#   --prepare-only                                  bump packages + Cargo.lock + CHANGELOG.md and check
#   --website-only                                  bump website package + docs for an already-live X.Y.Z release
#   --no-push                                       edit/check locally without pushing commits or tags
#   --dry-run                                       print resolved version and exit without editing files
#   --yes, -y                                       skip confirmation prompts
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

usage() {
  sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-1}"
}

TARGET=""
MODE="full"
PUSH=1
YES=0
DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --prepare-only) MODE="prepare" ;;
    --website-only) MODE="website" ;;
    --no-push) PUSH=0 ;;
    --dry-run) DRY_RUN=1; PUSH=0 ;;
    --yes|-y) YES=1 ;;
    -h|--help) usage 0 ;;
    -*) echo "error: unknown option '$1'" >&2; usage 1 ;;
    *)
      [ -z "$TARGET" ] || { echo "error: unexpected argument '$1'" >&2; usage 1; }
      TARGET="$1"
      ;;
  esac
  shift
done

[ -n "$TARGET" ] || usage 1

current_version() {
  python3 - <<'PY'
import pathlib, re
m = re.search(r'^\[workspace\.package\]\nversion = "([^"]+)"', pathlib.Path("Cargo.toml").read_text(), re.MULTILINE)
if not m:
    raise SystemExit("error: could not read workspace version from Cargo.toml")
print(m.group(1))
PY
}

resolve_version() {
  local target="$1"
  local cur
  cur="$(current_version)"
  case "$target" in
    major|minor|patch)
      if [ "$MODE" = "website" ]; then
        echo "error: --website-only requires an explicit X.Y.Z version (current Cargo.toml is $cur)" >&2
        exit 1
      fi
      python3 - "$cur" "$target" <<'PY'
import sys
cur, kind = sys.argv[1], sys.argv[2]
parts = cur.split(".")
if len(parts) != 3 or not all(p.isdigit() for p in parts):
    raise SystemExit(f"error: unsupported current version '{cur}'")
maj, min_, pat = map(int, parts)
if kind == "major":
    print(f"{maj + 1}.0.0")
elif kind == "minor":
    print(f"{maj}.{min_ + 1}.0")
else:
    print(f"{maj}.{min_}.{pat + 1}")
PY
      ;;
    [0-9]*.[0-9]*.[0-9]*)
      if ! python3 - "$target" <<'PY'
import re, sys
if not re.fullmatch(r'(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)', sys.argv[1]):
    sys.exit(1)
PY
      then
        echo "error: invalid version '$target' (expected major, minor, patch, or X.Y.Z)" >&2
        exit 1
      fi
      echo "$target"
      ;;
    *)
      echo "error: invalid version '$target' (expected major, minor, patch, or X.Y.Z)" >&2
      exit 1
      ;;
  esac
}

VERSION="$(resolve_version "$TARGET")"
echo "release version: $VERSION (current Cargo.toml: $(current_version), mode: $MODE)"
[ "$DRY_RUN" -eq 1 ] && exit 0

confirm() {
  [ "$YES" -eq 1 ] && return 0
  printf '%s [y/N] ' "$1"
  read -r reply
  case "$reply" in
    [yY]|[yY][eE][sS]) return 0 ;;
    *) echo "aborted." >&2; exit 1 ;;
  esac
}

require_clean_main() {
  [ "$PUSH" -eq 1 ] || return 0
  if [ -n "$(git status --porcelain)" ]; then
    echo "error: working tree is not clean" >&2
    git status --short >&2
    exit 1
  fi
  local branch
  branch="$(git rev-parse --abbrev-ref HEAD)"
  if [ "$branch" != "main" ]; then
    echo "error: must be on main branch to push (currently on $branch)" >&2
    exit 1
  fi
}

bump_packages() {
  if git rev-parse "v$VERSION" >/dev/null 2>&1; then
    echo "error: tag v$VERSION already exists" >&2
    exit 1
  fi
  python3 - "$VERSION" <<'PY'
import pathlib, re, sys

ver = sys.argv[1]

def sub_exact(path, pattern, repl, count=1):
    p = pathlib.Path(path)
    text = p.read_text()
    new, n = re.subn(pattern, repl, text, count=count, flags=re.MULTILINE)
    if n != count:
        raise SystemExit(f"error: expected {count} match(es) in {path}, got {n}")
    p.write_text(new)

sub_exact(
    "Cargo.toml",
    r'^(\[workspace\.package\]\nversion = ")[^"]+(")',
    rf'\g<1>{ver}\g<2>',
)
for crate in ("primejpeg-cli", "primejpeg-capi", "primejpeg-openjp2"):
    sub_exact(
        f"crates/{crate}/Cargo.toml",
        r'^(primejpeg = \{ path = "\.\./primejpeg", version = ")[^"]+(" \})',
        rf'\g<1>{ver}\g<2>',
    )
sub_exact(
    "crates/primejpeg-node/package.json",
    r'^(\s*"version": ")[^"]+(",)',
    rf'\g<1>{ver}\g<2>',
)
sub_exact(
    "crates/primejpeg-python/pyproject.toml",
    r'^(\[project\]\nname = "primejpeg"\nversion = ")[^"]+(")',
    rf'\g<1>{ver}\g<2>',
)

cl = pathlib.Path("CHANGELOG.md")
cl_text = cl.read_text()
if f"## {ver}\n" not in cl_text:
    m = re.search(r'^## Unreleased\n+(.*?)(?=^## |\Z)', cl_text, flags=re.MULTILINE | re.DOTALL)
    if not m or not m.group(1).strip():
        raise SystemExit(f"error: add release notes under '## Unreleased' (or '## {ver}') in CHANGELOG.md first")
    cl_text = cl_text.replace("## Unreleased", f"## {ver}", 1)
    cl.write_text(cl_text)
PY

  cargo check --workspace --all-targets
  cargo fmt --all --check
  cargo clippy --workspace --all-targets -- -D warnings
}

wait_for_release() {
  local sha="$1"
  command -v gh >/dev/null || { echo "error: gh CLI required to wait for release workflow" >&2; exit 1; }
  echo "waiting for release workflow on commit $sha..."
  local run_id=""
  for _ in $(seq 1 30); do
    run_id="$(gh run list --workflow release.yml --limit 10 --json databaseId,headSha --jq ".[] | select(.headSha==\"$sha\") | .databaseId" | head -n 1 || true)"
    [ -n "$run_id" ] && break
    sleep 4
  done
  if [ -z "$run_id" ]; then
    echo "error: could not find release workflow run for $sha" >&2
    exit 1
  fi
  gh run watch "$run_id" --exit-status
}

bump_website() {
  # Prefer Homebrew newer node if default node is older than Astro's minimum.
  if [ -d /opt/homebrew/opt/node/bin ]; then
    export PATH="/opt/homebrew/opt/node/bin:$PATH"
  fi
  local date_label
  date_label="$(date '+%b %Y')"
  python3 - "$VERSION" "$date_label" <<'PY'
import pathlib, re, sys

ver, date_label = sys.argv[1], sys.argv[2]

def sub_re(path, pattern, repl):
    p = pathlib.Path(path)
    text = p.read_text()
    new, _ = re.subn(pattern, repl, text)
    p.write_text(new)

sub_re(
    "website/package.json",
    r'("primejpeg-wasm":\s*"\^)[0-9]+\.[0-9]+\.[0-9]+(")',
    rf'\g<1>{ver}\g<2>',
)
sub_re(
    "website/src/pages/compare.astro",
    r"(\['Latest release',\s*')[0-9]+\.[0-9]+\.[0-9]+,\s*[^']+(')",
    rf"\g<1>{ver}, {date_label}\g<2>",
)

doc_files = [
    "website/src/content/docs/docs/index.mdx",
    "website/src/content/docs/docs/install.mdx",
    "website/src/content/docs/docs/quickstart.mdx",
    "website/src/content/docs/docs/libraries/wasm.mdx",
    "website/src/content/docs/docs/libraries/c.mdx",
    "website/src/content/docs/docs/libraries/others.mdx",
]
for f in doc_files:
    sub_re(f, r'primejpeg-wasm@[0-9]+\.[0-9]+\.[0-9]+', f'primejpeg-wasm@{ver}')
    sub_re(f, r'/releases/download/v[0-9]+\.[0-9]+\.[0-9]+/', f'/releases/download/v{ver}/')
    sub_re(f, r'primejpeg-v[0-9]+\.[0-9]+\.[0-9]+-', f'primejpeg-v{ver}-')
    sub_re(f, r'\bprimejpeg [0-9]+\.[0-9]+\.[0-9]+\b', f'primejpeg {ver}')
    sub_re(f, r'(`pj_version\(\)` \| The library\'s version, such as `")[0-9]+\.[0-9]+\.[0-9]+(")', rf'\g<1>{ver}\g<2>')
PY

  npm --prefix website install --no-audit --no-fund
  ASTRO_TELEMETRY_DISABLED=1 npm --prefix website run build
}

require_clean_main

if [ "$MODE" = "prepare" ] || [ "$MODE" = "full" ]; then
  bump_packages
  if [ "$MODE" = "prepare" ]; then
    git status --short
    exit 0
  fi
  if [ "$PUSH" -eq 1 ]; then
    confirm "Commit 'chore: $VERSION', tag 'v$VERSION', and push to origin/main?"
    git add CHANGELOG.md Cargo.lock Cargo.toml \
      crates/primejpeg-cli/Cargo.toml crates/primejpeg-capi/Cargo.toml \
      crates/primejpeg-openjp2/Cargo.toml crates/primejpeg-node/package.json \
      crates/primejpeg-python/pyproject.toml
    git commit -m "chore: $VERSION"
    git tag "v$VERSION"
    git push origin main "v$VERSION"
    wait_for_release "$(git rev-parse HEAD)"
  fi
fi

if [ "$MODE" = "website" ] || [ "$MODE" = "full" ]; then
  bump_website
  if [ "$PUSH" -eq 1 ] && [ -n "$(git status --porcelain website)" ]; then
    confirm "Commit 'chore: update website for $VERSION' and push to origin/main?"
    git add website/package.json website/package-lock.json website/src
    git commit -m "chore: update website for $VERSION"
    git push origin main
  fi
fi
