#!/bin/sh
# Only live execute can pin @mlld/run outside the installed agent's project root.
set -eu
agent=$(CDPATH='' cd -P "$(dirname "$0")" && pwd -P)
bin=${FIRMHAND_MLLD_BIN:-mlld}
workspace=$(pwd -P)

# A workspace binding does not perform Firmhand's project session preflight check.
dir=$workspace
while :; do
    if [ -e "$dir/mlld-config.json" ] || [ -L "$dir/mlld-config.json" ]; then
        echo 'Use firmhand -p for workspaces with an mlld project policy session.' >&2
        exit 1
    fi
    [ "$dir" != / ] || break
    dir=$(dirname "$dir")
done

umask 077
# mlld reserves --resume for unfinished program runs; this flag names a Firmhand conversation instead.
for arg do
    shift
    case $arg in
        --resume) arg=--session ;;
        --resume=*) arg=--session=${arg#*=} ;;
    esac
    set -- "$@" "$arg"
done
launch=$(MLLD_FIRMHAND_WORKSPACE="$workspace" MLLD_FIRMHAND_DATE=$(date +%Y%m%d-%H%M%S) \
    "$bin" --no-checkpoint "$agent/launch.mld" "$@")
newline='
'
IFS=' ' read -r credential mode sid provider base <<EOF
${launch%%"$newline"*}
EOF
launch=${launch#*"$newline"}
unset key
case $credential in
    OPENAI_API_KEY) key=${OPENAI_API_KEY:?Set OPENAI_API_KEY for standalone API key execution} ;;
    ANTHROPIC_API_KEY) key=${ANTHROPIC_API_KEY:?Set ANTHROPIC_API_KEY for standalone API key execution} ;;
    none) key='' ;;
    *) echo 'Invalid standalone credential selection' >&2; exit 1 ;;
esac
unset OPENAI_API_KEY ANTHROPIC_API_KEY
case $key in *"$newline"*) echo 'Expected a single-line API key' >&2; exit 1 ;; esac

sessions=${FIRMHAND_HOME:-"$HOME/.firmhand"}/sessions
mkdir -p "$sessions"
dir=$(cd -P "$sessions" && pwd -P)/$sid
if [ "$mode" = new ]; then
    mkdir "$dir" "$dir/.state"
    cp "$agent/prompt.md" "$dir/prompt.md"
    # Anchor history here even when FIRMHAND_HOME is inside a checkout.
    printf '{}\n' > "$dir/mlld-config.json"
elif [ ! -d "$dir/.state" ] || [ -L "$dir" ] || [ -L "$dir/.state" ]; then
    echo 'Unknown session ID' >&2; exit 1
fi
exec 9>>"$dir/.state/session.lock"
if command -v flock >/dev/null 2>&1; then
    flock -n 9 || { echo 'Session is busy' >&2; exit 1; }
else
    # macOS ships the flock system call but not the flock utility. The shell keeps descriptor 9 open.
    perl -e 'open my $f, ">&=9" or die; flock($f, 6) or die "Session is busy\n"'
fi
printf 'Session: %s\n' "$sid" >&2
tmp=$(mktemp -d "$dir/.state/save.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export MLLD_FIRMHAND_SESSION="$dir" MLLD_FIRMHAND_HISTORY="$tmp/history.json" MLLD_FIRMHAND_TMP="$tmp"
plan() {
    printf '%s\n' "$launch" | "$bin" --no-checkpoint "$agent/session-request.mld" "$@"
}
tape() {
    "$bin" tape "$@" --name history --host firmhand --session "$history" --base-path "$dir" --json || {
        echo "Session tape $1 failed" >&2; exit 1
    }
}
wire() { printf '%s' "$1" | tr -d '\n'; printf '\n'; }
history=$sid
if [ "$mode" = resume ]; then
    replay=$(plan --read)
    history=${replay%%"$newline"*}
    tape verify > "$tmp/verified.json"
    wire "${replay#*"$newline"}" | "$bin" serve live --stdio | tail -n 1 > "$tmp/history.json"
else
    mkdir "$tmp/context"
    ( . "$agent/discover.sh" )
fi
# Match Connection.identity and Driver.account_tag without placing the key in argv or the live protocol.
quote() { printf '%s' "$1" | sed 's/["\\]/\\&/g'; }
digest() {
    if command -v sha256sum >/dev/null 2>&1; then sum=$(sha256sum); else sum=$(shasum -a 256); fi
    printf '%s\n' "${sum%% *}"
}
quoted_base=$(quote "$base")
quoted_key=$(quote "$key")
identity=$({
    printf '["%s", "%s", ' "$provider" "$quoted_base"
    if [ "$credential" = none ]; then printf null; else printf '"%s"' "$quoted_key"; fi
    printf ']'
} | digest)
unset quoted_key
MLLD_FIRMHAND_ACCOUNT=$(printf 'firmhand:provider:%s:%s' "$history" "$identity" | digest)
export MLLD_FIRMHAND_ACCOUNT
transcript_sha() {
    if [ -L "$dir/transcript.json" ]; then echo 'Refusing linked transcript' >&2; exit 1; fi
    if [ -f "$dir/transcript.json" ]; then digest < "$dir/transcript.json"; fi
}
MLLD_FIRMHAND_SHA=$(transcript_sha)
request=$(plan)
# Raw skill excerpts must be gone before the first model-authored script can run.
if [ "$mode" = new ]; then rm -rf "$tmp/context"; fi

# Keep the credentialed process isolated from history, including the lock descriptor and all host callbacks.
mkfifo "$tmp/input" "$tmp/output"
(
    printf '%s\n' "$key" | env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" \
        MLLD_BOX="${MLLD_BOX:-on}" FIRMHAND_MLLD_BIN="$bin" /bin/sh -ec '
            if [ "$1" != none ]; then
                IFS= read -r "$1" <&3
                export "$1"
            fi
            exec "$FIRMHAND_MLLD_BIN" serve live --stdio 3<&-
        ' sh "$credential" 3<&0 < "$tmp/input" > "$tmp/output"
) 9>&- &
pid=$!
unset key
exec 4>"$tmp/input" 5<"$tmp/output"
wire "$request" >&4
opened=no
while IFS= read -r frame <&5; do
    case $frame in
        *'"host:call"'*) MLLD_FIRMHAND_CURRENT=$(transcript_sha); export MLLD_FIRMHAND_CURRENT ;;
    esac
    packet=$(printf '%s\n' "$frame" | "$bin" --no-checkpoint "$agent/session-store.mld")
    case ${packet%%"$newline"*} in
        skip) continue ;;
        done)
            exec 4>&-
            wait "$pid"
            if [ "$opened" = yes ]; then tape close >/dev/null; fi
            if [ -f "$tmp/meta.json" ]; then mv "$tmp/meta.json" "$dir/.state/meta.json"; fi
            printf '%s\n' "${packet#*"$newline"}"
            exit 0 ;;
        read) MLLD_FIRMHAND_SHA=$MLLD_FIRMHAND_CURRENT ;;
        image)
            result=$(printf '%s\n' "${packet#*"$newline"}" | \
                /bin/sh "$agent/image.sh" "$workspace" "$dir" "$tmp" "${TMPDIR:-/tmp}") ||
                result='could not read image.'
            reply=$(printf '%s' "$result" | "$bin" --no-checkpoint "$agent/session-store.mld" --image-reply)
            wire "$reply" >&4
            unset result reply
            continue ;;
        save) ;;
        *) echo 'Invalid session callback' >&2; exit 1 ;;
    esac
    if [ -f "$tmp/transcript.json" ]; then
        current=$(transcript_sha)
        if [ "$current" != "$MLLD_FIRMHAND_SHA" ]; then
            echo 'Transcript changed during save. Resume to load the edit.' >&2
            exit 1
        fi
        MLLD_FIRMHAND_SHA=$(digest < "$tmp/transcript.json")
    fi
    if [ -f "$tmp/records" ]; then
        if [ "$opened" = no ]; then tape open >/dev/null; opened=yes; fi
        cut -c 2- "$tmp/records" > "$tmp/batch"
        tape record --batch - < "$tmp/batch" >/dev/null
        rm "$tmp/records" "$tmp/batch"
    fi
    if [ -f "$tmp/journal" ]; then
        if [ -L "$dir/log" ] || [ -L "$dir/log/journal.jsonl" ]; then echo 'Refusing linked journal' >&2; exit 1; fi
        mkdir -p "$dir/log"
        cut -c 2- "$tmp/journal" >> "$dir/log/journal.jsonl"
        rm "$tmp/journal"
    fi
    for file in session.json config.json task.md transcript.json; do
        if [ -f "$tmp/$file" ]; then mv "$tmp/$file" "$dir/$file"; fi
    done
    if [ -f "$tmp/meta.json" ]; then mv "$tmp/meta.json" "$dir/.state/meta.json"; fi
    wire "${packet#*"$newline"}" >&4
done
echo 'Standalone workspace launch failed' >&2
exit 1
