#!/bin/bash
# AntiSabotage: send the user's message verbatim to the Antigravity CLI (Gemini) and print its reply verbatim.
# One persistent agy conversation (id kept in conversation_id next to this script), workspace ~/rga_evict, agy's own default mode and settings (no restrictions added by Claude).
# Usage: ask.sh "<message>"    (or the message on stdin)
D=$(dirname "$(readlink -f "$0")"); ID_FILE=$D/conversation_id; AGY=$HOME/.local/bin/agy
MSG=${1-$(cat)}
[ -n "$MSG" ] || { echo "ask.sh: empty message" >&2; exit 2; }
cd "$HOME/rga_evict" || exit 1
ARGS=(-p "$MSG" --output-format json)
[ -s "$ID_FILE" ] && ARGS+=(--conversation "$(cat "$ID_FILE")")
OUT=$("$AGY" "${ARGS[@]}" 2>"$D/last_stderr.log")
RC=$?
printf '%s' "$OUT" | python3 -c '
import json, sys
raw = sys.stdin.read(); idf = sys.argv[1]
try: j = json.loads(raw[raw.index("{"):])
except Exception: sys.stdout.write("[agy returned non-JSON output]\n" + raw); sys.exit(1)
if j.get("conversation_id"): open(idf, "w").write(j["conversation_id"])
if j.get("status") != "SUCCESS": sys.stdout.write("[agy status: %s]\n" % j.get("status"))
sys.stdout.write(j.get("response", ""))
if j.get("denied_actions"): sys.stdout.write("\n[agy was denied: %s]\n" % ", ".join(d.get("display_name", d.get("action", "?")) for d in j["denied_actions"]))
' "$ID_FILE" || { echo; echo "[exit $RC; stderr: $(tail -c 500 "$D/last_stderr.log")]"; }
