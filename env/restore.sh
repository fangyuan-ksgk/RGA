#!/bin/bash
# Download checkpoints and traces from the GitHub release into the repo layout. Set GITHUB_TOKEN only to avoid rate limits. Run from the repo root.
set -euo pipefail
API=https://api.github.com/repos/fangyuan-ksgk/RGA; H="${GITHUB_TOKEN:+Authorization: token $GITHUB_TOKEN}"; H="${H:-X-No-Auth: 1}"
for TAG in ckpt-v3 data-v3; do
  curl -sfL -H "$H" $API/releases/tags/$TAG | python3 -c 'import json,sys; [print(a["id"],a["name"]) for a in json.load(sys.stdin)["assets"]]' | while read -r id name; do
    case $name in
      SHA256SUMS*) out=env/$name;;
      study*__*.pt) out=ckpt_idx/${name/__//};;
      *) out=_download/$name;;
    esac
    [ -s "$out" ] && continue
    mkdir -p "$(dirname "$out")"; echo "$name"; curl -sfL -H "$H" -H "Accept: application/octet-stream" -o "$out.part" $API/releases/assets/$id; mv "$out.part" "$out"
    case $name in *.tar.zst) tar --zstd -xf "$out" && rm "$out" && touch "$out.done";; esac
  done
done
