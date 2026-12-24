#!/bin/bash
# Fill a Zenodo draft with the packed files. Never publishes.
# Token on stdin; run on a machine that reaches zenodo.org:
#   upload_draft.sh DIST_DIR METADATA_JSON README [DRAFT_ID] < token
set -euo pipefail
umask 077
API=${ZENODO:-https://zenodo.org}/api/deposit/depositions
read -r T; H=$(mktemp); trap 'rm -f "$H"' EXIT; echo "Authorization: Bearer $T" > "$H"; unset T
dist=$1 meta=$2 readme=$3 id=${4:-}
if [ -z "$id" ]; then
  id=$(curl -sS --fail-with-body -H @"$H" -H "Content-Type: application/json" -d '{}' "$API" | python3 -c 'import json,sys;print(json.load(sys.stdin)["id"])')
fi
rec=$(curl -sS --fail-with-body -X PUT -H @"$H" -H "Content-Type: application/json" -d @"$meta" "$API/$id")
bucket=$(python3 -c 'import json,sys;d=json.load(sys.stdin);assert not d["submitted"];print(d["links"]["bucket"])' <<< "$rec")
echo "draft $id"
for f in "$readme" "$dist"/SHA256SUMS $(cut -c67- "$dist/SHA256SUMS" | sed "s|^|$dist/|"); do
  want=$(md5sum "$f" | cut -d' ' -f1)
  got=$(curl -sS --fail-with-body --retry 4 --retry-all-errors -H @"$H" -H "Content-Type: application/octet-stream" --upload-file "$f" "$bucket/$(basename "$f")" | python3 -c 'import json,sys;print(json.load(sys.stdin)["checksum"].split(":")[-1])')
  [ "$want" = "$got" ] && echo "ok $(basename "$f")" || { echo "MD5 differs: $f"; exit 1; }
done
curl -sS -H @"$H" "$API/$id" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["state"],"submitted",d["submitted"],len(d["files"]),"files",sum(f["filesize"] for f in d["files"])/1e9,"GB",d["links"]["html"])'
