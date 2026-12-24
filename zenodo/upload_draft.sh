#!/bin/bash
# Fill a Zenodo draft with the packed files. Never publishes.
# Files that already match are skipped, so it can be run again with DRAFT_ID.
# Token on stdin; run on a machine that reaches zenodo.org:
#   upload_draft.sh DIST_DIR METADATA_JSON README [DRAFT_ID] < token
set -euo pipefail
umask 077
API=${ZENODO:-https://zenodo.org}/api/deposit/depositions
read -r T; H=$(mktemp); trap 'rm -f "$H" "$H.json"' EXIT; echo "Authorization: Bearer $T" > "$H"; unset T
dist=$1 meta=$2 readme=$3 id=${4:-}
if [ -z "$id" ]; then
  id=$(curl -sS --fail-with-body -H @"$H" -H "Content-Type: application/json" -d '{}' "$API" | python3 -c 'import json,sys;print(json.load(sys.stdin)["id"])')
fi
rec=$(curl -sS --fail-with-body -X PUT -H @"$H" -H "Content-Type: application/json" -d @"$meta" "$API/$id")
bucket=$(python3 -c 'import json,sys;d=json.load(sys.stdin);assert not d["submitted"];print(d["links"]["bucket"])' <<< "$rec")
echo "draft $id"
# md5 of a file in the draft, empty if it isn't there
remote() {
  curl -sS --fail --retry 5 --retry-all-errors -o "$H.json" -H @"$H" "$API/$id"
  python3 -c 'import json,sys
print(next((f["checksum"].split(":")[-1] for f in json.load(open(sys.argv[1]))["files"] if f["filename"] == sys.argv[2]), ""))' "$H.json" "$1"
}
for f in "$readme" "$dist"/SHA256SUMS $(cut -c67- "$dist/SHA256SUMS" | sed "s|^|$dist/|"); do
  n=$(basename "$f"); want=$(md5sum "$f" | cut -d' ' -f1)
  for try in 1 2 3 4 5; do
    [ "$(remote "$n")" = "$want" ] && { echo "ok $n"; continue 2; }
    curl -sS --fail -o /dev/null -H @"$H" -H "Content-Type: application/octet-stream" --upload-file "$f" "$bucket/$n" || sleep $((try * 20))
  done
  [ "$(remote "$n")" = "$want" ] && echo "ok $n" || { echo "failed: $n"; exit 1; }
done
curl -sS -H @"$H" "$API/$id" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["state"],"submitted",d["submitted"],len(d["files"]),"files",sum(f["filesize"] for f in d["files"])/1e9,"GB",d["links"]["html"])'
