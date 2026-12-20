#!/bin/sh
# Round-trip the TLS1 stream (compress-cm) on the held-out enwik9 slices used by check.sh.
# TLS1 sizes depend on the build, so they are printed, not compared; a failed round trip fails.
# Takes about 1.3-1.5x as long as check.sh.
set -eu
enwik9="${1:?usage: scripts/check_tls.sh path/to/enwik9}"
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
bin="${ISA_NET_BIN:-$root/build/isa-net-m4}"
tmp=$(mktemp -d /tmp/isa-net-check-tls.XXXXXX)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
status=0
# The validation slice decodes with decompress-cm, the test slice with decompress-auto.
for spec in "909000000 validation decompress-cm" "959000000 test decompress-auto"; do
  set -- $spec
  dd if="$enwik9" of="$tmp/in" bs=1000000 skip=$(( $1 / 1000000 )) count=1 2>/dev/null || {
    echo "FAIL: cannot read $enwik9"; exit 1
  }
  if [ "$(wc -c < "$tmp/in" | tr -d ' ')" != 1000000 ]; then
    echo "FAIL enwik9[$1:+1MB] ($2): could not read a full 1 MB slice (is this enwik9?)"; exit 1
  fi
  if "$bin" compress-cm "$tmp/in" "$tmp/p.tls" && "$bin" "$3" "$tmp/p.tls" "$tmp/out" \
      && cmp -s "$tmp/in" "$tmp/out"; then
    echo "ok   TLS1 enwik9[$1:+1MB] ($2): $(wc -c < "$tmp/p.tls" | tr -d ' ') bytes, exact round trip ($3)"
  else
    echo "FAIL TLS1 enwik9[$1:+1MB] ($2): round trip"; status=1
  fi
done
exit $status
