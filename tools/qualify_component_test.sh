#!/usr/bin/env bash
# Tests of tools/qualify_component.sh's manifest rendering and help.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tool="$here/qualify_component.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

printf 'fresh component bytes\n' > "$work/component.wasm"
cat > "$work/template.yaml" <<'EOF'
schema: magnetar-component-artifact
artifact:
  digest:
    algorithm: sha256
    value: "__COMPONENT_DIGEST__"
wit:
  imports: []
EOF

digest="$($tool render-manifest "$work/component.wasm" "$work/template.yaml" "$work/rendered.yaml")"
if command -v sha256sum > /dev/null; then
  expected="sha256:$(sha256sum "$work/component.wasm" | awk '{print $1}')"
else
  expected="sha256:$(shasum -a 256 "$work/component.wasm" | awk '{print $1}')"
fi
[ "$digest" = "$expected" ]
grep -qF "value: \"$expected\"" "$work/rendered.yaml"
! grep -qF 'value: "__COMPONENT_DIGEST__"' "$work/rendered.yaml"

sed 's/value: "__COMPONENT_DIGEST__"/value: "sha256:invalid"/' \
  "$work/template.yaml" > "$work/invalid.yaml"
if "$tool" render-manifest "$work/component.wasm" "$work/invalid.yaml" \
  "$work/invalid-rendered.yaml" > /dev/null 2>&1; then
  echo "FAIL: a template without the digest placeholder was accepted" >&2
  exit 1
fi

mkdir "$work/fake-bin"
cat > "$work/fake-bin/sha256sum" <<'EOF'
#!/usr/bin/env bash
exit 1
EOF
chmod +x "$work/fake-bin/sha256sum"
if PATH="$work/fake-bin:$PATH" "$tool" render-manifest \
  "$work/component.wasm" "$work/template.yaml" "$work/failed-render.yaml" \
  > /dev/null 2>&1; then
  echo "FAIL: a hashing failure was accepted" >&2
  exit 1
fi

set +e
help="$($tool --help 2>&1)"
status=$?
set -e
[ "$status" -eq 2 ]
grep -qF 'render-manifest' <<< "$help"
grep -qF 'A Component is added by one `case` below' <<< "$help"

echo "all Component qualification tool checks passed"
