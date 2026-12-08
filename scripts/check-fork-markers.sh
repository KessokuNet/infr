#!/usr/bin/env bash
# Check the `<!-- wired: ... -->` markers in docs/plan/reland-fork-features.md.
#
# A marker is the proof that a re-landed feature is still wired, not merely that
# its files survived: `sym:` is a symbol/env var/unit that must still be in the
# tree, `file:` a path that must exist, and `test:` a test function that must
# still be compiled. CI runs this so a merge that drops a feature's wiring fails
# here instead of being noticed months later.
set -euo pipefail

doc=docs/plan/reland-fork-features.md
fail=0

while IFS= read -r line; do
    payload=${line#*<!-- wired:}
    payload=${payload%%-->*}
    for token in $payload; do
        case $token in
            sym:*)
                value=${token#sym:}
                if ! grep -RFq --exclude-dir=target -- "$value" crates pkg; then
                    echo "::error file=$doc::marker sym:$value is not under crates/ or pkg/"
                    fail=1
                fi
                ;;
            file:*)
                path=${token#file:}
                if [[ ! -e $path ]]; then
                    echo "::error file=$doc::marker file:$path does not exist"
                    fail=1
                fi
                ;;
            test:*)
                name=${token#test:}
                if ! grep -RFq --exclude-dir=target -- "fn $name(" crates; then
                    echo "::error file=$doc::marker test:$name has no fn under crates/"
                    fail=1
                fi
                ;;
            *)
                echo "::error file=$doc::unknown marker token: $token"
                fail=1
                ;;
        esac
    done
done < <(grep -F '<!-- wired:' "$doc" || true)

if ((fail)); then
    exit 1
fi
echo "fork feature markers: ok"
