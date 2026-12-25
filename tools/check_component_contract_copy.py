#!/usr/bin/env python3
"""The Runtime's copy of the Model Component contract is the API repository's.

`magnetar-runtime/wit/model-component-graph.wit` is a copy of one released
version of the contract, which lives in
https://github.com/astorise/magnetar-component-api (`wit/<version>/`, immutable
once released: `openspec/changes/introduce-component-api`, task 3.1). This
check reads the version the Runtime's file declares and fails unless the file
is, byte for byte, the repository's file of that version at API_REV.

A new contract version is released in the API repository first; this check
then fails until API_REV is moved to a commit that has it and the Runtime's
file is updated to match, in one pull request.

    python3 tools/check_component_contract_copy.py
    python3 tools/check_component_contract_copy.py --api-file <path>   # offline
"""

import argparse
import hashlib
import http.client
import pathlib
import re
import sys
import time
import urllib.request

# A commit of magnetar-component-api that holds the version the Runtime serves.
API_REV = "9a23abf0d9e9cff1999fbbb318783787a1149622"
RUNTIME_FILE = pathlib.Path("magnetar-runtime/wit/model-component-graph.wit")
RAW = "https://raw.githubusercontent.com/astorise/magnetar-component-api/{rev}/wit/{version}/model-component-graph.wit"


def fetch(url: str) -> bytes:
    """The file at `url`. Only a 404, 401 or 403 says that it does not exist
    or may not be seen: any other failure is the network's or the server's,
    and is tried again."""
    pauses = [2, 5, 15]
    while True:
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except (http.client.IncompleteRead, http.client.BadStatusLine) as error:
            # Not OSError subclasses: a truncated or garbled answer is the
            # network's, and is tried again like any other transient failure.
            if not pauses:
                raise
            pause = pauses.pop(0)
            print(f"{url}: {error}; trying again in {pause} s", file=sys.stderr)
            time.sleep(pause)
        except OSError as error:
            if not pauses or getattr(error, "code", None) in (401, 403, 404):
                raise
            pause = pauses.pop(0)
            print(f"{url}: {error}; trying again in {pause} s", file=sys.stderr)
            time.sleep(pause)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--api-file", help="compare with this local file instead of fetching it")
    args = parser.parse_args()

    runtime = RUNTIME_FILE.read_bytes()
    match = re.search(rb"^package magnetar:model-component-graph@(\d+\.\d+\.\d+);", runtime, re.M)
    if not match:
        print(f"{RUNTIME_FILE} declares no `package magnetar:model-component-graph@<version>;`")
        return 1
    version = match.group(1).decode()

    if args.api_file:
        api = pathlib.Path(args.api_file).read_bytes()
        source = args.api_file
    else:
        source = RAW.format(rev=API_REV, version=version)
        try:
            api = fetch(source)
        except (OSError, http.client.IncompleteRead, http.client.BadStatusLine) as error:
            if getattr(error, "code", None) == 404:
                print(
                    f"magnetar-component-api has no wit/{version}/ at {API_REV}.\n"
                    "Release the version there first, then move API_REV in this script."
                )
            else:
                print(f"could not download {source}: {error}. Nothing was compared.")
            return 1

    if runtime == api:
        print(f"contract {version}: the Runtime's copy is the API repository's ({digest(api)[:16]})")
        return 0
    print(
        f"contract {version}: {RUNTIME_FILE} differs from the API repository's file\n"
        f"  Runtime {digest(runtime)}\n"
        f"  API     {digest(api)}  ({source})\n"
        "A released version never changes: if the Runtime's file was edited, the edit\n"
        "belongs in a new version of magnetar-component-api, released there first."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
