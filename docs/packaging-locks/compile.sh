#!/bin/bash
# usage: compile.sh <in-file(s)...> -o <out>   (the flags of tool/dwf's uv pip compile, Linux x86_64 target, Python 3.12)
exec uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_39 --generate-hashes --only-binary :all: --no-header --no-annotate --quiet --default-index https://pypi.org/simple "$@"
