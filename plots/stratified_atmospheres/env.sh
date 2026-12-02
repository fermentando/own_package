# Source this file (e.g. from ~/.bashrc) to make the stratified-atmospheres
# scripts importable from anywhere:
#     source /u/ferhi/own_package/plots/stratified_atmospheres/env.sh
#
# Scripts import each other by bare module name (from tgrow_vs_mach import ...),
# so athenapk/ and every code folder below this one go on PYTHONPATH.
# Generated-output folders, notebooks and archive/ are left out.

_sa_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_sa_pkg="$(cd -- "$_sa_dir/../.." && pwd)"

_sa_paths="$_sa_pkg/athenapk"
while IFS= read -r _d; do
    _sa_paths="$_sa_paths:$_d"
done < <(find "$_sa_dir" -mindepth 1 -type d \
    \( -name '.*' -o -name __pycache__ -o -name figures -o -name data -o -name logs \
       -o -name results_cache -o -name notebooks -o -name archive \) -prune \
    -o -type d -print | sort)

# Drop any earlier own_package entries, then prepend the new ones.
_sa_rest="$(printf '%s' "${PYTHONPATH:-}" | tr ':' '\n' | grep -v "own_package" | paste -sd: -)"
export PYTHONPATH="$_sa_paths${_sa_rest:+:$_sa_rest}"

unset _sa_dir _sa_pkg _sa_paths _sa_rest _d
