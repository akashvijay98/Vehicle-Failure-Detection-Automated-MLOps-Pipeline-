#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${AWS_DEFAULT_REGION:?Set AWS_DEFAULT_REGION to your AWS project region}"
export AWS_REGION="$AWS_DEFAULT_REGION"
account=$(aws sts get-caller-identity --query Account --output text)
registry="$account.dkr.ecr.$AWS_DEFAULT_REGION.amazonaws.com"
repo=scania-aps
tag=$(date -u +%Y%m%d%H%M%S)
image="$registry/$repo:$tag"
if ! lookup_error=$(aws ecr describe-repositories --repository-names "$repo" 2>&1 >/dev/null); then
    if [[ "$lookup_error" != *"(RepositoryNotFoundException)"* ]]; then
        printf '%s\n' "$lookup_error" >&2
        exit 1
    fi
    aws ecr create-repository --repository-name "$repo" --image-tag-mutability IMMUTABLE >&2
fi
docker build --platform linux/amd64 --provenance=false -t "$image" . >&2
# Use a read-only credential helper for this push. Keep the token off disk.
docker_config=$(mktemp -d)
trap 'rm -rf -- "$docker_config"' EXIT
context=$(docker context show)
contexts="${DOCKER_CONFIG:-$HOME/.docker}/contexts"
if [[ -d "$contexts" ]]; then
    ln -s "$contexts" "$docker_config/contexts"
fi
printf '{"credHelpers":{"%s":"scania-ecr"}}\n' "$registry" > "$docker_config/config.json"
cat > "$docker_config/docker-credential-scania-ecr" <<'HELPER'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 == get && $(cat) == "$ECR_REGISTRY" ]] || exit 1
password=$(aws ecr get-login-password)
printf '{"Username":"AWS","Secret":"%s"}\n' "$password"
HELPER
chmod 700 "$docker_config/docker-credential-scania-ecr"
ECR_REGISTRY="$registry" PATH="$docker_config:$PATH" \
    docker --config "$docker_config" --context "$context" push "$image" >&2
echo "$image"
