# Removes secrets and personal data from the environment before running experiments.
#
#   source scripts/safe_env.sh
#
# Why: minerva.pipelines.base (public Minerva) saves ALL environment variables in the
# run_*.yaml of every execution. Without this filter, tokens, API keys or e-mails exported in
# the shell end up in thousands of log files under paper_runs/logs.
#
# Only variable NAMES are printed, never values. Training needs none of the removed variables.
# Source it in a subshell or script: it unsets variables in the current shell.

_gan_ssl_sensitive='(TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|AUTH|COOKIE|EMAIL|_PAT$|^GH_|^GITHUB_|^GITLAB_|^GIT_|^AWS_|^AZURE_|^GOOGLE_|^GCP_|^HF_|^HUGGING|^OPENAI|^ANTHROPIC|^WANDB_|^NETRC|^SSH_)'
_gan_ssl_removed=()
for _v in $(compgen -e); do
  if printf '%s' "$_v" | grep -qiE "$_gan_ssl_sensitive"; then
    unset "$_v" 2>/dev/null && _gan_ssl_removed+=("$_v")
  fi
done
if [ "${#_gan_ssl_removed[@]}" -gt 0 ]; then
  echo "[safe_env] removed ${#_gan_ssl_removed[@]} sensitive variable(s) from the environment: ${_gan_ssl_removed[*]}"
else
  echo "[safe_env] no sensitive variables found in the environment"
fi
unset _v _gan_ssl_sensitive _gan_ssl_removed
