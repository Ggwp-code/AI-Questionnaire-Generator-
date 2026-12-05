# Self-hosting runbook

The instructor's steps to run Tribunal on one machine with Docker Compose, published at
`app.happypaperfinds.fyi` through a Cloudflare Tunnel, with Cloudflare Access deciding who may sign in.
No value below is a real secret; never put one in the repository, in a chat or in a screenshot.
Commands run from the repository root unless stated otherwise. The Cloudflare pages this runbook follows
were checked when it was written; the dashboard may have moved a menu since, so go by the page titles.

How the pieces fit: the browser reaches Cloudflare, Access asks the person to sign in, the tunnel carries the
request to the `cloudflared` container, which forwards it to `http://api:8080`. Nothing on this machine
listens on a public port. The verifier (which runs generated code) sits on a network with no route to the
database, the API or the Internet.

## 1. Prerequisites: Docker on Arch Linux or CachyOS

1. Install the packages: `sudo pacman -S docker docker-compose docker-buildx`.
2. Start the service now and at every boot: `sudo systemctl enable --now docker.service`.
3. Allow your user to run Docker: `sudo usermod -aG docker $USER`, then log out and in again.
   Members of the `docker` group are root-equivalent on this machine; add nobody else to it.
4. Check: `docker info` and `docker compose version` both work without `sudo`.

Docker Desktop for Linux also works, but it runs only while you are logged in to the desktop: start it at login with
`systemctl --user enable docker-desktop`. For a machine that must serve while nobody is logged in, use Docker Engine as above.

## 2. Cloudflare

You need the domain `happypaperfinds.fyi` in your Cloudflare account. Zero Trust is the Cloudflare product
that provides Access (the sign-in gate) and Tunnels; the free plan is enough for this pilot.

1. Create the Zero Trust organization: in the Cloudflare dashboard open Zero Trust, choose the free plan
   and pick a team name. Read it later at Zero Trust > Settings > Team name and domain > Team name. This is
   `ACCESS_TEAM` (the `<team>` in `https://<team>.cloudflareaccess.com`).
2. Add Google as a login method (page: Cloudflare Zero Trust, Integrations, Identity providers, Google,
   https://developers.cloudflare.com/cloudflare-one/integrations/identity-providers/google/):
   1. In Google Cloud Console configure the OAuth consent screen with audience type External, so ordinary
      Gmail accounts can sign in.
   2. Create an OAuth client of type Web application.
   3. Authorized JavaScript origins: `https://<team>.cloudflareaccess.com`.
   4. Authorized redirect URIs: `https://<team>.cloudflareaccess.com/cdn-cgi/access/callback`
      (replace `<team>` with your team name).
   5. Copy the Client ID and Client secret. The secret is a password.
   6. In Zero Trust open Integrations > Identity providers > Add new identity provider > Google and paste both.
3. Add One-time PIN explicitly (page: https://developers.cloudflare.com/cloudflare-one/integrations/identity-providers/one-time-pin/).
   Since 2026-06-18 a new Zero Trust organization starts with the Cloudflare identity provider (sign in
   with a Cloudflare account) as its default login method, not One-time PIN
   (https://developers.cloudflare.com/changelog/post/2026-06-18-cloudflare-idp-default/). One-time PIN lets a
   person without a Google account receive a code by email. Add it at Zero Trust > Integrations > Identity
   providers > Add new identity provider > One-time PIN.
4. Create the tunnel (page: https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/get-started/create-remote-tunnel/):
   1. Zero Trust > Networking > Tunnels > create a tunnel, type cloudflared. Name it `tribunal`.
   2. Copy the token the page shows. This is `TUNNEL_TOKEN`; it is a secret. Do not run the install command
      the page offers: the compose stack already runs `cloudflared`.
   3. On the tunnel's Routes tab choose Add route > Published application: subdomain `app`, domain
      `happypaperfinds.fyi`, Service URL `http://api:8080`. This creates the DNS record for
      `app.happypaperfinds.fyi` by itself. A single-level subdomain needs no advanced certificate.
5. Create the Access application (page: https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/self-hosted-public-app/):
   1. Zero Trust > Access controls > Applications > Add an application > Self-hosted.
   2. Application domain: `app.happypaperfinds.fyi`.
   3. Login methods: select exactly Google and One-time PIN.
   4. Add one policy with action Allow whose Include rule is Emails, listing every person who may sign in,
      one address each (yours and the pilot users'). Anyone not listed is refused by Access before any
      request reaches the application. This is the allow-list.
   5. Save. On the application's overview page copy the Application Audience (AUD) tag. This is `ACCESS_AUD`.

## 3. The env file

Keep the env file outside the repository, readable by you only.

1. `mkdir -p ~/tribunal && cp deploy/selfhost/env.example ~/tribunal/selfhost.env && chmod 600 ~/tribunal/selfhost.env`
2. Fill every variable in an editor (the file has no quotes and no spaces around `=`). Where each comes from:

| Variable | Where it comes from |
|---|---|
| `PUBLIC_HOSTNAME` | `app.happypaperfinds.fyi` |
| `ACCESS_TEAM` | the team name, step 2.1 |
| `ACCESS_AUD` | the AUD tag, step 2.5 |
| `TUNNEL_TOKEN` | the tunnel token, step 2.4 |
| `POSTGRES_PASSWORD` | generate: `openssl rand -hex 24` |
| `SIGNING_SECRET` | generate: `openssl rand -hex 32` |
| `VERIFIER_TOKEN` | generate: `openssl rand -hex 32` (a different value from `SIGNING_SECRET`) |
| `OPENAI_API_KEY` | the model provider's dashboard |
| `TRIBUNAL_WRITER_MODEL`, `TRIBUNAL_REVIEWER_MODEL`, `TRIBUNAL_REASONER_MODEL` | the provider's model list, one model name per role |
| `ADMIN_EMAILS` | comma-separated administrator addresses, a subset of the Access allow-list |

3. Check the mode is `-rw-------`: `ls -l ~/tribunal/selfhost.env`.
4. Back this file up somewhere safe and separate (a password manager). Backups never contain it, and a
   restore needs it. Changing `POSTGRES_PASSWORD` after the first start does not change the database's password.

The commands below use the shell variable `SELFHOST_ENV`. In bash or zsh: `SELFHOST_ENV=~/tribunal/selfhost.env`. In fish: `set SELFHOST_ENV ~/tribunal/selfhost.env`. A missing or empty required variable stops the stack from starting.

## 4. First start

1. `docker compose -f deploy/selfhost/compose.yaml --env-file "$SELFHOST_ENV" up -d --build` (the first build takes several minutes).
2. `docker compose -f deploy/selfhost/compose.yaml --env-file "$SELFHOST_ENV" ps -a`: `db`, `api`, `worker`, `verifier` and
   `cloudflared` are running and `migrate` has exited with code 0. Migrations always finish before `api` and `worker` start.
3. In Zero Trust the tunnel `tribunal` shows as Healthy.

If something is wrong:

- `migrate` exited with code 1: read `docker compose ... logs migrate`, fix the cause, then run `up -d` again.
- Every API call returns 401: check `ACCESS_TEAM` (the bare team name, not the full `cloudflareaccess.com` domain)
  and `ACCESS_AUD`, and read `docker compose ... logs api`.
- `restore.sh` says the database is not empty: run `down -v` only if this machine holds nothing you need.

### Test run with stub models

To try the whole flow without a model provider, add the override file to every `docker compose` command:
`-f deploy/selfhost/compose.yaml -f deploy/selfhost/stub.override.yaml`. Put a dummy value in `OPENAI_API_KEY` in the
env file (compose requires one). The stub writes questions from the uploaded passages but declines every program, so the
verifier is not exercised. Afterwards remove the override, put the real key back and run `up -d` again.

## 5. Checks

1. `deploy/selfhost/check-isolation.sh "$SELFHOST_ENV"` prints four PASS lines (`PASS db:5432 blocked`, `PASS api:8080 blocked`,
   `PASS 1.1.1.1:443 blocked` and `PASS dns example.com:443 blocked`). Any `FAIL` line (and a non-zero exit) means the verifier can reach something it must not: stop and do not use the stack.
2. Open `https://app.happypaperfinds.fyi` in a private window, sign in with Google, and repeat in another
   private window with one-time PIN. An address not on the allow-list must be refused by Access.
3. Create a subject, upload a PDF, generate a short paper, approve it and export it.

## 6. Backup, restore and moving to another machine

Back up (the stack must be running):

`deploy/selfhost/backup.sh "$SELFHOST_ENV" ~/tribunal/backups/$(date -u +%F)`

It writes `db.dump`, `storage.tgz` (the uploaded files) and `manifest.txt` (UTC date and git commit) and never
copies the env file. It refuses to overwrite an existing backup. Copy the directory off this machine.

Restore, also the way to move to another machine:

1. On the new machine do sections 1 and 3 (Docker, and the same env file). The Cloudflare setup is unchanged; if the old machine
   is still running `cloudflared` with the same token, stop it first so requests reach one place:
   `docker compose -f deploy/selfhost/compose.yaml --env-file "$SELFHOST_ENV" stop cloudflared`.
2. Clone the repository and check out the commit named in `manifest.txt`. That commit must have been pushed to the
   remote, or a fresh clone cannot check it out.
3. `deploy/selfhost/restore.sh "$SELFHOST_ENV" <backup-dir>`. The script starts only `db`, refuses to continue if the
   database or the storage volume is not empty, restores the dump and the uploaded files (owned by uid 10010,
   the application user), then starts the whole stack; migrations run first.
4. Repeat the checks in section 5 (signing in and finding the earlier subject and paper).
   Compose then warns that the volume `tribunal_storage` "was not created by Docker Compose" (restore creates it);
   the warning is harmless.

Test a restore once before you need it: `docker compose ... down -v` removes the volumes (and all data), so only
do that after a backup you have verified exists. First run `ls -l <backup-dir>`: it must show `db.dump`,
`storage.tgz` and `manifest.txt`. `manifest.txt` is written last, so its presence marks a complete backup.

## 7. Updating

1. Take a backup (section 6) and note the current commit: `git rev-parse HEAD`.
2. `git pull`
3. `docker compose -f deploy/selfhost/compose.yaml --env-file "$SELFHOST_ENV" up -d --build`. Migrations run first; `api` and
   `worker` start only after they succeed.
4. Repeat the checks in section 5.

## 8. Rolling back

Migrations change the database, so go back to the state from before the update:

1. Run `ls -l <the backup taken before the update>`: it must show `db.dump`, `storage.tgz` and `manifest.txt`
   (`manifest.txt` is written last, so it marks a complete backup). Then
   `docker compose -f deploy/selfhost/compose.yaml --env-file "$SELFHOST_ENV" down -v` (removes the volumes).
2. `git checkout <the previous commit>`
3. `deploy/selfhost/restore.sh "$SELFHOST_ENV" <the backup taken before the update>`

## 9. Costs

The domain and the model provider's usage. Cloudflare Zero Trust on the free plan and the tunnel cost nothing,
and everything else runs on this machine. Check the free plan's current user limit on Cloudflare's pricing page.

## 10. Pages used

- https://developers.cloudflare.com/cloudflare-one/integrations/identity-providers/google/
- https://developers.cloudflare.com/cloudflare-one/integrations/identity-providers/one-time-pin/
- https://developers.cloudflare.com/changelog/post/2026-06-18-cloudflare-idp-default/
- https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/self-hosted-public-app/
- https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/get-started/create-remote-tunnel/
