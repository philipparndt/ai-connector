# Deploying the server

The server (`cmd/ai-connector-server`, image `pharndt/ai-connector-server`) runs on the Raspberry Pi k0s cluster
next to the mlxlab hub, as **its own Helm release** (`ai-connector` in the namespace `ai-connector`). It is one pure-Go
binary with both web apps embedded (the console at `/console/`, mlxlab's app at `/`) and the worker programs for
macOS, Linux and Windows (served at `/tools/mlxlab/<platform>` for "Connect a worker").

| | |
|---|---|
| Image | `pharndt/ai-connector-server:<tag>`, linux/arm64 + amd64, distroless static, user 65532, ~37 MB compressed |
| Chart | [`deploy/helm/ai-connector`](../deploy/helm/ai-connector) in this repo |
| Release / namespace | `ai-connector` / `ai-connector` (mlxlab's hub stays `mlxlab` / `mlxlab`) |
| Ingress | two host names: `hosts.console` (GET / → /console/) and `hosts.app` (mlxlab's app), traefik, TLS |
| Storage | PVC `ai-connector-data` (1Gi, ReadWriteOnce) at `/data`; kept on uninstall |
| Probes | `GET /healthz` → `200 ok` (no auth, no worker needed) |
| Resources | Guaranteed QoS, 250m / 384Mi, `GOMEMLIMIT=300MiB` |
| Security | non-root 65532, read-only root filesystem (writes only `/data` and an emptyDir `/tmp`), no capabilities |

One replica, `Recreate`: the worker tunnel, the sessions and the JSON stores live in the one process, and the
ReadWriteOnce volume would hold a rolling update up.

## What is in `/data`

Small JSON files, written atomically (temp file + rename):

| File | What | Lost means |
|---|---|---|
| `devices.json` | signed-in devices (tokens hashed), their users, owners, who invited whom | everyone signs in again |
| `workers.json` | enrolled workers (tokens hashed), their route ids and owners (whose Claude Code they run) | every worker is connected again (console → Connect a worker), owners set again |
| `clients.json` | API clients (`aic_…` tokens hashed) and their owners | every app gets a new token |
| `primary.json` | the pinned primary worker (only after a pin) | — (falls back to automatic) |
| `connectors.json` | vboard connectors (address, board, models, owner) **with their vboard tokens in clear** (mode 0600: the server needs them to dial) | the connectors are added again, with new vboard tokens |

These are all the files the server writes there (pending invites live in memory only). Treat a backup as a
secret: `connectors.json` holds tokens that open vboard boards.

## First install on the Pi

Needs, as for mlxlab: `helm` with the [helm-secrets](https://github.com/jkroepke/helm-secrets) plugin and `sops`
(the gitops repo's age key), Rancher Desktop on the Mac (`docker --context rancher-desktop`), ssh to the Pi with
sudo for `k0s ctr`, and the gitops kubeconfig (`$(GITOPS)/kubeconfig`).

### 1. Host names and DNS

Pick two names under the wildcard certificate (`*.example.org`, the `ingress-tls-certs` secret that the reflector copies
into every namespace) and point them at the Pi's traefik like `mlxlab.example.org`:

- `hosts.console`, e.g. `ai.example.org` — the console; `GET /` redirects to `/console/` (`MLXLAB_CONSOLE_HOSTS`).
- `hosts.app` — mlxlab's web app, TUI and iOS app. **While the mlxlab hub runs, this must not be
  `mlxlab.example.org`**: two Ingresses with the same host would make traefik split one name between two servers. Use a
  new name (e.g. `lab.example.org`) or leave it empty (`""`, console host only) until the switch-over below.

Every host serves both apps at their paths, so the console host alone is enough to start.

### 2. Values in the gitops repo

`cluster/charts/apps/ai-connector/values/values.yaml` (next to `apps/mlxlab`; the chart itself stays in this repo):

```yaml
image:
  # imported into the Pi's containerd by `make deploy`, never pulled
  pullPolicy: Never

hosts:
  console: ai.example.org
  app: ""            # e.g. lab.example.org; mlxlab.example.org only after the mlxlab release is gone

publicURL: https://ai.example.org   # MLXLAB_PUBLIC_URL: apps' PIN page and Bonjour's url

mdns:
  enabled: false     # true: announce on the LAN (Bonjour), with hostNetwork; see below
  name: ""           # MLXLAB_MDNS_NAME, default "AI Connector"
  avahi:
    enabled: false   # true: through the node's avahi-daemon instead of hostNetwork; see below

models:
  embed: ""          # MLXLAB_EMBED_MODEL, default qwen3-embedding-0.6b
  classify: ""       # MLXLAB_CLASSIFY_MODEL, default laya-typed-decisions

env:
  TZ: "Europe/Berlin"
  GOMEMLIMIT: "300MiB"

ingress:
  className: traefik
  tls:
    secretName: ingress-tls-certs   # the reflected *.example.org certificate

persistence:
  storageClass: local-path
  size: 1Gi
```

`cluster/charts/apps/ai-connector/values/secrets.yaml` (sops; the same shape as mlxlab's), from the repo root so
`.sops.yaml` applies:

```sh
f=cluster/charts/apps/ai-connector/values/secrets.yaml
printf 'secrets:\n    MLXLAB_PASSWORD: "%s"\n    MLXLAB_WORKER_TOKEN: "%s"\n' \
  "<a password>" "$(openssl rand -base64 32)" > "$f"
sops --encrypt --in-place "$f"
```

`MLXLAB_PASSWORD` is required (the server refuses to start without one). `MLXLAB_WORKER_TOKEN` is optional: workers
get their own tokens in the console; the shared token is only for a worker set up by hand. Use a different password
and worker token than mlxlab's: the two servers are separate.

Without sops: create the Secret yourself and name it in the values (`secrets.yaml` is then left out):

```sh
kubectl create namespace ai-connector
kubectl -n ai-connector create secret generic ai-connector-auth \
  --from-literal=MLXLAB_PASSWORD='<a password>' --from-literal=MLXLAB_WORKER_TOKEN="$(openssl rand -base64 32)"
# values.yaml:  existingSecret: ai-connector-auth
```

### 3. Deploy

From this repo (not run by CI):

```sh
make deploy        # build linux/arm64, import into the Pi's containerd over ssh, helm upgrade --install, check
make deploy-status # pods, ingress, PVC, /healthz
```

`make deploy` builds `pharndt/ai-connector-server:<commit>[-dirty-<time>]`, streams it with
`docker save | ssh $(PI) 'sudo k0s ctr -n k8s.io images import -'`, runs
`helm secrets upgrade --install -n ai-connector --create-namespace ai-connector deploy/helm/ai-connector -f
<gitops>/…/values.yaml -f <gitops>/…/secrets.yaml --set image.tag=<that tag> --set image.pullPolicy=Never --wait`,
waits for the rollout (of the Deployment named by the chart's fullname rules for `AIC_RELEASE` and the values — `helm template`; `make chart-lint` checks those rules), removes older `pharndt/ai-connector-server` images from the Pi and curls `/healthz`. It
refuses to run if the release, namespace or image name mentions `mlxlab`, so it cannot touch the mlxlab hub.

The variables, all overridable on the command line. This machine's values (at least `PI`, `GITOPS` and
`AIC_URL`) go into `local.mk` in the repo root, which the Makefile includes and git ignores: copy
`local.mk.example` and fill it in. Without `PI` or `GITOPS` the deploy stops at once and says so.

| Variable | Default | |
|---|---|---|
| `PI` | (none; e.g. `user@pi.lan`) | ssh target of the k0s node |
| `GITOPS` | (none; `<gitops checkout>`) | the gitops checkout (kubeconfig, values) |
| `AIC_VALUES` | `$(GITOPS)/cluster/charts/apps/ai-connector/values` | `values.yaml` and `secrets.yaml` |
| `AIC_RELEASE` / `AIC_NAMESPACE` | `ai-connector` / `ai-connector` | |
| `AIC_URL` | `https://ai.example.org` | checked after the deploy (the console host) |
| `DOCKER` | `docker --context rancher-desktop` | missing base images come through Apple's `container` CLI |
| `KUBE` | `KUBECONFIG=$(GITOPS)/kubeconfig` | |

The same by hand, with a released image from Docker Hub instead (tag `server-v0.1.0` → `0.1.0`):

```sh
export KUBECONFIG=<gitops checkout>/kubeconfig
V=<gitops checkout>/cluster/charts/apps/ai-connector/values
helm secrets upgrade --install -n ai-connector --create-namespace ai-connector deploy/helm/ai-connector \
  -f $V/values.yaml -f $V/secrets.yaml --set image.tag=0.1.0 --set image.pullPolicy=IfNotPresent --wait
```

Check: `curl https://ai.example.org/healthz` → `ok`; `curl https://ai.example.org/api/info` →
`{"app":"mlxlab","role":"hub",…,"workers":[]}`; `https://ai.example.org/` opens the console's sign-in.

## Traefik: WebSocket, SSE, long streams, uploads

The chart needs no traefik annotations. Traefik does not buffer requests or responses unless a buffering middleware
is attached, has no request body limit, flushes `text/event-stream` at once (`/api/events`, `/api/worker/events`,
streamed `/v1/chat/completions`) and passes WebSocket upgrades (`/api/worker/connect`, the workers' tunnel) through.
The server itself sets no read or write timeout.

The one limit is cluster-wide: traefik v3's `respondingTimeouts.readTimeout` on the `websecure` entryPoint is
**60s** by default. It bounds reading a whole request, so a slow large upload fails and the workers' long-lived
WebSocket may be cut (they reconnect, but the tunnel flaps). mlxlab's README in the gitops repo has the fix
(`ports.websecure.transport.respondingTimeouts.readTimeout: 0` in traefik's values); it applies to both servers.

With cert-manager per Ingress instead of the reflected wildcard: `ingress.annotations: {cert-manager.io/cluster-issuer:
<issuer>}` and an empty `ingress.tls.secretName` (cert-manager then fills `ai-connector-tls` for both hosts).

## Bonjour (mDNS) and the public URL

`publicURL` (`MLXLAB_PUBLIC_URL`, e.g. `https://ai.example.org`) is the address apps are sent to: the PIN page an
app shows while it links itself (`<publicURL>/pin`, docs/api.md "Linking an app") and the `url` in the Bonjour
record. Empty: the address each request came to.

The server can announce itself on the LAN as `_ai-connector._tcp` (docs/api.md "Finding the server"). Behind
traefik in k0s the pod's multicast never leaves the pod network, so `mdns.enabled: true` also sets
`hostNetwork: true` and `dnsPolicy: ClusterFirstWithHostNet` (and `MLXLAB_MDNS=1`); otherwise the chart sets
`MLXLAB_MDNS=0`. With `hostNetwork` the server also listens on the node's port `service.port` (8080) and uses UDP
5353 there: both must be free on the node (`Recreate` keeps two pods from wanting them at once). Apps still connect
to `publicURL` (the HTTPS ingress name), so set it whenever mDNS is on.

When the node already runs avahi-daemon, or `service.port` is taken there (k3s' kube-router holds 8080 on a
Raspberry Pi), set `mdns.avahi.enabled: true` as well: the pod keeps the pod network (`MLXLAB_MDNS=0`) and an init
container runs `ai-connector-server avahi-service` to write the announcement as a static service file into the
node's `mdns.avahi.servicesDir` (default `/etc/avahi/services`, a hostPath; the init container runs as root only
for that write). avahi picks the file up by itself, and every start of the pod rewrites it. The record's port is
`mdns.avahi.port` (443); apps use its `url`. Uninstalling leaves the file: remove
`/etc/avahi/services/ai-connector.service` on the node to stop the announcement.

## Upgrading

`make deploy` again (each build gets a new tag, so the pod is recreated; the PVC stays). A Secret change restarts
the pod (checksum annotation); with `existingSecret`, restart it yourself or add the reloader annotation
(`podAnnotations: {reloader.stakater.com/auto: "true"}`). During the restart (a few seconds, `Recreate`) workers
reconnect with backoff and clients get connection errors or `503`.

Rolling back: `make deploy` from the older commit, or `helm rollback -n ai-connector ai-connector` while the older
image is still on the Pi (`make deploy` removes the older ones after a successful rollout).

## Next to the mlxlab hub

The two are separate releases with separate data, passwords and worker tokens:

| | mlxlab hub | ai-connector |
|---|---|---|
| Release / namespace | `mlxlab` / `mlxlab` | `ai-connector` / `ai-connector` |
| Image | `pharndt/mlxlab-hub` | `pharndt/ai-connector-server` |
| Chart | gitops `cluster/charts/apps/mlxlab/chart` | this repo, `deploy/helm/ai-connector` |
| Deploy | `make deploy` in local-ai-tests | `make deploy` here |
| Hosts | `mlxlab.example.org` | `ai.example.org` (+ a second app host) |

A worker serves **one** server at a time: it remembers the server and its token in `~/.config/mlxlab/worker.json`,
which the paste from "Connect a worker" overwrites. So moving a Mac over to ai-connector takes it away from the
mlxlab hub; `ai-connector worker --hub https://mlxlab.example.org --token …` (or mlxlab's `make worker-connect`) moves
it back.

**Switching over** (later, when ai-connector replaces the hub): connect the workers to ai-connector, uninstall the
mlxlab release (`gitops/cluster/charts/apps/mlxlab/uninstall.sh`), then set `hosts.app: mlxlab.example.org` and
`make deploy`. mlxlab's iOS app and TUI keep their URL; their devices sign in again once (the device tokens of
the old hub are in its own `devices.json`, which has the same format: copying it into ai-connector's `/data`
before the switch should keep them — untested).

## Connecting workers

In the console: **Workers → Connect a worker**, name the machine, copy the one paste for macOS/Linux (Terminal) or
Windows (PowerShell) and run it there. It downloads the worker program of this build from `/tools/mlxlab/<platform>`
with the worker's own token and starts it; the console shows "waiting → connected". Revoke a worker in the same
list. Workers on Linux need glibc (not Alpine); see the README for what each platform runs.

## Backups

Everything worth keeping is the JSON in `/data` (a few KB; the files are listed in "What is in `/data`"). The image is distroless (no shell, `cat` or `tar`, so
`kubectl cp` and `kubectl exec … cat` do not work): read the volume on the node instead. The local-path PV names its
directory on the Pi:

```sh
export KUBECONFIG=<gitops checkout>/kubeconfig
P=$(kubectl get pv "$(kubectl -n ai-connector get pvc ai-connector-data -o jsonpath='{.spec.volumeName}')" \
  -o jsonpath='{.spec.local.path}{.spec.hostPath.path}')
ssh <user>@<pi> "sudo tar -C '$P' -czf - ." > ai-connector-data-$(date +%F).tgz
```

Restore: scale to 0 (`kubectl -n ai-connector scale deploy/ai-connector --replicas=0`), untar into the same path as
root, `chown -R 65532:65532`, scale back to 1. An uninstall keeps the PVC (`helm.sh/resource-policy: keep`); delete
it with `kubectl -n ai-connector delete pvc ai-connector-data` to really start over.

## Building and CI

- `make image` — the image for linux/arm64 into the local Docker (`pharndt/ai-connector-server:dev`).
- `make image-multiarch` — linux/arm64 + linux/amd64 with buildx, as CI builds it; nothing is pushed
  (`MULTIARCH_OUTPUT=--push` pushes).
- `make chart-lint` — `helm lint --strict` and `helm template` with `ci/lint-values.yaml`.
- `make check` — gofmt, `go vet` for the four platforms, `go test ./...`, the chart.
- `.github/workflows/ci.yml` — on every push and PR: the Go checks, `pnpm install --frozen-lockfile && pnpm test &&
  pnpm build` in `web/` and `console/`, the chart.
- `.github/workflows/server-image.yml` — on a `server-v*` tag: the multi-arch image to Docker Hub
  (`:<version>` and `:latest`) and a GitHub release.

## A worker in the cluster

The Dockerfile's target `worker` is the worker program as an image of its own (`docker build --target worker`), for
models that run elsewhere: it offers none of the built-in ones (`MLXLAB_BUILTIN=none`: no embedder, no classifier, so
nothing is downloaded or held in memory) and looks for no local runtimes. With OpenRouter it needs
`MLXLAB_HUB=http://<the server's service>:8080`, `MLXLAB_WORKER_TOKEN` (the server's shared token, from its Secret),
`MLXLAB_OPENROUTER_KEY`, and an emptyDir at `/state`.

## One program on a Raspberry Pi

Without Kubernetes, `ai-connector local --lan` is the server and its one worker in one process: enough for a Pi that
passes chats on to OpenRouter (README, "OpenRouter") and answers the other computers of the network on port 8485. It
needs a 64-bit system with glibc (Raspberry Pi OS 64-bit).

On the Mac (the Go build needs no cgo; `make web console` once before, for the web apps):

```sh
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -o bin/ai-connector-linux-arm64 ./cmd/ai-connector
scp bin/ai-connector-linux-arm64 user@pi.lan:ai-connector
```

On the Pi:

```sh
mkdir -p ~/.config/mlxlab
(umask 077; read -rsp 'OpenRouter key: ' k; printf %s "$k" > ~/.config/mlxlab/openrouter-key)
./ai-connector local --lan --install       # a systemd user unit
sudo loginctl enable-linger "$USER"        # it runs without anyone logged in
./ai-connector local --print-token         # the token for an app; or link the app with a PIN
journalctl --user -u ai-connector-local    # its addresses and the console password
```

Apps use `http://pi.lan:8485/v1` with that token. The connection is plain HTTP: for the home network, not the internet.
