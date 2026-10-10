# Deploying CORA: backend on CSC cPouta, frontend on Vercel

```
Browser ──HTTPS──▶ Vercel (Next.js frontend + /api/cora/* proxy)
                        │  CORA_API_URL
                        ▼
              CSC cPouta VM ──HTTPS──▶ Caddy ─▶ FastAPI backend ─▶ PostgreSQL + pgvector
                                                      │
                                                      ▼
                                     ConfidentialMind gateway (api.lehmus-ai.oulu.fi)
```

Vercel cannot host the backend (four PostgreSQL databases with pgvector,
7–30 s requests, a writable disk), so it runs on a CSC VM and Vercel proxies
to it. This deploys in **staging** mode with **guest access** (no sign-in).

---

## 0. Prerequisite: push the code

Vercel builds from Git and the VM clones from Git, so commit and push the
current work first. `deploy/dumps/`, `deploy/backend.env` and `deploy/.env`
are git-ignored on purpose: they contain data and secrets.

## 1. Create the VM (CSC cPouta, https://my.csc.fi)

1. In your CSC project, enable **cPouta** and open its web interface.
2. **Key pair:** import your SSH public key.
3. **Security group:** allow TCP **22** from your own IP, and TCP **80** and
   **443** from anywhere (`0.0.0.0/0`). Port 80 is needed for the HTTPS
   certificate challenge.
4. **Launch instance:** Ubuntu 24.04, a flavor with at least 2 vCPU / 4 GB RAM,
   your key pair and security group.
5. **Floating IP:** allocate one and associate it with the instance.

## 2. FIRST: check the AI gateway is reachable from CSC

Everything depends on this. From the VM:

```bash
ssh ubuntu@<FLOATING_IP>
curl -s -m 15 -o /dev/null -w '%{http_code}\n' https://api.lehmus-ai.oulu.fi/v1/models \
     -H "Authorization: Bearer <your LLM_API_KEY>"
```

- `200`: good, continue.
- `000` or a timeout: the gateway only accepts university-network addresses.
  Stop here and ask the gateway administrators to allow the VM's floating IP.

## 3. Prepare the VM

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER && newgrp docker
git clone <your repository URL> cora-agent
cd cora-agent/deploy
cp env.example .env
nano .env    # set CORA_DOMAIN and POSTGRES_SUPERUSER_PASSWORD
```

**Domain:** with no DNS name yet, use sslip.io, which maps a name to your IP
automatically. For floating IP `<floating-ip>` set
`CORA_DOMAIN=<floating-ip-with-dashes>.sslip.io`.

## 4. Copy your databases and settings (on YOUR machine)

First make sure the full contract texts are loaded locally (one time, see
`scripts/ingest_full_text.py`); the dump then carries them to the VM.

```bash
cd ~/cora-agent
bash deploy/dump_local_databases.sh     # asks for sudo; writes deploy/dumps/
python3 deploy/make_backend_env.py      # writes deploy/backend.env
scp -r deploy/dumps deploy/backend.env ubuntu@<FLOATING_IP>:cora-agent/deploy/
```

The settings generator copies your `.env`, points the database URLs at the
container named `db`, and sets `ENVIRONMENT=staging`,
`GUEST_ACCESS_ENABLED=true` and `SESSION_COOKIE_SECURE=true`. Database
accounts keep the same passwords as on your machine.

It also turns on **required durable auditing** (every answer leaves a
tamper-evident record; an answer that cannot be recorded is not given) and
generates the server's **own audit and integrity keys**, so the public
development defaults are never used. Re-running it keeps those keys.
**Back up `deploy/backend.env`** somewhere safe and private: without these
keys the server's audit records can no longer be verified.

## 5. Start the backend (on the VM)

```bash
cd ~/cora-agent/deploy
bash restore_databases.sh          # clause and passage counts, then "audit events ... 0"
docker compose up -d --build
curl https://<CORA_DOMAIN>/health  # {"status":"ok"}
```

The first start takes a minute or two while Caddy obtains the certificate.
The audit database starts **empty** on the server: local test events were
signed with development keys and are deliberately not copied.

## 6. Deploy the frontend (Vercel)

1. https://vercel.com → **Add New… → Project** → import the repository.
2. **Root Directory:** `frontend`. Vercel detects Next.js; keep the default
   build settings.
3. **Environment Variables:** `CORA_API_URL` = `https://<CORA_DOMAIN>`
4. **Deploy.**

Open the Vercel URL, click a suggestion chip, then try a PDF upload (4 MB max).

---

## Day-to-day

| Task | Command (on the VM, in `deploy/`) |
|---|---|
| Update after `git push` | `git pull && docker compose up -d --build` |
| Backend logs | `docker compose logs -f backend` |
| HTTPS / proxy logs | `docker compose logs -f caddy` |
| Restart | `docker compose restart backend` |
| Stop everything | `docker compose down` (data is kept in the `pgdata` and `audit_files` volumes) |

Vercel redeploys the frontend automatically on every push.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Chat says "temporarily unavailable" every time | Gateway not reachable from the VM (step 2), or a wrong `LLM_*` key in `backend.env` |
| `/health` fails, Caddy logs mention certificates | Ports 80/443 not open in the security group, or `CORA_DOMAIN` doesn't resolve to the floating IP |
| Backend restarts with "runtime session is not read-only" | The `cora_readonly` account settings didn't restore. Re-run `restore_databases.sh` on a fresh volume (`docker compose down -v` first) |
| Frontend loads but every request fails | `CORA_API_URL` missing or wrong in Vercel. Redeploy after fixing it |
| PDF upload rejected | Larger than 4 MB (Vercel's request-size limit) |
| Every answer says "temporarily unavailable"; backend logs mention audit | The audit database or the `audit_files` volume is not writable. Check `docker compose logs backend`; auditing is required, so answers stop rather than go unrecorded |

## Know before sharing the link

- **Guest mode is public.** Anyone with the URL can ask questions (using your
  AI gateway quota) and upload PDFs. Set `GUEST_ACCESS_ENABLED=false` in
  `backend.env` to bring back sign-in.
- **The backend URL is public too.** Anyone who finds `CORA_DOMAIN` can call
  the API directly, including the interactive docs at `/docs`.
- **Staging, not production.** Production mode would refuse to start with this
  configuration; that is deliberate (see `AGENTS.md`).
