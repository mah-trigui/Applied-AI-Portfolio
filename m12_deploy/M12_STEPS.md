# Docker and optional cloud exercise

1. Use a clean copy of the release on a personal PC with Docker and Compose.
   Start at the repository root. The build downloads dependencies and an
   embedding model, but needs no provider key.
2. `docker compose -f m12_deploy/docker-compose.yml build`
3. For chat only, supply `GEN_MODEL` and the matching personal provider key
   in the shell at runtime. Do not put values in source files or images.
   `docker compose -f m12_deploy/docker-compose.yml up -d`
4. `Invoke-RestMethod http://127.0.0.1:8080/health` checks liveness, not retrieval.
   Test `/chat` from `http://127.0.0.1:8080/docs` with a synthetic question;
   reuse the returned `session` as `session_id` for a follow-up.
5. Stop with `docker compose -f m12_deploy/docker-compose.yml down`.

Optional cloud step: only with a personal account and confirmed cost controls.
Free allowances are not a spending cap. Use the built image, port 8080,
private ingress/authenticated access and a managed secret. Verify health
and a cited answer before claiming deployment. Remove the service and image
when finished. Do not publish an unauthenticated endpoint with a provider key.
