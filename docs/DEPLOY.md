# Putting the service online

The repository contains a `Dockerfile`, and that is all a platform needs. The container listens on the port
in `$PORT` (8000 if it is not set), answers health checks on `/health`, and stays well below 512 MB of memory.
There are no secrets or environment variables to configure.

Free plans change often. Check the platform's current terms before relying on one.

## Railway

1. Push this folder to its own GitHub repository.
2. On railway.com choose New Project, then Deploy from GitHub repo, and select the repository. Railway finds
   the `Dockerfile` by itself. If the project is a subfolder of a larger repository, set Root Directory
   under the service's Settings.
3. Under Settings, set Healthcheck Path to `/health`.
4. Under Settings, Networking, choose Generate Domain. If it asks for a port, enter the one from the log line
   `Uvicorn running on http://0.0.0.0:<port>`.

With the command-line tool, from this folder: `railway login`, `railway init`, `railway up`, `railway domain`.

## Render

1. Push this folder to its own GitHub repository. `render.yaml` must be at the root.
2. On render.com choose New, then Blueprint, and select the repository. Render reads `render.yaml`, which asks for
   a free Docker web service with `/health` as its health check.
3. Apply it and wait for the first build. The address looks like `https://loose-threads.onrender.com`.

A free Render service sleeps when nobody uses it, so the first request after a pause takes noticeably longer.

## Hugging Face Spaces

1. Create a Space with the Docker SDK and the Blank template.
2. The Space's `README.md` must start with this block. Add it above the title in the copy you push to the Space
   (GitHub would show it as a table, so it is not in the repository's README):

   ```yaml
   ---
   title: Loose Threads
   colorFrom: blue
   colorTo: yellow
   sdk: docker
   app_port: 8000
   pinned: false
   license: mit
   ---
   ```

   `app_port` must match the port the container listens on. Spaces does not set `$PORT`, so it is 8000.
3. Push the files:

   ```bash
   git remote add space https://huggingface.co/spaces/<user>/<space>
   git push space main
   ```

   Spaces refuses ordinary git files above 10 MB. The largest file here is the review data at about 3 MB.

## After any deployment

```bash
curl https://<address>/health
curl -X POST https://<address>/api/analyze -H "Content-Type: application/json" -d '{"text": "It runs small."}'
```

Then open the address in a browser, press "Use the sample file", and put the link at the top of the README.

## If it does not start

| Log message | Cause |
|---|---|
| `The model was trained with scikit-learn ...` | The installed version differs from `requirements.txt`. Install the pinned one or retrain. |
| `No model in ...` | `artifacts/` was not pushed or copied. |
| Health check fails, but the log looks fine | The platform checks another port than the one in the log. |
