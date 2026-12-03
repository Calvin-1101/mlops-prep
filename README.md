
small mini MLOps end-to-end project to ramp up as I begin my first fulltime role in MLOps.

A house-price regression model with end-to-end MLOps concepts: 
model is tracked, registered, served, containerised, tested in CI, deployed to K8s, and monitored 

``` 
train.py -> MLFlow (record runs and experiements + register models, assigned @champion alias)

git push -> GitHub Actions (linting, unit tests, requirements check) -> GHCR Image (tagged by commit SHA) -> Kubernetes (kind) (2 replicas, probes, ConfigMap/Secret, limits), /metrics (Prometheus + alerts)

```

## Run 
``` powershell 

# 1. MLFlow 
docker compose up -d mlflow  # UI: http://127.0.0.1:5000

# 2. Train and registeer 
uv run python train.py --n-estimators 100 --max-depth 15
uv run python register_model.py 

# 3a API locally
uv run uvicorn api.main:app --reload --port 8000   # http://127.0.0.1:8000/docs

# 3b Or on kubernetes 
kind create cluster --name mlops
kubectl apply -f k8s/
kubectl get pods -n mlops -w
kubectl port-forward --address 0.0.0.0 -n mlops svc/california-housing-api 8000:80


# 4. Monitoring
docker compose up -d prometheus              # http://127.0.0.1:9090


Example request (`POST /predict`, output in $100k):
```json
{"features": [{"MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.98, "AveBedrms": 1.02,
               "Population": 322, "AveOccup": 2.56, "Latitude": 37.88, "Longitude": -122.23}]}
```


## Releasing a new version

1. Push to master; CI must pass 
2. Set the new commit SHA as `image:<SHA>` in `k8s/30-deployment.yml`  #get the new SHA by "git rev-parse HEAD"
3. `kubectl apply -f k8s/` then `kubectl rollout status deployment/california-housing-api -n mlops`.
4. commit the manifest change 



## Runbook
| Symptom | Meaning | Check | Fix |
|---|---|---|---|
| Pod `OOMKilled`, exit code 137 | Model needs more memory than the limit | `kubectl describe pod` → Last State | Raise `resources.limits.memory`, or promote a smaller model |
| `CrashLoopBackOff` + "Liveness probe failed" during startup | Liveness killed the pod while the model was still loading | `kubectl describe pod` → Events | Make sure `startupProbe` exists with enough `failureThreshold` |
| Pod `Running` but `0/1` | `/ready` returns 503: model didn't load | `kubectl logs <pod>` → "Failed to load model" | Check MLflow is up, `MODEL_URI` alias exists, pod can reach MLflow; then `rollout restart` |
| `ImagePullBackOff` | Image tag doesn't exist or isn't accessible | `kubectl describe pod` → Events | Check CI pushed that SHA; check package visibility |
| Rollout stuck at "1 out of 2 updated" | New pods not ready (or still pulling a large image) | `kubectl get pods`, `describe` | Wait if pulling; otherwise `kubectl rollout undo` |
| CI fails on "requirements.txt matches uv.lock" | Dependency added without re-export | CI log diff | `uv export --frozen --no-dev --no-emit-project -o requirements.txt`, commit |
| `ModelNotLoaded` alert | An API pod has no model | Prometheus → `model_loaded` | As for "0/1" above |
| `HighP95Latency` alert | p95 `/predict` latency > 500 ms for 5 min | Prometheus p95 query, `kubectl top pods` | Check CPU limits/throttling, scale replicas, check model size |



## Known shortcuts (not production-ready)
- MLflow uses SQLite and local files; production would use PostgreSQL + object storage (S3/GCS).
- Prometheus scrapes one pod through port-forward; production runs Prometheus in-cluster.
- The Secret is a committed demo value; real secrets come from a secret manager.
- The model loads once at startup with no retry.